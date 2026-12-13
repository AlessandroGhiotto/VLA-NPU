"""ASAP7 power from real switching activity (part 4 Track A, Task 12).

  power.py [--n 4 8] [--cases ...] [--lane] [--keep-vcd]   -> results/p4_rtl/power.csv

Flow per placed design (ws_core at N = 4 after detailed routing, N = 8 after global routing; one rescale lane):
  1. stimulus: one GEMM per case (M <= 64 rows, K = KB x N, Nout = 4N, about 2,000 busy cycles) from real SmolVLA
     layers (hw/stim/smolvla_<layer>.npz, Task 9, quantized with dynamic per-row scales), random-like tiles with
     the shapes of a pi0.5 and a GR00T layer (Gaussian with SmolVLA's spread), and uniform random int8; for the
     lane, 2,000 real accumulator values with their scales (bf16 and int8 paths) and a random case.
  2. gate-level simulation (Icarus Verilog) of the placed netlist with functional cell models that Yosys builds
     from the ASAP7 liberty files and a functional model of the placeholder SRAM macro
     (hw/syn/asap7/sim/fakeregfile_64x64_func.v); replay testbenches hw/syn/asap7/sim/{core,lane}_tb.v check every
     output against numpy and dump every net to a VCD. Zero-delay simulation: glitch power is not included.
  3. OpenSTA (openroad in the ORFS image): typical corner TT (0.70 V, 25 C; the flow's timing used the fast corner
     FF 0.77 V), parasitics from the routed SPEF (N = 4, lane) or estimated from placement (N = 8), activity from
     the VCD (read_vcd; annotated share from report_activity_annotation), report_power per instance; the worst
     setup slack at TT is reported too.
Columns: p_total_mw = standard cells of the design (the SRAM macros apart, in p_macro_mw: the placeholder's
liberty numbers, not a result; CACTI gives the buffer, Task 13); p_array_mw = the PEs (instances under u_array/);
p_control_mw = p_total - p_array (skews, sequencer, accumulate adders, I/O buffers, clock tree); p_clock_mw = the
clock-tree buffers alone (OpenSTA group Clock; the flip-flops' own clock power is in their instances);
macs_per_cycle = MACs of the GEMM / simulated cycles; pj_per_mac = p_array / (f x macs_per_cycle),
pj_per_mac_core = p_total / (f x macs_per_cycle); lane rows: p_rescale_mw = the lane, pj_per_rescale_op =
p_rescale / f (one input per cycle).
Run dirs: hw/syn/runs/power/<design>_n<n>_<case>/ (gitignored; the VCD is deleted unless --keep-vcd).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden as G  # noqa: E402
import stimulus as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HW = ROOT / "hw"
RUNS = HW / "syn" / "runs"
PWR = RUNS / "power"
LIBDIR = RUNS / "lib_tt"
SIM = HW / "syn" / "asap7" / "sim"
OSS = ROOT / "external" / "oss-cad-suite" / "bin"
OUT = ROOT / "results" / "p4_rtl" / "power.csv"
IMAGE = "openroad/orfs:latest"
PLAT = "/OpenROAD-flow-scripts/flow/platforms/asap7"
TT_LIBS = ["asap7sc7p5t_AO_RVT_TT_nldm_211120.lib", "asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib",
           "asap7sc7p5t_OA_RVT_TT_nldm_211120.lib", "asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib",
           "asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib"]
CLOCK_PS = 1000.0
STAGE = {4: "final", 8: "grt"}             # the stage each N reached in Task 11 (synth.csv)
LAYERS = ["vision_fc1", "vlm_q_proj", "expert_q_proj", "expert_down"]
CASES = [f"smolvla_{l}" for l in LAYERS] + ["pi05_mlp_up", "groot_q_proj", "uniform"]
LANE_CASES = ["bf16_real", "int8_real", "bf16_random"]
FIELDS = ["design", "n", "case", "stage", "parasitics", "corner", "clock_ps", "cycles", "annotated_share",
          "p_total_mw", "p_array_mw", "p_control_mw", "p_clock_mw", "p_rescale_mw", "p_leak_mw", "p_macro_mw",
          "macs_per_cycle",
          "pj_per_mac", "pj_per_mac_core", "pj_per_rescale_op", "wns_ps_tt", "check_errors"]
TARGET_CYCLES = 2048


def pj_per_op(p_mw: float, f_ghz: float, ops_per_cycle: float) -> float:
    """Energy per operation in pJ: mW / (GHz x operations per cycle)."""
    return p_mw / (f_ghz * ops_per_cycle)


# ---------------------------------------------------------------- report parsing (OpenSTA text output)
_F = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"


def parse_power_groups(text: str) -> dict:
    """report_power group table -> {group: (internal, switching, leakage, total)} in watts."""
    out = {}
    for ln in text.splitlines():
        m = re.match(rf"^\s*(Sequential|Combinational|Clock|Macro|Pad|Total)\s+{_F}\s+{_F}\s+{_F}\s+{_F}", ln)
        if m:
            out[m.group(1)] = tuple(float(m.group(i)) for i in range(2, 6))
    return out


def parse_instance_power(text: str) -> list[tuple[str, float, float, float, float]]:
    """report_power -instances rows -> [(instance, internal, switching, leakage, total)] in watts."""
    rows = []
    for ln in text.splitlines():
        m = re.match(rf"^\s*{_F}\s+{_F}\s+{_F}\s+{_F}\s+(\S+)\s*$", ln)
        if m:
            rows.append((m.group(5).replace("\\", ""), *(float(m.group(i)) for i in range(1, 5))))
    return rows


def parse_annotation(text: str) -> float:
    """report_activity_annotation -> share of pins whose activity came from the VCD."""
    vcd = re.search(r"^\s*vcd\s+(\d+)", text, re.M)
    una = re.search(r"^\s*unannotated\s+(\d+)", text, re.M)
    if not vcd:
        raise ValueError("no vcd line in the annotation report")
    v = int(vcd.group(1))
    u = int(una.group(1)) if una else 0
    return v / (v + u) if v + u else 0.0


def split_by_prefix(rows, prefixes: dict[str, str]) -> dict[str, float]:
    """Sum total power (W) of instances by the first matching name prefix; the rest under 'rest'."""
    out = {k: 0.0 for k in prefixes}
    out["rest"] = 0.0
    for name, *_v, total in rows:
        for key, pre in prefixes.items():
            if name.startswith(pre):
                out[key] += total
                break
        else:
            out["rest"] += total
    return out


# ---------------------------------------------------------------- stimulus
def _std_from_dump():
    files = sorted((ROOT / "hw" / "stim").glob("smolvla_*.npz"))
    if not files:
        return 1.0, 0.02
    d = np.load(files[0])
    return float(d["x"].std()), float(d["w"].std())


def core_case(name: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    """int8 x (M x K) and w (K x 4n) of one power case; K = KB x n with KB chosen for ~TARGET_CYCLES."""
    if name.startswith("smolvla_"):
        q = S.quantize_layer(ROOT / "hw" / "stim" / f"{name}.npz")
        m = min(64, q["x_i8"].shape[0])
        kb = math.ceil(TARGET_CYCLES / (m * 4))
        return q["x_i8"][:m, :kb * n], q["w_i8"][:kb * n, :4 * n]
    m, kb = 64, TARGET_CYCLES // (64 * 4)
    if name in S.OTHER_SHAPES:
        sx, sw = _std_from_dump()
        r = S.random_like(m, kb * n, 4 * n, sx, sw, seed=list(S.OTHER_SHAPES).index(name))
        q = S.quantize_arrays(r["x"], r["w"])
        return q["x_i8"], q["w_i8"]
    if name == "uniform":
        rng = np.random.default_rng(99)
        return (rng.integers(-128, 128, (m, kb * n)).astype(np.int8),
                rng.integers(-128, 128, (kb * n, 4 * n)).astype(np.int8))
    raise ValueError(name)


def _hex(v: int, bits: int) -> str:
    return format(v & ((1 << bits) - 1), f"0{bits // 4}x")


def _pack(vals, width: int) -> int:
    out = 0
    for i, v in enumerate(vals):
        out |= (int(v) & ((1 << width) - 1)) << (i * width)
    return out


def write_core_stim(d: Path, x: np.ndarray, w: np.ndarray, n: int) -> dict:
    """w.hex / x.hex / y.hex in the core's stream order (hw/tb/test_ws_core.py::streams); returns the plusargs."""
    m, k = x.shape
    kb, nb = k // n, w.shape[1] // n
    y = G.gemm_i32(x, w)
    wl, xl, yl = [], [], []
    for b in range(nb):
        for kk in range(kb):
            for j in range(n):
                wl.append(_hex(_pack(w[kk * n + (n - 1 - j), b * n:(b + 1) * n], 8), 8 * n))
            for r in range(m):
                xl.append(_hex(_pack(x[r, kk * n:(kk + 1) * n], 8), 8 * n))
    for b in range(nb):
        for r in range(m):
            yl.append(_hex(_pack(y[r, b * n:(b + 1) * n], 32), 32 * n))
    d.mkdir(parents=True, exist_ok=True)
    for f, lines in (("w.hex", wl), ("x.hex", xl), ("y.hex", yl)):
        (d / f).write_text("\n".join(lines) + "\n")
    return {"M": m, "KB": kb, "NB": nb, "macs": m * k * w.shape[1]}


def lane_case(name: str, ni: int = 2000) -> list[tuple]:
    """(out_bf16, zp, shift, m0, scale_row, scale, acc, expected_i8, expected_bf) for one lane over ni cycles:
    the accumulators lane 0 of an N = 8 tile would see (columns 0, 8, 16, ... in order N block, row)."""
    mode = "static" if name == "int8_real" else "dynamic"
    q = S.quantize_layer(ROOT / "hw" / "stim" / "smolvla_vision_fc1.npz", mode)
    x, w = q["x_i8"][:64].astype(np.int64), q["w_i8"].astype(np.int64)
    cols = list(range(0, w.shape[1], 8))[: math.ceil(ni / 64)]
    acc = (x @ w[:, cols]).T.reshape(-1)[:ni]                       # order: column block, row
    ci = np.repeat(cols, 64)[:ni]
    ri = np.tile(np.arange(64), len(cols))[:ni]
    if name == "bf16_random":
        rng = np.random.default_rng(7)
        lim = int(np.abs(acc).max())
        acc = rng.integers(-lim, lim + 1, ni)
    sc, sr = q["scale_bf16"][ci], q["row_scale_bf16"][ri]
    m0, sh = q["m0"][ci], q["shift"][ci]
    zp = int(q["zp"])
    bf = name != "int8_real"
    e_bf = G.requant_bf16_rows(acc, sc, sr) if bf else np.zeros(ni, dtype=np.int64)
    e_i8 = G.requant_i8(acc, m0, sh, zp) if not bf else np.zeros(ni, dtype=np.int64)
    return [(int(bf), zp, int(sh[i]), int(m0[i]), int(sr[i]), int(sc[i]), int(acc[i]), int(e_i8[i]), int(e_bf[i]))
            for i in range(ni)]


def write_lane_stim(d: Path, rows: list[tuple]) -> dict:
    il, el = [], []
    for bf, zp, sh, m0, sr, sc, acc, ei, eb in rows:
        v = (bf << 109) | ((zp & 0xFF) << 101) | ((sh & 0x3F) << 95) | ((m0 & 0x7FFFFFFF) << 64) \
            | ((sr & 0xFFFF) << 48) | ((sc & 0xFFFF) << 32) | (acc & 0xFFFFFFFF)
        il.append(format(v, "028x"))
        el.append(format(((ei & 0xFF) << 16) | (eb & 0xFFFF), "06x"))
    d.mkdir(parents=True, exist_ok=True)
    (d / "in.hex").write_text("\n".join(il) + "\n")
    (d / "exp.hex").write_text("\n".join(el) + "\n")
    return {"NI": len(rows)}


# ---------------------------------------------------------------- tools
def _docker(script: str, gb: float = 4.0) -> str:
    cmd = ["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
           f"--memory={gb}g", f"--memory-swap={gb}g", "--cpus=2", "-v", f"{HW}:/work/hw", IMAGE, "bash", "-c",
           f"source /OpenROAD-flow-scripts/env.sh > /dev/null && {script}"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"docker failed ({r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r.stdout


def _cont(p: Path) -> str:
    return "/work/hw/" + str(p.resolve().relative_to(HW))


def cell_models() -> Path:
    """Functional Verilog of the ASAP7 TT cells (Yosys read_liberty), and the liberty files for OpenSTA."""
    out = LIBDIR / "cells_tt.v"
    if out.exists():
        return out
    LIBDIR.mkdir(parents=True, exist_ok=True)
    cp = " ".join(f"{PLAT}/lib/NLDM/{f}" for f in TT_LIBS)
    _docker(f"cd {_cont(LIBDIR)} && for f in {cp}; do b=$(basename $f); "
            f"if [ -f $f ]; then cp $f .; else zcat $f.gz > $b; fi; done && "
            f"cp {PLAT}/lib/NLDM/fakeregfile_64x64.lib .")
    subprocess.check_call([str(OSS / "yosys"), "-q", "-p",
                           f"read_liberty -ignore_miss_func -ignore_miss_dir {' '.join(TT_LIBS)}; proc; opt_clean; "
                           "write_verilog -noattr cells_raw.v"], cwd=LIBDIR)
    # every storage element starts at 0 (a real flip-flop powers up at 0 or 1): with X initial values the
    # synthesized reset logic stays X in a 4-state simulation (X-pessimism of reconvergent logic) and the core
    # never leaves reset
    txt = re.sub(r"^(\s*)reg (\w+);$", r"\1reg \2;\n\1initial \2 = 1'b0;", (LIBDIR / "cells_raw.v").read_text(),
                 flags=re.M)
    out.write_text(txt)
    return out


def design_files(design: str, n: int) -> dict:
    run = RUNS / f"asap7_{design}_n{n}"
    res = run / "results" / "asap7" / design / "base"
    stage = "final" if design == "rescale_lane" else STAGE[n]
    if stage == "final":
        return {"stage": stage, "odb": res / "6_final.odb", "sdc": res / "6_final.sdc", "v": res / "6_final.v",
                "spef": res / "6_final.spef"}
    v = PWR / f"{design}_n{n}_{stage}.v"
    if not v.exists():
        PWR.mkdir(parents=True, exist_ok=True)
        _docker(f"openroad -no_init -exit <(echo 'read_db {_cont(res / '5_1_grt.odb')}; "
                f"write_verilog {_cont(v)}')")
    return {"stage": stage, "odb": res / "5_1_grt.odb", "sdc": res / "5_1_grt.sdc", "v": v, "spef": None}


def compile_sim(design: str, n: int, files: dict) -> Path:
    vvp = PWR / f"{design}_n{n}_{files['stage']}.vvp"
    if vvp.exists() and vvp.stat().st_mtime > files["v"].stat().st_mtime:
        return vvp
    tb = SIM / ("lane_tb.v" if design == "rescale_lane" else "core_tb.v")
    top = "lane_tb" if design == "rescale_lane" else "core_tb"
    cmd = [str(OSS / "iverilog"), "-g2012", "-o", str(vvp), "-s", top]
    if design != "rescale_lane":
        cmd += ["-P", f"core_tb.N={n}"]
    cmd += [str(tb), str(files["v"]), str(cell_models()), str(SIM / "fakeregfile_64x64_func.v"),
            str(physical_stubs(files["v"]))]
    subprocess.check_call(cmd)
    return vvp


PHYSICAL = re.compile(r"^(TAPCELL|FILLER|DECAP)\w*_ASAP7_75t_[RLS]L?$")


def physical_stubs(netlist: Path) -> Path:
    """Empty modules for the physical-only cells (tap, filler, decap) a netlist written from the database holds;
    any other cell without a model is an error."""
    known = set(re.findall(r"^module (\w+)", cell_models().read_text(), re.M)) | {"fakeregfile_64x64"}
    used = set(re.findall(r"^ (\w+) +\\?\S+ *\(", netlist.read_text(), re.M))
    missing = sorted(used - known)
    bad = [c for c in missing if not PHYSICAL.match(c)]
    if bad:
        raise RuntimeError(f"cells without a simulation model in {netlist}: {bad}")
    PWR.mkdir(parents=True, exist_ok=True)
    out = PWR / f"{netlist.parent.parent.parent.parent.parent.name}_{netlist.stem}.stubs.v" \
        if netlist.parent.name == "base" else PWR / f"{netlist.stem}.stubs.v"
    out.write_text("".join(f"module {c}; endmodule\n" for c in missing) or "// none\n")
    return out


def run_sim(vvp: Path, d: Path, plus: dict) -> dict:
    args = [str(OSS / "vvp"), "-n", str(vvp)] + [f"+{k}={v}" for k, v in plus.items() if k != "macs"]
    r = subprocess.run(args, cwd=d, capture_output=True, text=True)
    m = re.search(r"RESULT (.*)", r.stdout)
    if not m:
        raise RuntimeError(f"simulation failed in {d}:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", m.group(1))}


def run_sta(design: str, d: Path, files: dict, scope: str) -> dict:
    libs = " ".join(_cont(LIBDIR / f) for f in TT_LIBS + ["fakeregfile_64x64.lib"])
    par = f"read_spef {_cont(files['spef'])}" if files["spef"] else \
        f"source {PLAT}/setRC.tcl; estimate_parasitics -placement"
    tcl = d / "power.tcl"
    tcl.write_text(f"""foreach l {{{libs}}} {{ read_liberty $l }}
read_db {_cont(files['odb'])}
read_sdc {_cont(files['sdc'])}
{par}
read_vcd -scope {scope} {_cont(d / 'act.vcd')}
puts "=== ANNOTATION"
report_activity_annotation
puts "=== POWER"
report_power
puts "=== SLACK"
puts "wns [sta::worst_slack_cmd max]"
puts "=== INSTANCES"
report_power -instances [get_cells *]
puts "=== END"
""")
    out = _docker(f"openroad -no_init -exit {_cont(tcl)}")
    (d / "sta.log").write_text(out)
    sec = dict(re.findall(r"=== (\w+)\n(.*?)(?==== )", out, re.S))
    groups = parse_power_groups(sec["POWER"])
    inst = parse_instance_power(sec["INSTANCES"])
    wns = float(re.search(rf"wns {_F}", sec["SLACK"]).group(1))
    return {"share": parse_annotation(sec["ANNOTATION"]), "groups": groups, "inst": inst, "wns": wns}


# ---------------------------------------------------------------- main
def _core_row(n: int, case: str, keep: bool) -> dict:
    files = design_files("ws_core", n)
    d = PWR / f"ws_core_n{n}_{case}"
    x, w = core_case(case, n)
    plus = write_core_stim(d, x, w, n)
    sim = run_sim(compile_sim("ws_core", n, files), d, plus)
    sta = run_sta("ws_core", d, files, "core_tb/dut")
    if not keep:
        (d / "act.vcd").unlink(missing_ok=True)
    sp = split_by_prefix(sta["inst"], {"array": "u_array/", "macro": "u_acc/g_m"})
    macro = sum(t for name, *_v, t in sta["inst"] if re.match(r"u_acc/g_m\[\d+\]\.u_rf$", name))
    total = sum(r[4] for r in sta["inst"]) - macro
    leak = sum(r[3] for r in sta["inst"] if not re.match(r"u_acc/g_m\[\d+\]\.u_rf$", r[0]))
    cyc = sim["cycles"]
    mpc = plus["macs"] / cyc
    p_tot, p_arr = total * 1e3, sp["array"] * 1e3
    return {"design": "ws_core", "n": n, "case": case, "stage": files["stage"],
            "parasitics": "spef" if files["spef"] else "placement", "corner": "TT 0.70 V", "clock_ps": CLOCK_PS,
            "cycles": cyc, "annotated_share": sta["share"], "p_total_mw": p_tot, "p_array_mw": p_arr,
            "p_control_mw": p_tot - p_arr, "p_clock_mw": sta["groups"]["Clock"][3] * 1e3, "p_rescale_mw": "", "p_leak_mw": leak * 1e3, "p_macro_mw": macro * 1e3,
            "macs_per_cycle": mpc, "pj_per_mac": pj_per_op(p_arr, 1000.0 / CLOCK_PS, mpc),
            "pj_per_mac_core": pj_per_op(p_tot, 1000.0 / CLOCK_PS, mpc), "pj_per_rescale_op": "",
            "wns_ps_tt": sta["wns"] * (1e12 if abs(sta["wns"]) < 1e-3 else 1.0), "check_errors": sim["errors"]}


def _lane_row(case: str, keep: bool) -> dict:
    files = design_files("rescale_lane", 1)
    d = PWR / f"rescale_lane_{case}"
    plus = write_lane_stim(d, lane_case(case))
    sim = run_sim(compile_sim("rescale_lane", 1, files), d, plus)
    sta = run_sta("rescale_lane", d, files, "lane_tb/dut")
    if not keep:
        (d / "act.vcd").unlink(missing_ok=True)
    p = sum(r[4] for r in sta["inst"]) * 1e3
    return {"design": "rescale_lane", "n": 1, "case": case, "stage": "final", "parasitics": "spef",
            "corner": "TT 0.70 V", "clock_ps": CLOCK_PS, "cycles": sim["cycles"], "annotated_share": sta["share"],
            "p_total_mw": p, "p_array_mw": "", "p_control_mw": "", "p_clock_mw": sta["groups"]["Clock"][3] * 1e3,
            "p_rescale_mw": p,
            "p_leak_mw": sum(r[3] for r in sta["inst"]) * 1e3, "p_macro_mw": 0.0, "macs_per_cycle": "",
            "pj_per_mac": "", "pj_per_mac_core": "",
            "pj_per_rescale_op": pj_per_op(p, 1000.0 / CLOCK_PS, plus["NI"] / sim["cycles"]),
            "wns_ps_tt": sta["wns"] * (1e12 if abs(sta["wns"]) < 1e-3 else 1.0), "check_errors": sim["errors"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", nargs="*", type=int, default=[4, 8])
    ap.add_argument("--cases", nargs="+", default=CASES)
    ap.add_argument("--lane", action="store_true", help="also the rescale lane cases")
    ap.add_argument("--keep-vcd", action="store_true")
    a = ap.parse_args(argv)
    old = []
    if OUT.exists():
        with open(OUT) as f:
            old = list(csv.DictReader(f))
    rows = []
    for n in a.n:
        for c in a.cases:
            t0 = time.time()
            r = _core_row(n, c, a.keep_vcd)
            rows.append(r)
            print(f"ws_core n={n} {c}: {r['p_total_mw']:.3f} mW, array {r['p_array_mw']:.3f} mW, "
                  f"{r['pj_per_mac']:.4f} pJ/MAC, share {r['annotated_share']:.3f}, errors {r['check_errors']}, "
                  f"{time.time() - t0:.0f} s", flush=True)
    if a.lane:
        for c in LANE_CASES:
            r = _lane_row(c, a.keep_vcd)
            rows.append(r)
            print(f"lane {c}: {r['p_rescale_mw']:.3f} mW, {r['pj_per_rescale_op']:.4f} pJ/op, "
                  f"share {r['annotated_share']:.3f}, errors {r['check_errors']}", flush=True)
    new = {(str(r["design"]), str(r["n"]), r["case"]) for r in rows}
    keep = [r for r in old if (r["design"], r["n"], r["case"]) not in new]
    for r in rows:
        for k, v in r.items():
            if isinstance(v, float):
                r[k] = round(v, 6)
    allr = keep + rows
    allr.sort(key=lambda r: (r["design"], int(r["n"]), r["case"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(allr)
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])
