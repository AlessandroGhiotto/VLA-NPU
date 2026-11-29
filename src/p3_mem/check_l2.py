#!/usr/bin/env python3
"""Part 3b, Task 8: PyTorchSim check of the L2 (run: container; compare: host).

  docker exec torchsim bash -lc "cd /workspace/3-MDP && python3 src/p3_mem/check_l2.py run \
      --config /workspace/3-MDP/configs/pytorchsim/p3b_l2_4mb.yml --steps 4"
  python3 src/p3_mem/check_l2.py compare      # -> results/p3_mem/check_l2.csv

Workload: a denoising loop over one MLP block shaped like RoboDual's spec_denoise MLP (16 tokens, two GEMMs,
x <- (x @ W_up) @ W_down, fp32, no activation so that Inductor keeps exactly one kernel per GEMM), scaled to width
512 / hidden 1536 so that each weight is 3 MB and the two weights (6 MB) are bracketed by the L2 sizes 0 / 4 / 16 MB.
Each step is one launch with a barrier after it; the weights keep their addresses across launches.

Pinned set: hierarchy.l2_plan on the two weights (saved bytes from the cost model): 0 MB none, 4 MB W_up, 16 MB both.
Marking: TOGSim caches a DRAM request only if its address range is in the kernel's SRAM plan (attribute YAML
`sram_alloc`, written at every kernel launch from TOGSimulator.ALLOC_POOL). The run marks each pinned weight with
TOGSimulator.sram_alloc(name, [data_ptr, data_ptr + bytes]) before the first launch. Inductor's wrapper would also mark
every graph input and intermediate buffer when no SRAM buffer plan is set (sram_plan_prefix with an empty
CONFIG_SRAM_BUFFER_PLAN), so the run sets SRAM_BUFFER_PLAN_PATH to configs/pytorchsim/sram_plan_none.py, which names
no real buffer: only the weights marked here are cacheable. PyTorchSim itself is not modified.
Diagnostic config p3b_l2_16mb_icnt8 (8 core interconnect ports instead of 4, --steps 4 only): same warm cycles, so the
L2 hit bandwidth is set by the memory side (one 32 B request per channel per cycle), not by the core ports.

L2 statistics: TOGSim prints the cache counters of channel 0 only (L2DataCache::print_stats, l_id == 0) and only at the
end; the channel hash spreads the requests evenly, so the totals are channel 0 x channels. Per-launch numbers come from
two runs per config: --steps 1 (the cold launch) and --steps 4; launches 2-4 = (run 4 - run 1) / 3.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "src" / "common")]

M, D, F = 16, 512, 1536         # tokens, width, MLP hidden
EB = 4                          # fp32
WEIGHTS = {"W_up": (D, F), "W_down": (F, D)}
CONFIGS = {0: "p3b_l2_0mb", 4: "p3b_l2_4mb", 16: "p3b_l2_16mb"}
STEPS = (1, 4)
OUT = REPO / "results" / "p3_mem" / "check_l2.csv"

KSUM = re.compile(r"Kernel (\d+) execution summary - Started at: \d+ cycles, Total compute time: (\d+) cycles")
HIT = re.compile(r"Cache Hit : (\d+), Cache Miss : (\d+)")
CH = re.compile(r"\[DRAM\] channel (\d+) \|.*\| (\d+) reads, (\d+) writes")
TOTAL = re.compile(r"Total execution cycles: (\d+)")


def l2_mb(config_text):
    """Total L2 MB of a TOGSim config (0 without a data cache): sets x line x assoc per channel x channels."""
    m = re.search(r"^l2d_config:\s*\w:(\d+):(\d+):(\d+)", config_text, re.M)
    if not m or not re.search(r"^l2d_type:\s*datacache", config_text, re.M):
        return 0
    ch = int(re.search(r"^dram_channels:\s*(\d+)", config_text, re.M).group(1))
    s, line, a = map(int, m.groups())
    return s * line * a * ch / 2 ** 20


# ---- model side (host; also imported in the container for the pinned set) ----

def model_kernels():
    import kernels as KM
    ks = []
    for i, (name, (k, n)) in enumerate(WEIGHTS.items()):
        op = KM.Op(i, "mm.default", "gemm", M * n, [("I0", M * k * EB), (name, k * n * EB)], [("B0", M * n * EB)],
                   {"M": M, "N": n, "K": k})
        ks.append(KM.group([op], ("B0",))[0])
    return ks


def model_hw():
    import cost_model as CM
    return CM.Hardware(64, 64 << 10, 51.2, 1.0, EB, "heuristic", {}, True)    # PyTorchSim: free weight preload


def model_params():
    import cost_model as CM
    return CM.load_params(REPO / "configs" / "p3" / "cost_params_fill.json")


def model_rows():
    import hierarchy as H
    hw, prm = model_hw(), model_params()
    return [H._row(k, hw, prm, "blk", i, 1) for i, k in enumerate(model_kernels())]


def pinned(mb):
    """Weights the part-3b plan pins in an L2 of `mb` MB (hierarchy.l2_plan, saved bytes = the cost model's)."""
    import hierarchy as H
    rows = model_rows()
    items = [{"name": n, "system": "S1", "bytes": float(k * nn * EB),
              "saved_per_s": sum(r["by_buffer"].get(n, 0) for r in rows), "keys": (("blk", n),)}
             for n, (k, nn) in WEIGHTS.items()]
    return [n for _, n in sorted(H.l2_plan(items, mb), key=lambda x: list(WEIGHTS).index(x[1]))]


# ---- run (container) ----

def run(a):
    import torchsim_common as C
    a.config = str(Path(a.config).resolve())
    stem = Path(a.config).stem
    mb = l2_mb(Path(a.config).read_text())
    out = C.RESULTS / stem / "check_l2" / f"steps{a.steps}"
    out.mkdir(parents=True, exist_ok=True)
    import os
    os.environ["SRAM_BUFFER_PLAN_PATH"] = str(C.CONFIGS / "sram_plan_none.py")
    C.tee_output(out / "stdout.log")
    C.setup(out, a.config)
    sys.path.insert(1, str(REPO / "src" / "p2_dse"))
    sys.path.insert(1, str(REPO / "src" / "p3_quant"))
    pins = pinned(mb) if a.pin is None else [p for p in a.pin.split(",") if p]

    import torch
    from Simulator.simulator import TOGSimulator

    dev = torch.device("npu:0")
    g = torch.Generator().manual_seed(0)
    # TOGSim computes request addresses as (base + tile_offset + idx * elem_bits + 7) >> 3 (TOGSim/src/Instruction.cc:111,
    # operator precedence; base = data_ptr in bytes and tile_offset in elements, TileGraphParser.cc:357, are shifted
    # too). A tensor at data_ptr P therefore sits near P/8 in the simulated address space: two tensors closer than 8x
    # their size alias (first spike: W_up hit lines W_down had filled), and the tiles of one tensor overlap each other
    # (the cold launch shows ~48% "hits"; warm launches are unaffected). The weights are views of one buffer, gap apart.
    gap = 8 * max(k * n * EB for k, n in WEIGHTS.values()) + (1 << 20)
    buf = torch.zeros(gap * len(WEIGHTS) // EB)
    w = {}
    for i, (n, s) in enumerate(WEIGHTS.items()):
        v = buf[i * gap // EB: i * gap // EB + s[0] * s[1]].view(*s)
        v.copy_(torch.randn(*s, generator=g) / s[0] ** 0.5)
        w[n] = v
    buf = buf.to(dev)
    w = {n: buf[i * gap // EB: i * gap // EB + s[0] * s[1]].view(*s) for i, (n, s) in enumerate(WEIGHTS.items())}
    x = torch.randn(M, D, generator=g).to(dev)
    blk = torch.compile(dynamic=False)(lambda x, wu, wd: (x @ wu) @ wd)
    marks = {}
    for n in pins:
        t = w[n]
        rng = [t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()]
        TOGSimulator.sram_alloc(n, rng)
        marks[n] = rng
    print(f"[check_l2] L2 {mb:g} MB, pinned {pins}, marks {{n: hex}} =",
          {n: [hex(v) for v in r] for n, r in marks.items()}, flush=True)
    launches = []
    with torch.no_grad(), TOGSimulator(config_path=a.config) as sim:
        for s in range(a.steps):
            launches.append({"step": s, "first_kernel": sim._next_kernel_id})
            x = torch.npu.launch_model(blk, x, w["W_up"], w["W_down"], stream_index=0, timestamp=0)
            torch.npu.synchronize()
            if isinstance(x, (tuple, list)):
                x = x[0]
    C.require_stats(out / "stdout.log")
    (out / "meta.json").write_text(json.dumps({"config": a.config, "l2_mb": mb, "steps": a.steps, "pinned": pins,
                                               "marks": marks, "launches": launches, "M": M, "D": D, "F": F},
                                              indent=2))
    st = parse(out)
    print("[check_l2]", json.dumps({k: v for k, v in st.items() if k != "kernels"}), flush=True)


def parse(out):
    """Per-launch kernel cycles and run totals (DRAM reads / writes in 32 B requests, L2 hits / misses x channels)."""
    text = (out / "stdout.log").read_text(errors="replace")
    meta = json.loads((out / "meta.json").read_text())
    cyc = {int(k): int(c) for k, c in KSUM.findall(text)}
    L = meta["launches"]
    per = []
    for i, l in enumerate(L):
        end = L[i + 1]["first_kernel"] if i + 1 < len(L) else max(cyc) + 1
        ks = sorted(k for k in cyc if l["first_kernel"] <= k < end)
        per.append([cyc[k] for k in ks])
    chans = {int(c): (int(r), int(wr)) for c, r, wr in CH.findall(text)}
    hm = HIT.findall(text)
    nch = len(chans) or 4
    h, m = (int(hm[-1][0]) * nch, int(hm[-1][1]) * nch) if hm else (0, 0)
    return {"kernels": per, "dram_reads": sum(r for r, _ in chans.values()),
            "dram_writes": sum(wr for _, wr in chans.values()), "l2_hits": h, "l2_misses": m,
            "total_cycles": int(TOTAL.findall(text)[-1])}


# ---- compare (host) ----

def compare():
    """Per config: one row per kernel (cold launch 1 and the mean of the warm launches 2-4, model predictions) and two
    block rows (launch 1, launches 2-4) with DRAM bytes and L2 hits / misses. Model columns: model_l2 = the part-3b model
    (hierarchy.system_time_l2, configs/p3/cost_params_fill.json, L2_BYTES_PER_LANE_CYCLE as set in hierarchy.py),
    model_l2_bw4 = the same with the original assumption of 4 B per lane per cycle, model_nofill = model_l2 with the
    fill term off (to separate the fill term from the L2 term), model_no_l2 = nothing pinned. The cold launch's DRAM
    bytes are below the true value: TOGSim's address bug (see run) makes tiles of one tensor alias, so part of the
    first read hits lines another tile filled. Warm launches have every pinned line resident, so they are exact."""
    import dataclasses
    sys.path[:0] = [str(REPO / "src" / "p2_dse"), str(REPO / "src" / "p3_quant")]
    import hierarchy as H
    hw, prm = model_hw(), model_params()
    prm_nf = dataclasses.replace(prm, fill=False)
    rows_m = model_rows()
    req = 32

    def pred(rs, p=prm, bw=None):
        keep = H.L2_BYTES_PER_LANE_CYCLE
        H.L2_BYTES_PER_LANE_CYCLE = bw or keep
        try:
            return H.system_time_l2(rs, hw.lanes, hw.bw_gbs, hw.freq_ghz, p) * 1e9
        finally:
            H.L2_BYTES_PER_LANE_CYCLE = keep

    out_rows = []
    for mb, stem in CONFIGS.items():
        runs = {}
        for s in STEPS:
            d = REPO / "results" / stem / "check_l2" / f"steps{s}"
            if not (d / "meta.json").exists():
                print("missing", d)
                break
            runs[s] = (parse(d), json.loads((d / "meta.json").read_text()))
        if len(runs) < len(STEPS):
            continue
        (r1, m1), (r4, m4) = runs[1], runs[4]
        pins = m4["pinned"]
        sr = H.split_rows(rows_m, frozenset(("blk", n) for n in pins))
        n_w = len(r4["kernels"]) - 1
        for i, krow in enumerate(sr):
            cold = r1["kernels"][0][i]
            warm = [r4["kernels"][j][i] for j in range(1, len(r4["kernels"]))]
            wm = sum(warm) / len(warm)
            p, p4, pnf = pred([krow]), pred([krow], bw=4), pred([krow], prm_nf)
            wname = list(WEIGHTS)[i]
            l2b = krow["l2"]
            fixed = krow["lat"] + prm.c_tile * krow["tile_iters"]
            out_rows.append({
                "l2_mb": mb, "config": stem, "kernel": f"{wname} {M}x{WEIGHTS[wname][1]}x{WEIGHTS[wname][0]}",
                "pinned": wname in pins, "cycles_cold": cold, "cycles_warm": round(wm, 1),
                "warm_spread": max(warm) - min(warm), "model_l2": round(p, 1), "model_l2_bw4": round(p4, 1),
                "model_nofill": round(pnf, 1), "model_no_l2": round(H.row_cycles(krow, hw, prm), 1),
                "err_warm": p / wm - 1, "err_warm_bw4": p4 / wm - 1, "err_warm_nofill": pnf / wm - 1,
                "model_dram_bytes": krow["dram"], "model_l2_bytes": l2b,
                "l2_bytes_per_cycle_warm": round(l2b / wm, 2) if l2b else "",
                "l2_bytes_per_cycle_net": round(l2b / (wm - fixed), 2) if l2b else "",
            })
        # per-launch totals: run 1 = launch 1, (run 4 - run 1) / 3 = mean of launches 2-4
        tot = {k: ((r4[k] - r1[k]) / n_w) for k in ("dram_reads", "dram_writes", "l2_hits", "l2_misses")}
        for kind, src in (("launch 1", r1), ("launches 2-4 mean", tot)):
            out_rows.append({
                "l2_mb": mb, "config": stem, "kernel": f"block ({kind})", "pinned": "+".join(pins),
                "cycles_cold": sum(r1["kernels"][0]) if kind == "launch 1" else "",
                "cycles_warm": round(sum(sum(k) for k in r4["kernels"][1:]) / n_w, 1) if kind != "launch 1" else "",
                "model_l2": round(pred(sr), 1), "model_l2_bw4": round(pred(sr, bw=4), 1),
                "model_nofill": round(pred(sr, prm_nf), 1),
                "model_no_l2": round(sum(H.row_cycles(r, hw, prm) for r in sr), 1),
                "sim_dram_bytes": round(src["dram_reads"] * req + src["dram_writes"] * req),
                "sim_l2_hits": round(src["l2_hits"]), "sim_l2_misses": round(src["l2_misses"]),
                "sim_hit_rate": round(src["l2_hits"] / (src["l2_hits"] + src["l2_misses"]), 4)
                if src["l2_hits"] + src["l2_misses"] else "",
                "model_dram_bytes": sum(r["dram"] for r in sr), "model_l2_bytes": sum(r["l2"] for r in sr),
            })
            if kind != "launch 1":
                b = out_rows[-1]
                for k, col in (("err_warm", "model_l2"), ("err_warm_bw4", "model_l2_bw4"),
                               ("err_warm_nofill", "model_nofill")):
                    b[k] = b[col] / b["cycles_warm"] - 1
    fields = ["l2_mb", "config", "kernel", "pinned", "cycles_cold", "cycles_warm", "warm_spread", "model_l2",
              "model_l2_bw4", "model_nofill", "model_no_l2", "err_warm", "err_warm_bw4", "err_warm_nofill",
              "sim_dram_bytes", "model_dram_bytes", "sim_l2_hits", "sim_l2_misses", "sim_hit_rate", "model_l2_bytes",
              "l2_bytes_per_cycle_warm", "l2_bytes_per_cycle_net"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for r in out_rows:
            wr.writerow({k: (f"{v:+.4f}" if k.startswith("err") else v) for k, v in r.items()})
    print(f"L2_BYTES_PER_LANE_CYCLE = {H.L2_BYTES_PER_LANE_CYCLE}")
    for r in out_rows:
        e = "  ".join(f"{k[4:] or 'err'} {r[k]:+.1%}" for k in ("err_warm", "err_warm_bw4", "err_warm_nofill") if k in r)
        print(f"{r['config']:>12s} {r['kernel']:>26s} pin {str(r['pinned']):>12s} cold {r['cycles_cold']!s:>7} "
              f"warm {r['cycles_warm']!s:>8} model {r['model_l2']:>9} bw4 {r['model_l2_bw4']:>9} "
              f"hit {r.get('sim_hit_rate', '')!s:>6} dram sim/model {r.get('sim_dram_bytes', '')}/{r['model_dram_bytes']:.0f}"
              f" L2 B/cyc {r.get('l2_bytes_per_cycle_warm', '')}/{r.get('l2_bytes_per_cycle_net', '')}  {e}")
    for k in ("err_warm", "err_warm_bw4", "err_warm_nofill"):
        for sel, lab in ((lambda r: r["pinned"] is True, "pinned kernels"), (lambda r: r["pinned"] is False, "unpinned kernels"),
                         (lambda r: r["kernel"].startswith("block") and k in r, "warm blocks")):
            a = [abs(r[k]) for r in out_rows if k in r and sel(r)]
            if a:
                print(f"{k:>16s} {lab:>16s}: median |err| {sorted(a)[len(a) // 2]:.1%}, worst {max(a):.1%}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--steps", type=int, default=4)
    r.add_argument("--pin", default=None, help="comma list of weights to mark (default: hierarchy.l2_plan)")
    sub.add_parser("compare")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    else:
        compare()


if __name__ == "__main__":
    main()
