#!/usr/bin/env python3
"""Part 3b, Task 9: PyTorchSim check of the shared-LPDDR contention rule with two identical engines
(run: container; compare: host).

  docker exec torchsim bash -lc "cd /workspace/3-MDP && python3 src/p3_mem/check_two_core.py run --variant full"
  docker exec torchsim bash -lc "cd /workspace/3-MDP && python3 src/p3_mem/check_two_core.py run --variant partial"
  python3 src/p3_mem/check_two_core.py compare      # -> results/p3_mem/check_two_core.csv
  python3 src/p3_mem/check_two_core.py timeline --variant full|partial   # kernels.csv from stdout.log (run does it)
compare reads only committed files: meta.json, ops_S1.csv, ops_S2.csv and kernels.csv (the per-kernel timeline;
stdout.log, gitignored, is the fallback).

Hardware: configs/pytorchsim/p3b_c2_64x64.yml = two cores of edge_64x64_lpddr5.yml (64x64 array, 64 lanes x 64 KB,
1 GHz) sharing one LPDDR5 x4 (51.2 GB/s). Stream i runs on partition i = core i.
Workloads (src/p2_alignment/spot_layers.py, random weights, fp32, heuristic tiling, attention decomposed):
  pi05_expert     one π0.5 action-expert layer (50 tokens against 968 prefix K/V)
  pi05_gemma_768  one Gemma-2B layer of π0.5's prefix at 768 tokens
Each variant is one TOGSim session of three phases separated by a device synchronisation (TOGSim simulates only at a
sync, and every kernel enqueued before it arrives at the same cycle): s1_alone (S1 on stream 1 = core 1), s2_alone
(S2 on stream 0 = core 0), both (S2's launches, then S1's, all enqueued together).
  full     S1 = pi05_expert x4 alone, x32 in both; S2 = pi05_gemma_768 x1. The 32 S1 launches outlast S2: S2 has S1
           next to it during its whole run (u1 = 1), and the S1 launches that end before S2 ends had S2 next to them
           during their whole run (u2 = 1). In the model every fp32 layer on this hardware is memory-bound (rho ~ 1),
           so at u = 1 the fair and split rules predict nearly the same time.
  partial  S1 = pi05_expert x8, S2 = pi05_expert x2 (the same layer on the other core): S2 is busy during only part of
           S1's window of 8 launches (u2 < 1), where fair (u2 rho2 m1) and split (m1) differ.
Measured: S1 = mean span of one launch (first kernel start to last kernel end; launches run back to back on core 1);
S2 = span of its launch. Slowdown = concurrent / alone. u1 and u2 are measured as the fraction of a system's span during
which the other core had a kernel running.
Model (cost_model + kernels.group on the recorded ops of the same modules, Hardware as PyTorchSim: heuristic tiles,
free weight preload): t = sum of kernel cycles, m = sum of kernel DRAM bytes / (eta BW) (the DRAM-busy time of
contention.py). Predictions: fair  S1 t1 + u2 rho2 m1,  S2 t2 + u1 rho1 m2  (rho = m / t, contention.s1_time_shared
with the measured u); split (beta = 0.5)  S1 t1 + m1,  S2 t2 + m2. Parameter sets: configs/p3/cost_params_fill.json (the
part-3b refit) and configs/p2/cost_params.json (part 2, reference).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "src" / "common"), str(REPO / "src" / "p2_dse"),
                str(REPO / "src" / "p2_alignment"), str(REPO / "src" / "p2_workloads")]

CONFIG = REPO / "configs" / "pytorchsim" / "p3b_c2_64x64.yml"
STREAM = {"S2": 0, "S1": 1}
# alone (edge_64x64_lpddr5 spot runs): pi05_expert 3.82 M, pi05_gemma_768 84.6 M cycles
VARIANTS = {
    "full": {"layers": {"S1": "pi05_expert", "S2": "pi05_gemma_768"}, "alone": {"S1": 4, "S2": 1},
             "both": {"S1": 32, "S2": 1}},
    "partial": {"layers": {"S1": "pi05_expert", "S2": "pi05_expert"}, "alone": {"S1": 8, "S2": 2},
                "both": {"S1": 8, "S2": 2}},
}
PARAMS = {"fill": REPO / "configs" / "p3" / "cost_params_fill.json", "p2": REPO / "configs" / "p2" / "cost_params.json"}
OUT = REPO / "results" / "p3_mem" / "check_two_core.csv"


def run_dir(variant):
    return REPO / "results" / CONFIG.stem / ("check_two_core" if variant == "full" else f"check_two_core_{variant}")


# ---- run (container) ----

def run(variant):
    import torchsim_common as C
    V = VARIANTS[variant]
    out = run_dir(variant)
    out.mkdir(parents=True, exist_ok=True)
    C.tee_output(out / "stdout.log")
    C.setup(out, str(CONFIG))
    import torch
    import record_common as RC
    import record_ops
    import spot_layers as SL
    import torch._inductor.fx_passes.fuse_attention as fa
    from Simulator.simulator import TOGSimulator
    from torch.nn.attention import SDPBackend, sdpa_kernel
    fa._sfdp_init = lambda: None        # keep the explicit attention (as spot_layers.run for non-fused layers)

    dev = torch.device("npu:0")
    mods, outs = {}, {}
    for s, layer in V["layers"].items():
        mod, args = SL.build(layer)
        mod = mod.eval()
        with torch.no_grad(), RC.sdpa_policy(False), sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            rows, o = record_ops.record(mod, args)
        with (out / f"ops_{s}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        outs[s] = o
        mods[s] = (torch.compile(dynamic=False)(mod.to(dev)), tuple(x.to(dev) for x in args))
        print(f"[check_two_core] {s} = {layer}: {len(rows)} ops", flush=True)

    def launch(s):
        opt, args = mods[s]
        torch.npu.launch_model(opt, *args, stream_index=STREAM[s], timestamp=0)

    phases = []
    with torch.no_grad(), RC.sdpa_policy(False), sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
        with TOGSimulator(config_path=str(CONFIG)) as sim:
            for name, plan in (("s1_alone", ["S1"] * V["alone"]["S1"]), ("s2_alone", ["S2"] * V["alone"]["S2"]),
                               ("both", ["S2"] * V["both"]["S2"] + ["S1"] * V["both"]["S1"])):
                first = sim._next_kernel_id        # exact: the previous synchronize drained the launch thread
                for s in plan:
                    launch(s)
                torch.npu.synchronize()
                phases.append({"phase": name, "plan": plan, "first_kernel": first, "end_kernel": sim._next_kernel_id})
                print(f"[check_two_core] phase {name} enqueued, kernels {first}..{sim._next_kernel_id}", flush=True)
    C.require_stats(out / "stdout.log")
    (out / "meta.json").write_text(json.dumps({"config": str(CONFIG), "variant": variant, "layers": V["layers"], "streams": STREAM,
                                               "outputs": outs, "phases": phases}, indent=1))
    write_timeline(out)
    print("[check_two_core] done", flush=True)


# ---- measurement (host) ----

def _busy(intervals, lo, hi):
    """Cycles in [lo, hi) covered by the union of the intervals."""
    tot, cur = 0, lo
    for s, e in sorted(intervals):
        s, e = max(s, cur), min(e, hi)
        if e > s:
            tot += e - s
            cur = e
    return tot


TIMELINE_FIELDS = ["phase", "partition", "kernel", "start", "cycles"]


def write_timeline(d):
    """kernels.csv next to meta.json: the per-kernel timeline of the run (committed; stdout.log is gitignored)."""
    import parse_togsim
    meta = json.loads((d / "meta.json").read_text())
    rows = []
    for k in parse_togsim.kernel_times(d / "stdout.log"):
        ph = next((p["phase"] for p in meta["phases"] if p["first_kernel"] <= k["kernel"] < p["end_kernel"]), "")
        rows.append({"phase": ph, **{f: k[f] for f in TIMELINE_FIELDS[1:]}})
    with (d / "kernels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TIMELINE_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {d / 'kernels.csv'} ({len(rows)} kernels)")


def timeline(d):
    """Per-kernel timeline [{'partition', 'kernel', 'start', 'cycles', 'end'}]: kernels.csv, else stdout.log."""
    if (d / "kernels.csv").exists():
        return [{"partition": int(r["partition"]), "kernel": int(r["kernel"]), "start": int(r["start"]),
                 "cycles": int(r["cycles"]), "end": int(r["start"]) + int(r["cycles"])}
                for r in csv.DictReader(open(d / "kernels.csv"))]
    import parse_togsim
    return parse_togsim.kernel_times(d / "stdout.log")


def measure(d):
    """Per phase: the launches of each system as [start, end, kernels], from the per-kernel timeline."""
    import parse_togsim
    meta = json.loads((d / "meta.json").read_text())
    ks = timeline(d)
    res = {}
    n_per = {}
    for ph in meta["phases"]:
        lo, hi = ph["first_kernel"], ph["end_kernel"]
        mine = [k for k in ks if lo <= k["kernel"] < hi]
        res[ph["phase"]] = {}
        for s, stream in meta["streams"].items():
            sk = sorted((k for k in mine if k["partition"] == stream), key=lambda k: k["kernel"])
            n_l = ph["plan"].count(s)
            if not n_l:
                continue
            if len(sk) % n_l:
                raise SystemExit(f"{ph['phase']} {s}: {len(sk)} kernels for {n_l} launches")
            n = len(sk) // n_l
            if n_per.setdefault(s, n) != n:
                raise SystemExit(f"{s}: {n} kernels per launch in {ph['phase']}, {n_per[s]} before")
            res[ph["phase"]][s] = [{"start": sk[i]["start"], "end": sk[i + n - 1]["end"],
                                    "kernels": [(k["start"], k["end"]) for k in sk[i:i + n]]}
                                   for i in range(0, len(sk), n)]
    return res, meta


# ---- model (host) ----

def model_tm(d, meta, prm_path):
    """{system: (t, m)} in cycles from the recorded ops: t = sum of kernel cycles, m = sum bytes / (eta BW)."""
    import cost_model as CM
    import kernels as KM
    prm = CM.load_params(prm_path)
    hw = CM.Hardware(64, 64 << 10, 51.2, 1.0, 4, "heuristic", {}, True)      # PyTorchSim: free weight preload
    out = {}
    for s in meta["layers"]:
        ks = KM.group(KM.load_ops(d / f"ops_{s}.csv"), meta["outputs"][s])
        t = m = 0.0
        for k in ks:
            c = CM.kernel_cost(k, hw, prm)
            t += c["cycles"]
            m += c["bytes"] / (CM.kernel_eta(k, prm) * hw.bytes_per_cycle)
        out[s] = (t, m, len(ks))
    return out


def variant_rows(variant):
    """Rows of one variant. Cases: S1 launches with S2 running during all of them (u2 ~ 1), S2's run with S1 running
    during all of it (u1 ~ 1), and S1's whole window of launches, during part of which S2 runs (u2 < 1: fair charges
    u2 rho2 m1, split always m1). u is measured: the fraction of the span during which the other core had a kernel."""
    import contention as CT
    d = run_dir(variant)
    if not (d / "meta.json").exists():
        print("missing", d)
        return []
    res, meta = measure(d)
    a1, a2 = res["s1_alone"]["S1"], res["s2_alone"]["S2"]
    b1, b2 = res["both"]["S1"], res["both"]["S2"]
    span = lambda ls: sum(l["end"] - l["start"] for l in ls)     # noqa: E731  (launches run back to back)
    t1_alone = span(a1) / len(a1)
    s2_lo, s2_hi = b2[0]["start"], b2[-1]["end"]
    inside = [l for l in b1 if l["end"] <= s2_hi]               # S1 launches with S2 running during all of them
    if b1[-1]["end"] < s2_hi:
        print(f"WARNING {variant}: S1 ends before S2 (u1 < 1)")
    w_lo, w_hi = b1[0]["start"], b1[-1]["end"]
    s1_kern = [iv for l in b1 for iv in l["kernels"]]
    s2_kern = [iv for l in b2 for iv in l["kernels"]]
    u1 = _busy(s1_kern, s2_lo, s2_hi) / (s2_hi - s2_lo)                         # S1 busy during S2's run
    u2_win = _busy(s2_kern, w_lo, w_hi) / (w_hi - w_lo)                         # S2 busy during S1's whole window
    n1, n2 = len(b1), len(b2)
    # (system, case, launches, measured alone, measured concurrent, measured u of the other system, model scale)
    cases = []
    if inside:
        u2_in = sum(_busy(s2_kern, l["start"], l["end"]) for l in inside) / span(inside)
        cases.append(("S1", "S2 running throughout", len(inside), t1_alone, span(inside) / len(inside), u2_in, 1, n2))
    cases += [("S2", "S1 running throughout", n2, a2[-1]["end"] - a2[0]["start"], s2_hi - s2_lo, u1, n2, n1),
              ("S1", f"window of {n1} launches, S2 part of it", n1, n1 * t1_alone, w_hi - w_lo, u2_win, n1, n2)]
    rows = []
    for pname, ppath in PARAMS.items():
        tm = model_tm(d, meta, ppath)
        for s, case, nl, alone, both, u, scale, n_o in cases:
            o = "S2" if s == "S1" else "S1"
            t, m, nk = tm[s][0] * scale, tm[s][1] * scale, tm[s][2]
            to, mo = tm[o][:2]
            # contention.s1_time_shared with the measured overlap: u = min(1, t_other / (k p1)) -> k = 1, p1 = t_other / u
            fair = CT.s1_time_shared(t, m, to, mo, 1, to / u, "fair")
            split = (CT.s1_time_shared(t, m, to, mo, 1, 1.0, "split", 0.5) if s == "S1"
                     else CT.s2_time_split(t, m, 0.5))
            # the DSE's u: min(1, t_other / (k p1)) from the other system's model time ALONE (all its launches in the
            # phase) over this system's model window, without the stretch contention adds (split does not use u)
            u_a = min(1.0, n_o * to / t)
            fair_a = CT.s1_time_shared(t, m, to, mo, 1, to / u_a, "fair")
            sd, sf, ss, sfa = both / alone, fair / t, split / t, fair_a / t
            rows.append({"variant": variant, "params": pname, "system": s, "layer": meta["layers"][s],
                         "other_layer": meta["layers"][o], "core": meta["streams"][s], "case": case,
                         "launches": nl, "cycles_alone": round(alone), "cycles_concurrent": round(both),
                         "slowdown_measured": round(sd, 4), "u_other_measured": round(u, 4),
                         "model_t": round(t), "model_m": round(m), "model_rho": round(m / t, 4),
                         "model_rho_other": round(mo / to, 4), "model_kernels": nk,
                         "model_t_over_sim_alone": round(t / alone, 4),
                         "slowdown_fair": round(sf, 4), "slowdown_split": round(ss, 4),
                         "err_fair": round(sf / sd - 1, 4), "err_split": round(ss / sd - 1, 4),
                         "u_other_alone_model": round(u_a, 4), "slowdown_fair_ualone": round(sfa, 4),
                         "slowdown_split_ualone": round(ss, 4), "err_fair_ualone": round(sfa / sd - 1, 4),
                         "err_split_ualone": round(ss / sd - 1, 4),
                         "cycles_fair_on_sim_alone": round(alone * sf), "cycles_split_on_sim_alone": round(alone * ss)})
    print(f"{variant}: S1 {n1} launches, {len(inside)} end before S2 ends; S2 run {s2_lo}..{s2_hi}, "
          f"S1 window {w_lo}..{w_hi}")
    return rows


def compare():
    rows = [r for v in VARIANTS for r in variant_rows(v)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['variant']:>7s} {r['params']:>4s} {r['system']} {r['case']:>36s} alone {r['cycles_alone']:>11} conc "
              f"{r['cycles_concurrent']:>11} meas x{r['slowdown_measured']:.3f} (u {r['u_other_measured']:.3f})  "
              f"fair x{r['slowdown_fair']:.3f} ({r['err_fair']:+.1%})  split x{r['slowdown_split']:.3f} "
              f"({r['err_split']:+.1%})  u_alone {r['u_other_alone_model']:.3f} fair x{r['slowdown_fair_ualone']:.3f} "
              f"({r['err_fair_ualone']:+.1%})  model t/sim {r['model_t_over_sim_alone']:.3f}")
    print(f"wrote {OUT.relative_to(REPO)}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "compare", "timeline"])
    ap.add_argument("--variant", choices=list(VARIANTS), default="full")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.variant)
    elif a.cmd == "timeline":
        write_timeline(run_dir(a.variant))
    else:
        compare()


if __name__ == "__main__":
    main()
