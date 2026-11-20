#!/usr/bin/env python3
"""What limits each system: share of its time on the array, the vector unit and DRAM, per setting (host).

The part-1 setup (fp32, PyTorchSim's tiling) and the designs chosen by the DSE (int8, traffic-minimising tiling)
are limited by different things, so a statement such as "the time is DRAM time" depends on the setting.
For each model and system the time of one inference is split as in cost_model.kernel_breakdown:
  array        array cycles of GEMMs, bmm and attention matmuls with the weight preload hidden (PyTorchSim's
               preload_free), i.e. the cycles the array spends multiplying or filling and draining
  weight wait  the extra array cycles of a physical array that waits R cycles for the next weights when a fold
               streams fewer than R rows (max(M, R) instead of M per fold): time spent moving weights into the array
  vector       vector-unit cycles (norms, softmax, activations, copies)
  DRAM         DRAM time not hidden behind compute
  fixed        per-kernel start-up latency
Settings: the part-1 edge NPU (64x64, 64 KB per lane, 51.2 GB/s, 1 GHz) in fp32 with PyTorchSim's tiling and in
int8 with the traffic-minimising tiling, and the cheapest one-NPU design (k = 1) of each operating point
(results/p2_dse/designs.csv, int8 allowed), at the clock it chose for each system.

  python3 src/p2_dse/bounds.py      (after dse.py)
  -> results/p2_dse/bounds.csv
"""
import csv
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(REPO / "src" / "common")]
import cost_model as CM  # noqa: E402
import realtime as RT  # noqa: E402

OUT = REPO / "results" / "p2_dse"
ELEM = {"fp32": 4, "bf16": 2, "int8": 1}


def split(key, system, hw, prm):
    """{array, weight_wait, vector, dram, fixed} in ms for one inference of a system."""
    free = CM.Hardware(**{**hw.__dict__, "preload_free": True})
    out = dict.fromkeys(("array", "weight_wait", "vector", "dram", "fixed"), 0.0)
    for st, (ks, mult) in RT.stage_kernels(key).items():
        if (st in RT.S2_STAGES) != (system == "S2"):
            continue
        reps = mult if system == "S2" else RT.MODELS[key]["steps"]
        for k in ks:
            c = CM.kernel_breakdown(k, hw, prm)
            wait = c["array"] - CM.kernel_cost(k, free, prm)["compute"] if k.kind in ("gemm", "bmm") else 0.0
            for name, cyc in (("array", c["array"] - wait), ("weight_wait", wait), ("vector", c["vector"]),
                              ("dram", c["exposed"]), ("fixed", c["lat"])):
                out[name] += reps * cyc / (hw.freq_ghz * 1e6)
    return out


def chosen():
    """(model key, point, system, Hardware) of the cheapest one-NPU designs."""
    names = {m["name"]: k for k, m in RT.MODELS.items()}
    with (OUT / "designs.csv").open() as f:
        for r in csv.DictReader(f):
            if r["precisions"] != "int8 allowed" or r["design"] != "one NPU, k = 1" or r["feasible"] != "True":
                continue
            n, prec, mb, bw, pol = re.match(r"(\d+)x\d+ (\w+) (\d+) MB ([\d.]+) GB/s (\w+)", r["s2_engine"]).groups()
            n = int(n)
            for system in ("S2", "S1"):
                f = float(r[f"{system.lower()}_clock_ghz"])
                yield names[r["model"]], r["point"], system, CM.Hardware(n, int(mb) * 1024 * 1024 // n, float(bw), f,
                                                                          ELEM[prec], policy=pol)


def main():
    prm = CM.load_params()
    rows = []

    def add(key, setting, system, hw):
        t = split(key, system, hw, prm)
        tot = sum(t.values())
        rows.append({"model": RT.MODELS[key]["name"], "setting": setting, "system": system,
                     "npu": f"{hw.lanes}x{hw.lanes} {hw.spad_per_lane * hw.lanes >> 20} MB {hw.bw_gbs:g} GB/s "
                            f"{hw.freq_ghz:g} GHz", "precision": {4: "fp32", 2: "bf16", 1: "int8"}[hw.elem_bytes],
                     "tiling": hw.policy, "ms": round(tot, 1),
                     **{f"{n}_pct": round(100 * v / tot, 1) for n, v in t.items()}})

    for key in RT.MODELS:
        for system in ("S2", "S1"):
            add(key, "part-1 edge NPU, fp32, PyTorchSim tiling", system, CM.Hardware(64, 64 << 10, 51.2, 1.0, 4))
            add(key, "part-1 edge NPU, int8, min-traffic tiling", system,
                CM.Hardware(64, 64 << 10, 51.2, 1.0, 1, policy="min_traffic"))
    for key, point, system, hw in chosen():
        add(key, f"cheapest one NPU ({point})", system, hw)
    with (OUT / "bounds.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'model':17s} {'sys':3s} {'setting':42s} {'ms':>7s}  array  wait vector  DRAM fixed")
    for r in rows:
        print(f"{r['model']:17s} {r['system']:3s} {r['setting'][:42]:42s} {r['ms']:7.1f} "
              + " ".join(f"{r[n + '_pct']:5.0f}" for n in ("array", "weight_wait", "vector", "dram", "fixed")))


if __name__ == "__main__":
    main()
