#!/usr/bin/env python3
"""Blocking check of the one-NPU designs with System 2 every k (part 3a, host).

On one NPU, System 1 takes the NPU from System 2 at the next kernel boundary (realtime.one_npu_ok). The DSE does not
count the wait for the System-2 kernel that is running when System 1 is released. This script rebuilds each chosen
"one NPU, S2 every k" design of results/p3_quant/designs.csv, times every System-2 kernel on it (same arrays and
formula as dse_quant.system_time, at the System-2 clock) and checks the stricter deadline

    T_S1 + (longest System-2 kernel) <= D1.

The sum of the per-kernel times reproduces the design's s2_ms (checked). The utilization test is unchanged.

  python3 src/p3_quant/blocking.py
  -> results/p3_quant/blocking.csv   one row per scheme set x model x point x k (one NPU, k >= 2, feasible)
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dse_quant as DQ  # noqa: E402

RT, ST = DQ.RT, DQ.ST
OUT = DQ.OUT
SETS = ("supported schemes, mixing", "all schemes, mixing", "part 2 (no conversions)")
LABEL = re.compile(r"^(\d+)x\d+ .* vec x(\d+) ([\d.]+) MB ([\d.]+) GB/s (\S+)$")


def kernel_times(key, N, spad_kb, scheme, policy, bw, f, vm):
    """Seconds of each System-2 kernel instance, the repetitions of each, and the kernels themselves."""
    arrs = DQ.kernel_arrays(key, "S2", N, spad_kb, scheme, policy)
    comp = DQ._compute(arrs, vm)
    byts, eta, w, lat = arrs[5:9]
    c, m = comp / (f * 1e9), byts / (eta * bw * 1e9)
    t = np.maximum(c, m) + DQ.dse._serial() * np.minimum(c, m) + lat / (f * 1e9)
    kernels = [(st, k) for st, (ks, _) in ST.stage_kernels_q(key, scheme).items()
               if RT.stage_systems(key)[st] == "S2" for k in ks]
    return t, w, kernels


def main():
    keys = {m["name"]: key for key, m in RT.MODELS.items()}
    rows = [r for r in csv.DictReader((OUT / "designs.csv").open())
            if r["scheme_set"] in SETS and r["design"] == "one NPU, S2 every k" and r["feasible"] == "True"]
    out = []
    for r in rows:
        key = keys[r["model"]]
        N, vm, mb, bw, pol = LABEL.match(r["s2_engine"]).groups()
        N, vm, bw = int(N), int(vm), float(bw)
        spad_kb = round(float(mb) * 1024 / N)
        f = float(r["s2_clock_ghz"])
        t, w, kernels = kernel_times(key, N, spad_kb, r["s2_scheme"], pol, bw, f, vm)
        s2 = 1e3 * float((w * t).sum())
        assert abs(s2 - float(r["s2_ms"])) <= 1e-3 * max(1.0, s2), (r["model"], s2, r["s2_ms"])
        i = int(np.argmax(t))
        st, k = kernels[i]
        block = 1e3 * float(t[i])
        s1, d1 = float(r["s1_ms"]), float(r["budget_ms"])
        out.append({"scheme_set": r["scheme_set"], "model": r["model"], "point": r["point"], "k": r["k"],
                    "area_mm2": r["area_mm2"], "s1_ms": s1, "budget_ms": d1,
                    "slack_ms": round(d1 - s1, 3), "longest_s2_kernel_ms": round(block, 3),
                    "longest_s2_kernel": f"{st}: {k.kind}", "s2_clock_ghz": f,
                    "ok_with_blocking": s1 + block <= d1})
    with (OUT / "blocking.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    for s in SETS:
        sub = [o for o in out if o["scheme_set"] == s]
        bad = [o for o in sub if not o["ok_with_blocking"]]
        print(f"{s}: {len(sub)} one-NPU designs, {len(bad)} miss D1 with blocking")
        for o in bad:
            print(f"   {o['model']:40s} {o['point']:14s} k={o['k']:>2s}  slack {o['slack_ms']:8.2f} ms  "
                  f"longest S2 kernel {o['longest_s2_kernel_ms']:8.2f} ms ({o['longest_s2_kernel']})")
    m = max(out, key=lambda o: o["longest_s2_kernel_ms"] / max(o["slack_ms"], 1e-9))
    print("tightest:", m)


if __name__ == "__main__":
    main()
