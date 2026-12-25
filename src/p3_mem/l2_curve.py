#!/usr/bin/env python3
"""Least feasible area against the L2 size, with the L2 size fixed (host) -> results/p3_mem/l2_curve.csv (any
format) and l2_curve_supported.csv (only formats.SUPPORTED).

Runs dse_mem's own selection (both systems, all period and deadline constraints, the kinds "one NPU, S2 every k"
and "two engines, one chip, S2 every k", areas from hw_cost / configs/p2/energy.json) once per L2 size of
dse_mem.L2_GRID with the L2 restricted to that size (dse_mem.best_designs(l2_only=...)), at the levels checked and
all, schemes MEM_SCHEMES, no workload options. Rows are kept for each model's main operating point at k = 8, and at
k = k_trained = 20 for TIC-VLA (one NPU is infeasible at k = 8). Runs the sweep itself (about 2 min); the plot reads
only the CSV.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dse_mem as M  # noqa: E402

POINTS = {"smolvla": ("SmolVLA", "s = 15"), "groot": ("GR00T N1.7", "s = 8"), "pi05": ("π0.5", "s = 25"),
          "robodual": ("RoboDual", "P1 = 66.7 ms"), "ticvla": ("TIC-VLA", "P1 = 100 ms"),
          "ticvla_lean": ("TIC-VLA (130 CoT tokens, no K/V pass)", "P1 = 100 ms")}
K = {"ticvla": 20, "ticvla_lean": 20}
KINDS = (M.ONE_K, M.CHIP)
COLS = ["model", "point", "k", "design", "level", "l2_mb", "feasible", "area_mm2", "l2_mb_used", "bw_gbs",
        "s2_engine", "s1_engine"]


def main():
    space = M.sweep(models=list(POINTS), levels=("checked", "all"))
    variants = [(name, l2, {"l2_only": l2, "supported": sup}) for name, sup in
                (("l2_curve.csv", False), ("l2_curve_supported.csv", True)) for l2 in M.L2_GRID]
    out = {}
    for (name, l2, _), designs in zip(variants, M.select(space, [kw for _, _, kw in variants])):
        for d in designs:
            if d["options"] or d["design"] not in KINDS:
                continue
            key = next((k for k, (m, p) in POINTS.items() if (m, p) == (d["model"], d["point"])), None)
            if key is None or d["k"] != K.get(key, 8):
                continue
            row = {c: d.get(c, "") for c in COLS}
            row["l2_mb"] = l2
            out.setdefault(name, []).append(row)
    for name, rows in out.items():
        with (M.OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows)
        print(name, len(rows), "rows")


if __name__ == "__main__":
    main()
