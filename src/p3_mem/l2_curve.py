#!/usr/bin/env python3
"""Least S1 area against the L2 size at a fixed S1 time (host) -> results/p3_mem/l2_curve.csv, read by the plots.

For each model, the S1 time is the one of the chosen `checked` design "one NPU, S2 every k" at the model's main
point and k (the k with the most L2 used, else the first k with a feasible design). For each L2 size (MB) the row is
the least chip area (S1 engine + LPDDR PHY + L2) among the swept engines (results/p3_mem/space.csv, level checked, system S1, no
workload options) whose S1 time is at most that time; also its bandwidth, and the L2 MB used by the pinned tensors. space.csv is
written by dse_mem.py (gitignored, 44 MB class).
"""
import csv
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "results" / "p3_mem"
KEYS = {"SmolVLA": ("smolvla", "s = 15"), "π0.5": ("pi05", "s = 25"), "RoboDual": ("robodual", "P1 = 50 ms"),
        "TIC-VLA": ("ticvla", "P1 = 100 ms")}
SRAM = 0.45
PHY_PER_12_8GBS = 0.6      # mm2 of LPDDR PHY per 12.8 GB/s, counted once on the chip (configs/p2/energy.json)


def chip(r, l2):
    return float(r["engine_area_mm2"]) + PHY_PER_12_8GBS * float(r["bw_gbs"]) / 12.8 + SRAM * l2


def main():
    des = [r for r in csv.DictReader((R / "designs.csv").open()) if r["level"] == "checked" and r["options"] == ""
           and r["design"] == "one NPU, S2 every k" and r["feasible"] == "True"]
    space = [r for r in csv.DictReader((R / "space.csv").open()) if r["level"] == "checked" and r["system"] == "S1"
             and r["options"] == ""]
    out = []
    for model, (key, point) in KEYS.items():
        cand = [r for r in des if r["model"] == model and r["point"] == point]
        if not cand:
            continue
        ref = max(cand, key=lambda r: (float(r["l2_mb_used"] or 0), -int(r["k"])))
        t = float(ref["s1_ms"])
        rows = [r for r in space if r["model"] == key and float(r["time_ms"]) <= t * 1.0000001]
        for l2 in sorted({float(r["l2_mb"]) for r in rows}):
            c = [r for r in rows if float(r["l2_mb"]) == l2]
            b = min(c, key=lambda r: chip(r, l2))
            out.append({"model": model, "point": point, "k": ref["k"], "s1_ms": t, "l2_mb": l2,
                        "area_mm2": round(chip(b, l2), 3), "bw_gbs": b["bw_gbs"], "engine_mm2": b["engine_area_mm2"],
                        "l2_mb_used": b["l2_mb_used"], "chosen_l2_mb": ref["l2_mb"]})
    with (R / "l2_curve.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(len(out), "rows")


if __name__ == "__main__":
    main()
