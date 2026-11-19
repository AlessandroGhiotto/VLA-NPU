#!/usr/bin/env python3
"""Analytical cost model vs PyTorchSim (results/p2_alignment/{stage,chunk}_validation.csv).

Left: time of each stage instance, model vs simulation, on the calibration configs (hollow) and the validation
configs (filled). Right: action-chunk time per configuration.

  python3 src/p2_alignment/plots/plot_cost_model.py  -> figures/plots/p2/cost_model_validation.{pdf,png}
"""
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p1_profiling" / "plots"))
import style as S  # noqa: E402

S.OUT = S.REPO / "figures" / "plots" / "p2"
LABEL = {**S.CONFIG_LABEL, "sweep_bw_64x64_ch1": "64×64, 12.8 GB/s", "sweep_bw_64x64_ch16": "64×64, 205 GB/s",
         "edge_64x64_lpddr5": "64×64, 51 GB/s", "edge_32x32_lpddr5": "32×32, 2 MB, 51 GB/s"}


def main():
    rows = S.read("p2_alignment/stage_validation.csv")
    chunk = S.read("p2_alignment/chunk_validation.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.75})

    tot = defaultdict(lambda: [0, 0, ""])
    for r in rows:
        t = tot[(r["config"], r["stage"])]
        t[0] += int(r["cycles_model"])
        t[1] += int(r["cycles_sim"])
        t[2] = r["role"]
    for (cfg, st), (m, s, role) in tot.items():
        c = S.STAGE_COLOR[st]
        a.scatter(s / 1e6, m / 1e6, s=26, color=c if role == "validation" else "white", edgecolors=c, linewidths=1.2,
                  zorder=3)
    lo, hi = 0.3, 400
    a.plot([lo, hi], [lo, hi], color=S.INK2, lw=0.8)
    for f in (0.8, 1.25):
        a.plot([lo, hi], [lo * f, hi * f], color=S.MUTED, lw=0.6, ls="--")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(lo, hi)
    a.set_ylim(lo, hi)
    a.set_xlabel("PyTorchSim (M cycles)")
    a.set_ylabel("cost model (M cycles)")
    a.set_title("One stage instance (dashed: ±20–25%)", loc="left")
    handles = [plt.Line2D([], [], marker="o", ls="", color=S.STAGE_COLOR[s], label=s) for s in S.STAGES]
    handles += [plt.Line2D([], [], marker="o", ls="", color=S.MUTED, label="validation"),
                plt.Line2D([], [], marker="o", ls="", color=S.MUTED, mfc="white", label="calibration")]
    a.legend(handles=handles, loc="upper left", fontsize=7)

    h = 0.38
    for i, r in enumerate(chunk):
        for k, (col, name, color) in enumerate([("chunk_ms_sim", "PyTorchSim", "#b9b8b3"),
                                                ("chunk_ms_model", "cost model", "#2a78d6")]):
            v = float(r[col])
            b.barh(i + (k - 0.5) * h, v, height=h, color=color, edgecolor="white", label=name if i == 0 else None)
            if k:
                err = v / float(r["chunk_ms_sim"]) - 1
                b.text(v, i + (k - 0.5) * h, f" {err:+.0%}", va="center", fontsize=7, color=S.INK2)
    b.set_yticks(range(len(chunk)), [LABEL.get(r["config"], r["config"]) + ("  (cal.)" if r["role"] == "calibration"
                                     else "") for r in chunk])
    b.invert_yaxis()
    b.set_xlim(0, 3500)
    b.set_xlabel("action-chunk time (ms)")
    b.grid(axis="y", visible=False)
    b.legend(loc="lower right", fontsize=7)
    b.set_title("Whole action chunk", loc="left")
    S.save(fig, "cost_model_validation")


if __name__ == "__main__":
    main()
