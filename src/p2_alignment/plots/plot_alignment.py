#!/usr/bin/env python3
"""SCALE-Sim vs PyTorchSim on the cross-check GEMMs, step by step towards one model (results/p2_alignment).

Cycles are normalised to PyTorchSim's array-busy time (instruction replay), so 1 = same array model. Bars: SCALE-Sim
as in part 1 (whole GEMM, serialised folds), with PyTorchSim's tiling (same mapping), and with the tiling plus
double-buffered weights (patches/scalesim_dbws.patch).

  python3 src/p2_alignment/plots/plot_alignment.py  -> figures/plots/p2/gemm_alignment.{pdf,png}
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p1_profiling" / "plots"))
import style as S  # noqa: E402

S.OUT = S.REPO / "figures" / "plots" / "p2"
STEPS = [("scalesim_untiled", "SCALE-Sim (part 1: no tiling, serialised folds)", "#b9b8b3"),
         ("scalesim_tiled", "+ PyTorchSim's tiling (same mapping)", "#eb6834"),
         ("scalesim_tiled_dbws", "+ double-buffered weights", "#2a78d6")]


def main():
    rows = S.read("p2_alignment/gemm_alignment.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    h = 0.27
    for k, (col, name, color) in enumerate(STEPS):
        for i, r in enumerate(rows):
            v = float(r[col]) / float(r["pytorchsim_array_busy"])
            y = i + (k - 1) * h
            ax.barh(y, v, height=h, color=color, edgecolor="white", linewidth=1, label=name if i == 0 else None)
            ax.text(v, y, f" {v:.2f}", va="center", fontsize=7, color=S.INK2)
    ax.axvline(1, color=S.INK, lw=0.8, ls="--")
    ax.set_yticks(range(len(rows)), [f"{r['gemm']}\n{r['M']}×{r['N']}×{r['K']}" for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 5.2)
    ax.set_xlabel("SCALE-Sim cycles / PyTorchSim array-busy cycles")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=7)
    ax.set_title("Same 64×64 WS array, same mapping: SCALE-Sim vs PyTorchSim", loc="left")
    S.save(fig, "gemm_alignment")


if __name__ == "__main__":
    main()
