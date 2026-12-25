#!/usr/bin/env python3
"""Cost model against every PyTorchSim run, with the parameters the DSE uses (fitted on two SmolVLA runs)
(results/p2_alignment/validate_all{,_chunks}.csv, written by src/p2_alignment/validate_all.py).

One panel, one column per simulated hardware configuration, y = cost model time / PyTorchSim time.
SmolVLA: one square per configuration, the whole action chunk (hollow: the two runs the parameters were fitted on).
GR00T, π0.7, RoboDual and TIC-VLA: one dot per layer run (the layers of these models were never used in the fit; hollow: fp16).
Last three columns: the chosen int8 designs run in fp32 (same elements per cycle and per scratchpad), never fitted.

  python3 src/p2_alignment/plots/plot_crossval.py  -> figures/plots/p2/cost_model_crossval.{pdf,png}
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p1_profiling" / "plots"))
import style as S  # noqa: E402

S.OUT = S.REPO / "figures" / "plots" / "p2"
VARIANT = "6 params"
FIT = {"edge_64x64_lpddr5", "sweep_bw_64x64_ch16"}          # the two calibration runs (SmolVLA)
COLS = {  # config -> x label (array, scratchpad, GB/s, tiling)
    "edge_32x32_lpddr5": "32×32\n2 MB\n51", "sweep_sa_32x32_spad4m": "32×32\n4 MB\n51",
    "sweep_bw_64x64_ch1": "64×64\n4 MB\n12.8", "extmap_64x64_ch1": "64×64\n4 MB\n12.8\nmin-tr.",
    "sweep_bw_64x64_ch2": "64×64\n4 MB\n25.6", "edge_64x64_lpddr5": "64×64\n4 MB\n51",
    "extmap_64x64_ch4": "64×64\n4 MB\n51\nmin-tr.", "sweep_bw_64x64_ch8": "64×64\n4 MB\n102",
    "sweep_bw_64x64_ch16": "64×64\n4 MB\n205", "p2v_64x64_ch16_mt": "64×64\n4 MB\n205\nmin-tr.",
    "sweep_sa_128x128_spad4m": "128×128\n4 MB\n51", "p2v_128x128_ch16_s16m": "128×128\n16 MB\n205",
    "p2v_128x128_ch16_s16m_mt": "128×128\n16 MB\n205\nmin-tr.", "p2v_256x256_ch16": "256×256\n8 MB\n205",
    "p2d_smolvla": "design\nSmolVLA", "p2d_groot": "design\nGR00T", "p2d_pi07": "design\nπ0.7"}
COLOR = {"SmolVLA": "#eb6834", "GR00T": "#1baf7a", "π0.7": "#2a78d6", "RoboDual": "#8a63c4", "TIC-VLA": "#eda100"}


def main():
    chunks = [r for r in S.read("p2_alignment/validate_all_chunks.csv") if r["variant"] == VARIANT]
    pts = [r for r in S.read("p2_alignment/validate_all.csv") if r["variant"] == VARIANT and r["source"] == "spot"
           and (r["experiment"] == "current" and not r["config"].startswith("p2d_")
                or r["experiment"] == "design check, current fit")]
    cols = list(COLS)
    fig, ax = plt.subplots(figsize=(12, 4.6))

    for r in chunks:
        if r["experiment"] == "current" or r["experiment"] == "design check, current fit":
            x, y = cols.index(r["config"]) - 0.3, float(r["ratio"])
            if r["config"].startswith("p2d_"):
                ax.scatter(x + 0.3, y, marker="*", s=110, color=COLOR["SmolVLA"], zorder=4)
            else:
                fit = r["config"] in FIT
                ax.scatter(x, y, marker="s", s=34, color="white" if fit else COLOR["SmolVLA"],
                           edgecolors=COLOR["SmolVLA"], linewidths=1.3, zorder=4)

    layers = sorted({r["point"].replace("_fp16", "") for r in pts})
    for r in pts:
        cfg = "p2d_groot" if r["config"].startswith("p2d_groot") else r["config"]
        off = (layers.index(r["point"].replace("_fp16", "")) / (len(layers) - 1)) * 0.5 - 0.15
        x, y, c = cols.index(cfg) + (0 if cfg.startswith("p2d_") else off), float(r["ratio"]), COLOR[r["model"]]
        if r["fitted"] == "False":                       # simulator artifact, excluded from every fit
            ax.scatter(x, y, marker="x", color=S.INK2, s=30, zorder=3)
        elif cfg.startswith("p2d_"):
            ax.scatter(x + (off - 0.1) * 0.6, y, marker="*", s=90, color=c, zorder=3)
        else:
            ax.scatter(x, y, s=20, color=c if r["dtype"] == "fp32" else "white", edgecolors=c, linewidths=1.1,
                       zorder=3)

    ax.axhspan(0.9, 1.1, color="#e9e8e4", zorder=0)
    ax.axhline(1.0, color=S.INK2, lw=0.8, zorder=1)
    for v in (0.8, 1.2):
        ax.axhline(v, color=S.MUTED, lw=0.6, ls="--", zorder=1)
    ax.axvline(len(cols) - 3.5, color=S.MUTED, lw=0.8, zorder=1)
    ax.set_xticks(range(len(cols)), [COLS[c] for c in cols], fontsize=7)
    ax.set_xlim(-0.7, len(cols) - 0.4)
    ax.text(1.0, -0.02, "GB/s", transform=ax.transAxes, fontsize=7, color=S.INK2, ha="left", va="top")
    ax.set_ylim(0.6, 1.5)
    ax.set_ylabel("cost model time / PyTorchSim time")
    ax.text(len(cols) - 3.4, 1.47, "chosen int8 designs,\nrun in fp32", fontsize=7, color=S.INK2, va="top")
    ax.text(-0.6, 1.47, "below 1: the cost model is too fast;  band: ±10%;  dashed: ±20%", fontsize=7,
            color=S.INK2, va="top")
    ax.grid(axis="x", visible=False)
    H = plt.Line2D
    handles = [H([], [], marker="s", ls="", color=COLOR["SmolVLA"], label="SmolVLA, whole action chunk"),
               H([], [], marker="s", ls="", color=COLOR["SmolVLA"], mfc="white", label="SmolVLA run used in the fit"),
               H([], [], marker="o", ls="", color=COLOR["GR00T"], label="GR00T, one layer"),
               H([], [], marker="o", ls="", color=COLOR["π0.7"], label="π0.7, one layer"),
               H([], [], marker="o", ls="", color=COLOR["RoboDual"], label="RoboDual, one layer"),
               H([], [], marker="o", ls="", color=COLOR["TIC-VLA"], label="TIC-VLA, one layer"),
               H([], [], marker="o", ls="", color=S.MUTED, mfc="white", label="fp16 layer"),
               H([], [], marker="*", ls="", color=S.MUTED, ms=10, label="chosen design"),
               H([], [], marker="x", ls="", color=S.INK2, label="simulator artifact (not fitted)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=7, ncol=4, frameon=False)
    S.save(fig, "cost_model_crossval")


if __name__ == "__main__":
    main()
