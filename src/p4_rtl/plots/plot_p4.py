#!/usr/bin/env python3
"""Part 4a figures from the committed CSVs in results/p4_rtl/ (host matplotlib) -> figures/plots/p4/:
  p4_area_per_pe     area and energy per MAC of our tile (ASAP7) against the literature constants and published
                     designs (baseline.csv, synth.csv; different nodes, labelled)
  p4_dse_change      designs changed by the synthesized energy file (ref -> main) and by the 0.8 GHz clock cap
                     (main -> capped), per part, and the area of each design before and after (dse_change.csv,
                     dse_capped.csv)
  p4_fpga_resources  LUTs, flip-flops and DSPs of ws_core and ws_tile against N on ECP5-85 and Kria K26, with the
                     devices' DSP counts (fpga.csv)
Run src/p4_rtl/compare.py first.
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p1_profiling" / "plots"))
import style as S  # noqa: E402

S.OUT = S.REPO / "figures" / "plots" / "p4"
D = S.RESULTS / "p4_rtl"
BLUE, ORANGE, GREEN, YELLOW, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8984"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11})
PARTS = [("p2_dse", "part 2"), ("p3_quant", "part 3a"), ("p3_mem_bw100_l2_8", "part 3b")]
DSP_CAP = {"ecp5": (156, "ECP5-85: 156 multipliers"), "xilinx": (1248, "Kria K26: 1248 DSPs")}


def rd(name):
    with (D / name).open() as f:
        return list(csv.DictReader(f))


def num(x):
    return float(x) if x not in ("", None, "None") else None


def save(fig, name):
    S.OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(S.OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def fig_area_per_pe():
    base = rd("baseline.csv")
    short = {"this work, ws_core N = 8, PE only": "this work, PE\n(7 nm pred.)",
             "this work, ws_core N = 8, whole core": "this work, core\n(7 nm pred.)",
             "literature constants (configs/p2/energy.json)": "old constants\n(7 nm class)",
             "Horowitz, int8 multiply + 8-bit add": "Horowitz\n(45 nm)",
             "Google TPUv1, matrix unit (256 x 256 int8)": "TPUv1 matrix\nunit (28 nm)",
             "Gemmini, 16 x 16 spatial array": "Gemmini array\n(22 nm)"}
    color = [BLUE, BLUE, GREY, YELLOW, ORANGE, GREEN]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, col, title, unit in ((axes[0], "area_um2_per_mac", "area per MAC", "µm²"),
                                 (axes[1], "pj_per_mac", "energy per MAC (at each design's own voltage)", "pJ")):
        lab, val, cl = [], [], []
        for r, c in zip(base, color):
            v = num(r[col])
            if v is None:
                continue
            lab.append(short[r["design"]])
            val.append(v)
            cl.append(c)
        x = np.arange(len(val))
        ax.bar(x, val, color=cl)
        for xi, v in zip(x, val):
            ax.text(xi, v * 1.08, f"{v:g}", ha="center", va="bottom", fontsize=9)
        ax.set_yscale("log")
        ax.set_ylim(min(val) / 2, max(val) * 4)
        ax.set_xticks(x, lab, fontsize=8.5)
        ax.set_ylabel(unit)
        ax.set_title(title)
    axes[1].text(0.02, 0.97, "TPUv1: whole-die power per MAC\nGemmini: no power published", transform=axes[1].transAxes,
                 va="top", fontsize=8.5, color=GREY)
    fig.tight_layout()
    save(fig, "p4_area_per_pe")


def fig_dse_change():
    ch, cp = rd("dse_change.csv"), rd("dse_capped.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    w = 0.38
    for i, (rows, name, c) in enumerate(((ch, "energy file (ref -> main)", BLUE), (cp, "clock cap 0.8 GHz", ORANGE))):
        share = []
        for part, _ in PARTS:
            rs = [r for r in rows if r["part"] == part]
            share.append(100 * sum(r["changed"] == "True" for r in rs) / max(len(rs), 1))
        x = np.arange(len(PARTS)) + (i - 0.5) * w
        ax.bar(x, share, w, color=c, label=name)
        for xi, v in zip(x, share):
            ax.text(xi, v + 1, f"{v:.0f}%", ha="center", fontsize=9)
    ax.set_xticks(np.arange(len(PARTS)), [p[1] for p in PARTS])
    ax.set_ylabel("designs that change (%)")
    ax.set_ylim(0, 110)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("share of chosen designs that change")
    ax = axes[1]
    for rows, name, c, mk in ((ch, "energy file", BLUE, "o"), (cp, "clock cap", ORANGE, "^")):
        pts = [(num(r["old_area_mm2"]), num(r["new_area_mm2"])) for r in rows
               if num(r["old_area_mm2"]) and num(r["new_area_mm2"])]
        if pts:
            a, b = zip(*pts)
            ax.scatter(a, b, s=12, color=c, marker=mk, alpha=0.6, label=name)
    lim = [0.3, 200]
    ax.plot(lim, lim, color=GREY, lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("area before (mm²)")
    ax.set_ylabel("area after (mm²)")
    ax.legend(frameon=False)
    ax.set_title("chip area of each chosen design, before and after")
    fig.tight_layout()
    save(fig, "p4_dse_change")


def fig_fpga_resources():
    rows = [r for r in rd("fpga.csv") if num(r["luts"])]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    style = {("ecp5", "ws_core"): (BLUE, "o", "-"), ("ecp5", "ws_tile"): (BLUE, "s", "--"),
             ("xilinx", "ws_core"): (ORANGE, "o", "-"), ("xilinx", "ws_tile"): (ORANGE, "s", "--")}
    fam = {"ecp5": "ECP5-85", "xilinx": "Kria K26"}
    for ax, col, title in zip(axes, ("luts", "ffs", "dsps"), ("LUTs", "flip-flops", "DSP blocks")):
        for (f, d), (c, mk, ls) in style.items():
            rs = sorted((int(r["n"]), num(r[col]), r["fits"] == "True") for r in rows
                        if r["family"] == f and r["design"] == d)
            if not rs:
                continue
            n, v, fits = zip(*rs)
            ax.plot(n, v, color=c, ls=ls, lw=1.5, label=f"{d}, {fam[f]}")
            ax.scatter([a for a, ok in zip(n, fits) if ok], [b for b, ok in zip(v, fits) if ok], color=c, marker=mk)
            ax.scatter([a for a, ok in zip(n, fits) if not ok], [b for b, ok in zip(v, fits) if not ok],
                       facecolor="white", edgecolor=c, marker=mk, zorder=3)
        if col == "dsps":
            for f, (cap, txt) in DSP_CAP.items():
                ax.axhline(cap, color=BLUE if f == "ecp5" else ORANGE, lw=0.8, ls=":")
                ax.text(4.2, cap * 1.1, txt, fontsize=8.5, color=BLUE if f == "ecp5" else ORANGE)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([4, 8, 12, 16, 32], ["4", "8", "12", "16", "32"])
        ax.set_xlabel("array size N")
        ax.set_title(title)
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[2].text(0.98, 0.03, "open marker: does not fit\n(synthesis counts)", transform=axes[2].transAxes,
                 ha="right", fontsize=8.5, color=GREY)
    fig.tight_layout()
    save(fig, "p4_fpga_resources")


def main():
    fig_area_per_pe()
    fig_dse_change()
    fig_fpga_resources()
    print(f"wrote figures to {S.OUT}")


if __name__ == "__main__":
    main()
