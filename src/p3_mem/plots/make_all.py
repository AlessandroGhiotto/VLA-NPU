#!/usr/bin/env python3
"""Part 3b figures from the committed CSVs in results/p3_mem/ (host matplotlib) -> figures/plots/p3b/:
  mem_ablation    least area at hierarchy level off / checked / all, per model (main operating points)
  mem_l2          chip area against the L2 size at the System-1 time of the chosen design (l2_curve.csv)
  mem_contention  slowdown of the two engines on one chip (model) and the two-core PyTorchSim check
  mem_checks      PyTorchSim checks: per-tile error of the old and the new model; L2 block cycles
l2_curve.csv is written by src/p3_mem/l2_curve.py (needs the gitignored space.csv of dse_mem.py).
"""
import csv
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p1_profiling" / "plots"))
import style as S  # noqa: E402

S.OUT = S.REPO / "figures" / "plots" / "p3b"
D = S.RESULTS / "p3_mem"
BLUE, ORANGE, GREEN, YELLOW, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8984"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11})

MAIN = [("SmolVLA", "s = 15", "SmolVLA"), ("GR00T N1.7", "s = 8", "GR00T"), ("π0.5", "s = 25", "π0.5"),
        ("RoboDual", "P1 = 50 ms", "RoboDual"), ("TIC-VLA", "P1 = 100 ms", "TIC-VLA"),
        ("TIC-VLA (130 CoT tokens, no K/V pass)", "P1 = 100 ms", "TIC-VLA lean")]


def rd(name):
    with (D / name).open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    S.OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(S.OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def num(x):
    return float(x) if x not in ("", None) else None


def fig_ablation():
    rows = rd("ablation.csv")
    panels = [("one NPU, k = 1", "1", "one NPU, k = 1"), ("one NPU, S2 every k", "8", "one NPU, k = 8"),
              ("two engines, one chip, S2 every k", "8", "two engines on one chip, k = 8\n(off: two NPUs)")]
    levels = [("area_off", "off (part 3a)", GREY), ("area_checked", "checked", BLUE),
              ("area_all", "all (analytical)", ORANGE)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (dsn, k, title) in zip(axes, panels):
        cols = []
        for m, p, short in MAIN:
            r = [x for x in rows if x["model"] == m and x["point"] == p and x["k"] == k and x["design"] == dsn]
            cols.append((short, r[0] if r else None))
        w = 0.27
        for j, (key, lab, col) in enumerate(levels):
            for i, (short, r) in enumerate(cols):
                v = num(r[key]) if r else None
                x = i + (j - 1) * w
                if v is None:
                    ax.text(x, 1.15, "x", ha="center", va="center", color=col, fontsize=11)
                else:
                    ax.bar(x, v, w * 0.92, color=col, label=lab if i == 0 else None)
        ax.set_yscale("log")
        ax.set_xticks(range(len(cols)), [c[0] for c in cols], rotation=30, ha="right")
        ax.set_title(title, loc="left")
        ax.set_ylim(1, 300)
    axes[0].set_ylabel("least chip area (mm$^2$, log)")
    axes[0].legend(fontsize=10, loc="upper left")
    fig.text(0.995, 0.01, "x: no feasible design", ha="right", fontsize=9, color=S.INK2)
    fig.tight_layout()
    save(fig, "mem_ablation")


def fig_l2():
    rows = rd("l2_curve.csv")
    models = list(dict.fromkeys(r["model"] for r in rows))
    cols = [BLUE, ORANGE, GREEN, YELLOW]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for m, col in zip(models, cols):
        r = [x for x in rows if x["model"] == m]
        l2 = [float(x["l2_mb"]) for x in r]
        a = np.array([float(x["area_mm2"]) for x in r])
        axes[0].plot(l2, a / a[0], marker="o", ms=5, color=col, label=m)
        axes[1].plot(l2, [float(x["bw_gbs"]) for x in r], marker="o", ms=5, color=col, label=m, alpha=0.9)
        ch = float(r[0]["chosen_l2_mb"])
        if ch:
            axes[0].plot([ch], [a[l2.index(ch)] / a[0]], marker="*", ms=16, color=col, mec=S.INK)
    axes[0].axhline(1, color=S.INK2, lw=0.8, ls="--")
    axes[0].set_xscale("symlog", linthresh=1, base=2)
    axes[0].set_xticks([0, 1, 2, 4, 8, 16, 32], ["0", "1", "2", "4", "8", "16", "32"])
    axes[0].set_xlabel("L2 size (MB)")
    axes[0].set_ylabel("least chip area, relative to no L2")
    axes[0].set_title("Chip area at the System-1 time of the chosen design", loc="left")
    axes[0].legend(fontsize=10)
    axes[0].annotate("star: L2 of the chosen design", (0.03, 0.55), xycoords="axes fraction", fontsize=9)
    axes[1].set_xscale("symlog", linthresh=1, base=2)
    axes[1].set_xticks([0, 1, 2, 4, 8, 16, 32], ["0", "1", "2", "4", "8", "16", "32"])
    axes[1].set_yscale("log", base=2)
    axes[1].set_yticks([25.6, 51.2, 102.4, 204.8, 409.6], ["25.6", "51.2", "102", "205", "410"])
    axes[1].minorticks_off()
    axes[1].set_xlabel("L2 size (MB)")
    axes[1].set_ylabel("DRAM bandwidth of that design (GB/s)")
    axes[1].set_title("Bandwidth the least-area design needs", loc="left")
    fig.tight_layout()
    save(fig, "mem_l2")


def fig_contention():
    d = [r for r in rd("designs.csv") if r["level"] == "checked" and r["options"] == "" and r["feasible"] == "True"
         and r["design"] == "two engines, one chip, S2 every k" and r["k"] == "8"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    cols = []
    for m, p, short in MAIN:
        r = [x for x in d if x["model"] == m and x["point"] == p]
        if r:
            cols.append((short, r[0]))
    w = 0.38
    for j, (key, alone, lab, col) in enumerate([("s1_ms", "s1_ms_alone", "System 1", BLUE),
                                                ("s2_ms", "s2_ms_alone", "System 2", ORANGE)]):
        v = [float(r[key]) / float(r[alone]) for _, r in cols]
        ax.bar(np.arange(len(cols)) + (j - 0.5) * w, v, w * 0.92, color=col, label=lab)
    ax.axhline(1, color=S.INK2, lw=0.8, ls="--")
    ax.set_xticks(range(len(cols)), [c[0] for c in cols], rotation=30, ha="right")
    ax.set_ylabel("time with contention / time alone")
    ax.set_title("Two engines on one chip, k = 8 (model)", loc="left")
    ax.set_ylim(0.9, 1.4)
    ax.legend(fontsize=10)
    ax = axes[1]
    c = [r for r in rd("check_two_core.csv") if r["variant"] == "full" and r["params"] == "fill"
         and r["case"].endswith("throughout")]
    labs = ["S1 (expert)\nwith S2 running", "S2 (Gemma)\nwith S1 running"]
    ser = [("slowdown_measured", "PyTorchSim", S.INK), ("slowdown_fair_ualone", "fair share", BLUE),
           ("slowdown_split_ualone", "split by demand", GREEN)]
    for j, (key, lab, col) in enumerate(ser):
        ax.bar(np.arange(len(c)) + (j - 1) * 0.26, [float(r[key]) for r in c], 0.24, color=col, label=lab)
    ax.set_xticks(range(len(c)), [labs[0] if r["system"] == "S1" else labs[1] for r in c])
    ax.set_ylabel("slowdown from running together")
    ax.set_title("Two cores in PyTorchSim, one DRAM", loc="left")
    ax.legend(fontsize=10, loc="upper left")
    ax.set_ylim(0, 2.8)
    fig.tight_layout()
    save(fig, "mem_contention")


def fig_checks():
    t = rd("check_tiles.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    names = list(dict.fromkeys(r["name"] for r in t))
    w = 0.38
    for j, (key, lab, col) in enumerate([("err_old", "part 3a model", GREY), ("err_new", "new model (fill, tile cost)", BLUE)]):
        ax.bar(np.arange(len(t)) + (j - 0.5) * w, [100 * float(r[key]) for r in t], w * 0.92, color=col, label=lab)
    for i, n in enumerate(names):
        ax.text(i * 4 + 1.5, 36, n, ha="center", fontsize=9)
        if i:
            ax.axvline(i * 4 - 0.5, color=S.GRID, lw=1)
    ax.axhline(0, color=S.INK2, lw=0.8)
    ax.set_xticks(range(len(t)), [r["tile"] for r in t], rotation=75, fontsize=7)
    ax.set_ylim(-30, 40)
    ax.set_ylabel("(model - PyTorchSim) / PyTorchSim (%)")
    ax.set_title("Forced tiles of four GEMMs", loc="left")
    ax.legend(fontsize=9, loc="lower right")
    ax = axes[1]
    l = [r for r in rd("check_l2.csv") if r["kernel"].startswith("block (launches")]
    x = np.arange(len(l))
    ax.bar(x - 0.27, [float(r["cycles_warm"]) / 1e3 for r in l], 0.25, color=S.INK, label="PyTorchSim")
    ax.bar(x, [float(r["model_l2"]) / 1e3 for r in l], 0.25, color=BLUE, label="model with L2")
    ax.bar(x + 0.27, [float(r["model_no_l2"]) / 1e3 for r in l], 0.25, color=GREY, label="model without L2")
    ax.set_xticks(x, [f"L2 {r['l2_mb']} MB" for r in l])
    ax.set_ylabel("cycles per block (thousands)")
    ax.set_title("Two weight GEMMs, warm launches", loc="left")
    ax.set_ylim(0, 215)
    ax.legend(fontsize=9, ncol=3, loc="upper center", columnspacing=0.8, handlelength=1)
    fig.tight_layout()
    save(fig, "mem_checks")


if __name__ == "__main__":
    for f in (fig_ablation, fig_l2, fig_contention, fig_checks):
        f()
