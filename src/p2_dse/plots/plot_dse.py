#!/usr/bin/env python3
"""Phase D figures from results/p2_dse/*.csv (src/p2_dse/dse.py), host matplotlib -> figures/plots/p2/:
  dse_pareto   one NPU: least area against the latency budget (S2 + S1), per model and precision, with the budgets
  dse_designs  least-area design per model, operating point and design (one NPU at k = 1, one and two NPUs at k = 8), with power
  dse_k        least area against k (S2 runs once every k S1 runs), one NPU and two NPUs, per model
  dse_knobs    speed-up of each single knob move per stage, from a 128x128 bf16 base point
Deck versions: dse_knobs_main (per system, median and range over the five models), dse_k_main (RoboDual and TIC-VLA only).
"""
import csv
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p1_profiling" / "plots"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import realtime as RT  # noqa: E402
import style as S  # noqa: E402

S.OUT = S.REPO / "figures" / "plots" / "p2"
PREC_COLOR = {"fp32": "#eb6834", "bf16": "#1baf7a", "int8": "#2a78d6"}
NAME = {k: m["name"] for k, m in RT.MODELS.items()}


def read(name):
    return [{k: S._num(v) for k, v in r.items()} for r in S.read(f"p2_dse/{name}")]


def front(points):
    """Least area for every latency: lower-left front of (time, area)."""
    out, best = [], float("inf")
    for t, a in sorted(points):
        if a < best:
            out.append((t, a))
            best = a
    return out


def pareto():
    space = read("space.csv")
    fmax = max(r["clock_ghz"] for r in space)
    designs = [d for d in read("designs.csv") if d["precisions"] == "int8 allowed" and d["design"] == "one NPU, k = 1"
               and d["feasible"] in (True, "True")]
    fig, axes = plt.subplots(1, len(RT.MODELS), figsize=(19, 3.3), gridspec_kw={"wspace": 0.3})
    hw = ("N", "spad_kb", "precision", "tiling", "bw_gbs")
    for ax, (key, m) in zip(axes, RT.MODELS.items()):
        tot = {}
        for r in space:                                     # fastest point of each hardware: both systems at fmax
            if r["model"] == key and r["clock_ghz"] == fmax:
                k = tuple(r[c] for c in hw)
                t = tot.setdefault(k, [0.0, r["area_mm2"]])
                t[0] += r["time_ms"]
        fronts = []
        for prec, c in PREC_COLOR.items():
            f = front([tuple(v) for k, v in tot.items() if k[2] == prec])
            fronts.append(f)
            ax.plot(*zip(*(f + [(1e7, f[-1][1])])), color=c, lw=1.6, drawstyle="steps-post", label=prec)
        ax.axvline(1e3 * RT.budget(m), color=S.INK, lw=1, ls=(0, (3, 2)))
        if m.get("target"):
            ax.axvline(1e3 * m["target"], color=S.INK2, lw=1, ls=(0, (1, 2)))
        for d in designs:
            if d["model"] == m["name"]:
                ax.scatter(d["s2_ms"] + d["s1_ms"], d["area_mm2"], marker="*", s=110, color=S.INK, zorder=5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        xs = [x for f_ in fronts for x in (f_[0][0], f_[-1][0])] + [1e3 * RT.budget(m)]
        ys = [a for f_ in fronts for _, a in f_]
        ax.set_xlim(min(xs) / 1.5, max(max(xs) * 1.5, 1e3 * RT.budget(m) * 3))
        ax.set_ylim(min(ys) / 1.5, max(ys) * 1.5)
        ax.set_title(m["name"], loc="left")
        ax.set_xlabel("latency, S2 + S1 (ms)")
    axes[0].set_ylabel("least area of one NPU (mm²)")
    handles = [plt.Line2D([], [], color=c, lw=1.6) for c in PREC_COLOR.values()]
    handles += [plt.Line2D([], [], color=S.INK, lw=1, ls=(0, (3, 2))),
                plt.Line2D([], [], color=S.INK2, lw=1, ls=(0, (1, 2))),
                plt.Line2D([], [], marker="*", color=S.INK, ls="", ms=10)]
    fig.legend(handles, list(PREC_COLOR) + ["S1 deadline (RTC budget at the nominal s)", "GR00T: 10 Hz inference target",
                                            "design picked (int8)"],
               ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.13), fontsize=7.5)
    S.save(fig, "dse_pareto")


def designs():
    ds = read("designs.csv")
    scen = [("one NPU, k = 1", 1), ("one NPU, S2 every k", 8), ("two NPUs, S2 every k", 8)]
    labels = ["one NPU\nk = 1", "one NPU\nk = 8", "two NPUs\nk = 8"]
    panels = list(dict.fromkeys((d["model"], d["point"]) for d in ds))
    fig, axes = plt.subplots(1, len(panels), figsize=(20, 3.4), gridspec_kw={"wspace": 0.4}, sharey=True)
    for ax, (model, point) in zip(axes, panels):
        for k, (pset, color) in enumerate((("int8 allowed", "#2a78d6"), ("bf16 at least", "#1baf7a"))):
            for i, (design, kk) in enumerate(scen):
                d = next(d for d in ds if d["model"] == model and d["point"] == point and d["precisions"] == pset
                         and d["design"] == design and d["k"] == kk)
                x = i + (k - 0.5) * 0.38
                if d["feasible"] not in (True, "True"):
                    ax.text(x, 0.02, "✕", ha="center", va="bottom", color=color, fontsize=9,
                            transform=ax.get_xaxis_transform())
                    continue
                ax.bar(x, d["area_mm2"], width=0.36, color=color, edgecolor="white")
                ax.text(x, d["area_mm2"] * 1.06, f"{d['power_w']:.1f} W", ha="center", va="bottom", fontsize=6,
                        color=S.INK2, rotation=90)
        ax.axvline(0.5, color=S.GRID, lw=1)
        ax.set_xticks(range(len(scen)), labels, fontsize=6.5)
        ax.set_yscale("log")
        ax.grid(axis="x", visible=False)
        budget = next(d["budget_ms"] for d in ds if d["model"] == model and d["point"] == point)
        ax.set_title(f"{model}\n{point}, budget {budget:.0f} ms", loc="left", pad=6, fontsize=8.5)
    areas = [d["area_mm2"] for d in ds if d["feasible"] in (True, "True") and d["area_mm2"] not in ("", None)]
    if areas:                                               # limits from the data; room above for the power labels
        axes[0].set_ylim(min(areas) / 2, max(areas) * 4)
    axes[0].set_ylabel("least area meeting the deadlines (mm²)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#2a78d6", "#1baf7a")]
    fig.legend(handles, ["int8 allowed", "bf16 or wider"], ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.1),
               fontsize=7.5)
    S.save(fig, "dse_designs")


def plot_k(rows=None):
    """Least area against k. One panel per model (nominal operating point: the first point of each model in the
    file, GR00T s = 8), a line per design, the one NPU k = 1 area dashed (a note if it is infeasible), infeasible k omitted, a vertical marker
    at k_trained for models that were trained with S2 reuse."""
    ds = rows if rows is not None else read("designs.csv")
    ds = [d for d in ds if d["precisions"] == "int8 allowed"]
    n = len(RT.MODELS)
    fig, axes = plt.subplots(1, n, figsize=(max(3.2 * n, 6), 3.5), gridspec_kw={"wspace": 0.3}, sharey=True,
                             squeeze=False)
    axes = axes[0]
    colors = {"one NPU, S2 every k": "#2a78d6", "two NPUs, S2 every k": "#eb6834"}
    for ax, (key, m) in zip(axes, RT.MODELS.items()):
        mine = [d for d in ds if d["model"] == m["name"]]
        point = next((d["point"] for d in mine), None)
        mine = [d for d in mine if d["point"] == point]
        ok = lambda d: d["feasible"] in (True, "True") and d["area_mm2"] not in ("", None)
        base = [d for d in mine if d["design"] == "one NPU, k = 1" and ok(d)]
        if base:
            ax.axhline(base[0]["area_mm2"], color=S.INK, lw=1, ls=(0, (3, 2)))
        else:
            ax.text(0.5, 0.94, "k = 1 infeasible", transform=ax.transAxes, ha="center", va="top", fontsize=7,
                    color=S.INK)
        for design, c in colors.items():
            pts = sorted((d["k"], d["area_mm2"]) for d in mine if d["design"] == design and ok(d))
            if pts:
                ax.plot(*zip(*pts), color=c, lw=1.6, marker="o", ms=4)
        if m["reuse"] == "trained":
            ax.axvline(m["k_trained"], color=S.INK2, lw=1, ls=(0, (1, 2)))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ks = RT.k_values(m)
        crowded = {16, 24} if m["k_trained"] not in RT.K_SWEEP else set()   # neighbours of an extra tick
        ax.set_xticks(ks, [("" if k in crowded else str(k)) for k in ks], fontsize=6.5)
        ax.minorticks_off()
        ax.set_xlabel("k")
        ax.set_title(f"{m['name']}, {point}\n({m['reuse']})", loc="left", fontsize=8.5)
    axes[0].set_ylabel("least area (mm²)")
    areas = [d["area_mm2"] for d in ds if d["feasible"] in (True, "True") and d["area_mm2"] not in ("", None)]
    if areas:                                               # limits from the plotted data, padded
        axes[0].set_ylim(min(areas) / 1.3, max(areas) * 1.3)
    axes[0].yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    handles = [plt.Line2D([], [], color=c, lw=1.6, marker="o", ms=4) for c in colors.values()]
    handles.append(plt.Line2D([], [], color=S.INK, lw=1, ls=(0, (3, 2))))
    fig.legend(handles, list(colors) + ["one NPU, k = 1"], ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.1), fontsize=7.5)
    S.save(fig, "dse_k")


def knobs():
    rows = read("knobs.csv")
    moves = [c[:-len(" speedup")] for c in rows[0] if c.endswith(" speedup")]
    data = np.array([[r[f"{mv} speedup"] for mv in moves] for r in rows])
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    im = ax.imshow(data, cmap="Blues", vmin=0.9, vmax=2.7, aspect="auto")
    for i, r in enumerate(rows):
        for j, mv in enumerate(moves):
            v, e = r[f"{mv} speedup"], r[f"{mv} energy"]
            ax.text(j, i, f"{v:.2f}×\nE {e:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v > 1.9 else S.INK)
    ax.set_xticks(range(len(moves)), moves, fontsize=7.5)
    ax.set_yticks(range(len(rows)), [f"{r['model']} {r['stage']}" for r in rows], fontsize=7.5)
    ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_label("stage speed-up", fontsize=8)
    ax.set_title("One knob at a time from 128×128, bf16, 8 MB, 102.4 GB/s, 1 GHz, heuristic tiling "
                 "(E = energy ratio)", loc="left", fontsize=8.5, pad=28)
    S.save(fig, "dse_knobs")


def knobs_main():
    """Deck version of knobs: speed-up of a whole system, median over the five models (line: smallest to largest)."""
    per = {(r["model"], r["stage"]): (r["system"], float(r["per_chunk"])) for r in S.read("p2_workloads/workload_summary.csv")}
    rows = [r for r in read("knobs.csv") if "130 CoT" not in r["model"]]
    moves = [("array 2x", "array side ×2"), ("scratchpad 4x", "scratchpad ×4"), ("bandwidth 2x", "DRAM bandwidth ×2"),
             ("clock 1.5x", "clock ×1.5")]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for j, (sysname, lab, c) in enumerate((("S2", "System 2", "#2a78d6"), ("S1", "System 1", "#eda100"))):
        for i, (mv, _) in enumerate(moves):
            vals = []
            for model in dict.fromkeys(r["model"] for r in rows):
                rs = [r for r in rows if r["model"] == model and per[model, r["stage"]][0] == sysname]
                old = sum(r["base_ms"] * per[model, r["stage"]][1] for r in rs)
                new = sum(r["base_ms"] / r[f"{mv} speedup"] * per[model, r["stage"]][1] for r in rs)
                vals.append(old / new)
            med, x = float(np.median(vals)), i + (j - 0.5) * 0.36
            print(f"{sysname} {mv}: median {med:.2f}, {min(vals):.2f} to {max(vals):.2f}")
            ax.bar(x, med - 1, bottom=1, width=0.34, color=c, label=lab if i == 0 else None)
            ax.plot([x, x], [min(vals), max(vals)], color=S.INK, lw=1.2)
    ax.axhline(1, color=S.INK2, lw=1)
    ax.set_xticks(range(len(moves)), [m for _, m in moves], fontsize=10)
    ax.set_ylabel("speed-up", fontsize=10)
    ax.set_ylim(0.9, 2.05)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=10)
    S.save(fig, "dse_knobs_main")


def k_main():
    """Deck version of plot_k: the two models trained with S2 reuse, one NPU against two."""
    ds = [d for d in read("designs.csv") if d["precisions"] == "int8 allowed" and d["feasible"] in (True, "True")]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (name, kt) in zip(axes, (("RoboDual", 8), ("TIC-VLA", 20))):
        for design, lab, c in (("one NPU, S2 every k", "one NPU", "#2a78d6"), ("two NPUs, S2 every k", "two NPUs", "#eb6834")):
            pts = sorted((d["k"], d["area_mm2"]) for d in ds if d["model"] == name and d["design"] == design)
            ax.plot(*zip(*pts), color=c, lw=1.8, marker="o", ms=5, label=lab)
        ax.axvline(kt, color=S.INK2, lw=1, ls=(0, (3, 2)))
        ax.text(kt * (1.04 if kt == 8 else 0.97), 1, f"trained for k = {kt}", ha="left" if kt == 8 else "right", va="bottom", fontsize=9, color=S.INK2)
        ax.set_xscale("log", base=2)
        ks = [4, 8, 16, 24, 32]
        ax.set_xticks(ks, [str(k) for k in ks], fontsize=10)
        ax.minorticks_off()
        ax.set_xlim(3.5, 36)
        ax.set_ylim(0, 48)
        ax.set_title(name, loc="left", fontsize=11)
        ax.set_xlabel("k: runs of System 1 per run of System 2", fontsize=10)
    axes[0].set_ylabel("smallest area (mm²)", fontsize=10)
    axes[0].legend(loc="upper right", fontsize=10)
    S.save(fig, "dse_k_main")


if __name__ == "__main__":
    pareto()
    designs()
    plot_k()
    knobs()
    knobs_main()
    k_main()
