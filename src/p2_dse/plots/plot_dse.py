#!/usr/bin/env python3
"""Phase D figures from results/p2_dse/*.csv (src/p2_dse/dse.py), host matplotlib -> figures/plots/p2/:
  dse_pareto   one NPU: least area against the latency budget (S2 + S1), per model and precision, with the budgets
  dse_designs  least-area design per model, operating point and design (one NPU, two engines, dual-rate), with power
  dse_knobs    speed-up of each single knob move per stage, from a 128x128 bf16 base point
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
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
    designs = [d for d in read("designs.csv") if d["precisions"] == "int8 allowed" and d["design"] == "one NPU"
               and d["feasible"] in (True, "True")]
    fig, axes = plt.subplots(1, len(RT.MODELS), figsize=(12.5, 3.3), gridspec_kw={"wspace": 0.3})
    hw = ("N", "spad_kb", "precision", "tiling", "bw_gbs")
    for ax, (key, m) in zip(axes, RT.MODELS.items()):
        tot = {}
        for r in space:                                     # fastest point of each hardware: both systems at fmax
            if r["model"] == key and r["clock_ghz"] == fmax:
                k = tuple(r[c] for c in hw)
                t = tot.setdefault(k, [0.0, r["area_mm2"]])
                t[0] += r["time_ms"]
        for prec, c in PREC_COLOR.items():
            f = front([tuple(v) for k, v in tot.items() if k[2] == prec])
            ax.plot(*zip(*(f + [(1e5, f[-1][1])])), color=c, lw=1.6, drawstyle="steps-post", label=prec)
        ax.axvline(1e3 * RT.budget(m), color=S.INK, lw=1, ls=(0, (3, 2)))
        if m.get("target"):
            ax.axvline(1e3 * m["target"], color=S.INK2, lw=1, ls=(0, (1, 2)))
        for d in designs:
            if d["model"] == m["name"]:
                ax.scatter(d["s2_ms"] + d["s1_ms"], d["area_mm2"], marker="*", s=110, color=S.INK, zorder=5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(20, 3000)
        ax.set_ylim(1, 150)
        ax.set_title(m["name"], loc="left")
        ax.set_xlabel("latency, S2 + S1 (ms)")
    axes[0].set_ylabel("least area of one NPU (mm²)")
    handles = [plt.Line2D([], [], color=c, lw=1.6) for c in PREC_COLOR.values()]
    handles += [plt.Line2D([], [], color=S.INK, lw=1, ls=(0, (3, 2))),
                plt.Line2D([], [], color=S.INK2, lw=1, ls=(0, (1, 2))),
                plt.Line2D([], [], marker="*", color=S.INK, ls="", ms=10)]
    fig.legend(handles, list(PREC_COLOR) + ["RTC budget at the nominal s", "GR00T: 10 Hz inference target",
                                            "design picked (int8)"],
               ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.13), fontsize=7.5)
    S.save(fig, "dse_pareto")


def designs():
    ds = read("designs.csv")
    scen = ["one NPU", "two engines, pipelined", "dual-rate: one NPU", "dual-rate: two engines"]
    labels = ["one\nNPU", "two\nengines", "one\nNPU", "two\nengines"]
    panels = list(dict.fromkeys((d["model"], d["point"]) for d in ds))
    fig, axes = plt.subplots(1, len(panels), figsize=(13, 3.4), gridspec_kw={"wspace": 0.3}, sharey=True)
    for ax, (model, point) in zip(axes, panels):
        for k, (pset, color) in enumerate((("int8 allowed", "#2a78d6"), ("bf16 at least", "#1baf7a"))):
            for i, design in enumerate(scen):
                d = next(d for d in ds if d["model"] == model and d["point"] == point and d["precisions"] == pset
                         and d["design"] == design)
                x = i + (k - 0.5) * 0.38
                if d["feasible"] not in (True, "True"):
                    ax.text(x, 0.02, "✕", ha="center", va="bottom", color=color, fontsize=9,
                            transform=ax.get_xaxis_transform())
                    continue
                ax.bar(x, d["area_mm2"], width=0.36, color=color, edgecolor="white")
                ax.text(x, d["area_mm2"] * 1.06, f"{d['power_w']:.1f} W", ha="center", va="bottom", fontsize=6,
                        color=S.INK2, rotation=90)
        ax.axvline(1.5, color=S.GRID, lw=1)
        ax.text(0.5, 1.02, "S2 every replan", ha="center", fontsize=6.5, color=S.INK2,
                transform=ax.get_xaxis_transform())
        ax.text(2.5, 1.02, "S2 at 1 Hz", ha="center", fontsize=6.5, color=S.INK2,
                transform=ax.get_xaxis_transform())
        ax.set_xticks(range(len(scen)), labels, fontsize=7)
        ax.set_yscale("log")
        ax.set_ylim(1, 400)
        ax.grid(axis="x", visible=False)
        budget = next(d["budget_ms"] for d in ds if d["model"] == model and d["point"] == point)
        ax.set_title(f"{model}\n{point}, budget {budget:.0f} ms", loc="left", pad=16, fontsize=8.5)
    axes[0].set_ylabel("least area meeting the deadlines (mm²)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#2a78d6", "#1baf7a")]
    fig.legend(handles, ["int8 allowed", "bf16 or wider"], ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.1),
               fontsize=7.5)
    S.save(fig, "dse_designs")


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


if __name__ == "__main__":
    pareto()
    designs()
    knobs()
