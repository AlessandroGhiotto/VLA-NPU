#!/usr/bin/env python3
"""Part 3a figures from the committed CSVs in results/p3_quant/ (host matplotlib) -> figures/plots/p3/:
  quant_area        least area per scheme set, per model and design (one NPU / two NPUs; k = 1, k = 8, trained k)
  quant_time_split  time split of S1 and S2 (pi0.5, RoboDual) per scheme, with the conversion share (part-1 edge NPU)
  quant_vec         area of the chosen one-NPU designs against the vector-unit width, relative to part 2 (no conversions)
  quant_spot        PyTorchSim check of the conversion kernels: model / simulator cycle ratio
designs.csv holds only the chosen design of each scheme set (not every scheme), so (a) and (c) work per scheme set.
"""
import csv
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p1_profiling" / "plots"))
import style as S  # noqa: E402

S.OUT = S.REPO / "figures" / "plots" / "p3"
D = S.RESULTS / "p3_quant"
SETS = ["part 2 (no conversions)", "bf16 at least", "all schemes, one per NPU", "all schemes, mixing"]
SET_COLOR = dict(zip(SETS, ["#8a8984", "#eda100", "#1baf7a", "#2a78d6"]))


def rd(name):
    with (D / name).open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    S.OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(S.OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def area(r):
    return float(r["area_mm2"]) if r["feasible"] == "True" else None


def fig_area():
    rows = rd("designs.csv")
    models = list(dict.fromkeys(r["model"] for r in rows))
    cats = [("k = 1\none NPU", "one NPU, k = 1", "1"), ("k = 8\none NPU", "one NPU, S2 every k", "8"),
            ("k = 8\ntwo NPUs", "two NPUs, S2 every k", "8"), ("k = 20\none NPU", "one NPU, S2 every k", "20"),
            ("k = 20\ntwo NPUs", "two NPUs, S2 every k", "20")]
    fig, axes = plt.subplots(len(models), 1, figsize=(7.2, 2.5 * len(models)), sharey=True)
    for ax, m in zip(axes, models):
        sub = [r for r in rows if r["model"] == m]
        used = [c for c in cats if any(r["design"] == c[1] and r["k"] == c[2] for r in sub)]
        w = 0.2
        for i, c in enumerate(used):
            for j, s in enumerate(SETS):
                cand = [r for r in sub if r["scheme_set"] == s and r["design"] == c[1] and r["k"] == c[2]]
                if not cand:
                    continue
                r = min(cand, key=lambda r: float(r["area_mm2"]) if r["feasible"] == "True" else 1e9)
                x = i + (j - 1.5) * w
                a = area(r)
                if a is None:
                    ax.plot(x, 1.12, marker="x", color=SET_COLOR[s], markersize=6, mew=1.8, clip_on=False,
                            label="x: infeasible" if i == 0 and j == 0 else None, linestyle="none")
                else:
                    ax.bar(x, a, w * 0.9, color=SET_COLOR[s], label=s)
        ax.set_xticks(range(len(used)), [c[0] for c in used])
        ax.set_yscale("log")
        ax.set_ylim(1, 300)
        ax.set_ylabel("least area (mm²)")
        ax.set_title(f"{m}, {sub[0]['point']}", loc="left")
    h, l = axes[0].get_legend_handles_labels()
    for a in axes[1:]:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    by = dict(zip(l, h))
    names = [s for s in SETS if s in by] + ["x: infeasible"]
    fig.legend([by[s] for s in names if s in by], [s for s in names if s in by], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    save(fig, "quant_area")


def fig_split():
    rows = rd("bounds.csv")
    cols = [("array_pct", "array", "#2a78d6"), ("weight_wait_pct", "weight wait", "#8a8984"),
            ("vector_pct", "vector", "#eda100"), ("conversion_pct", "conversion", "#e87ba4"),
            ("dram_pct", "DRAM", "#1baf7a"), ("fixed_pct", "fixed", "#d8d6d0")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6))
    for ax, (m, sy) in zip(axes.flat, [("π0.5", "S2"), ("π0.5", "S1"), ("RoboDual", "S2"), ("RoboDual", "S1")]):
        sub = [r for r in rows if r["model"] == m and r["system"] == sy and r["setting"].startswith("part-1")]
        sub.sort(key=lambda r: float(r["ms"]))
        y = np.arange(len(sub))
        left = np.zeros(len(sub))
        for c, lab, col in cols:
            v = np.array([float(r[c]) for r in sub])
            ax.barh(y, v, left=left, color=col, label=lab, edgecolor="white", linewidth=0.6)
            left += v
        ax.set_yticks(y, [f"{r['scheme']}  ({float(r['ms']):.0f} ms)" for r in sub], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("share of time (%)")
        ax.set_title(f"{m} {sy}", loc="left")
        ax.grid(axis="y", visible=False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "quant_time_split")


def fig_vec():
    rows = rd("designs.csv")
    key = lambda r: (r["model"], r["point"], r["k"], r["design"], r["reuse"])
    base = {key(r): r for r in rows if r["scheme_set"] == "part 2 (no conversions)" and r["feasible"] == "True"}
    pts = {}
    for r in rows:
        if (r["scheme_set"] != "all schemes, mixing" or r["feasible"] != "True" or key(r) not in base
                or "/" in r["vec_mult"] or "W8A8" not in r["s2_scheme"] + r["s1_scheme"]):
            continue
        pts.setdefault(r["model"], []).append((int(r["vec_mult"]), float(r["area_mm2"]) / float(base[key(r)]["area_mm2"])))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    rng = np.random.default_rng(1)
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#8a8984"]
    for (m, p), c in zip(pts.items(), cols):
        xs = [np.log2(v) + rng.uniform(-0.12, 0.12) for v, _ in p]
        ax.scatter(xs, [a for _, a in p], s=22, color=c, label=m, edgecolor="white", linewidth=0.5)
    ax.axhline(1, color=S.INK2, lw=0.8, ls="--")
    ax.set_xticks([0, 1, 2], ["x1", "x2", "x4"])
    ax.set_xlabel("vector-unit width (multiple of the lane count)")
    ax.set_ylabel("area / area of the part 2 design")
    ax.legend(ncol=2, fontsize=7)
    ax.set_title("Chosen one-NPU designs with a W8A8 scheme (two-NPU designs with two widths left out)", fontsize=8, loc="left")
    save(fig, "quant_vec")


def fig_spot():
    rows = [r for r in rd("spot_conversions.csv") if r["ratio"]]
    what = ["whole layer", "plain layer", "kernels with a quantize", "conversion overhead (q run - plain run)"]
    layers = list(dict.fromkeys(r["layer"] for r in rows))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    w = 0.2
    cols = ["#2a78d6", "#8a8984", "#eb6834", "#1baf7a"]
    for j, wh in enumerate(what):
        for i, l in enumerate(layers):
            sel = [r for r in rows if r["layer"] == l and r["what"] == wh]
            for k, r in enumerate(sel):
                x = i + (j - 1.5) * w
                ax.bar(x, float(r["ratio"]), w * 0.9, color=cols[j], label=wh if i == 0 and k == 0 else None,
                       alpha=1.0 if "int8" in r["scheme"] else 0.55)
                if l == "robodual_llama_decode" and wh == "kernels with a quantize":
                    ax.annotate("dominated by the wrapper's\nwhole-KV-cache quantize\nat every decode step", (x, float(r["ratio"])),
                                xytext=(x - 0.1, 1.55), fontsize=7, ha="center", arrowprops=dict(arrowstyle="-", color=S.INK2))
    ax.axhline(1, color=S.INK2, lw=0.8, ls="--")
    ax.set_xticks(range(len(layers)), layers)
    ax.set_ylabel("cycles, model / PyTorchSim")
    ax.set_ylim(0, 1.8)
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    ax.set_title("Dark bars: int8 attention; light bars: bf16 attention (when both exist)", fontsize=8, loc="left")
    save(fig, "quant_spot")


if __name__ == "__main__":
    for f in (fig_area, fig_split, fig_vec, fig_spot):
        f()
