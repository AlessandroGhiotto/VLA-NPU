#!/usr/bin/env python3
"""Part 3a figures from the committed CSVs in results/p3_quant/ (host matplotlib) -> figures/plots/p3/:
  quant_area        least area per single scheme, per model and design kind (k = 1, 8, 20; one NPU / two NPUs)
  quant_time_split  time split of S1 and S2 (pi0.5, RoboDual) per scheme, with the conversion share (part-1 edge NPU)
  quant_vec         least area against the vector-unit width 1 / 2 / 4, per model
  quant_spot        PyTorchSim check of the conversion kernels: model / simulator cycle ratio
  quant_area_main   deck: least area at k = 8 per model: formats with evidence, any format, part 2's free int8, bf16
  quant_split_main  deck: time split of pi0.5 S2 and S1 for four schemes (part-1 edge NPU)
  quant_common      least area against k with every model at a 100 ms deadline (RoboDual at its own 67 ms)
quant_area reads by_scheme.csv (every NPU on one scheme), quant_vec reads vec_width_supported.csv (vector width
fixed, formats with evidence), both written by src/p3_quant/dse_quant.py.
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
    """Least area for every single scheme (all NPUs on that scheme), from by_scheme.csv. Colour: area relative to the
    least area of the column; number: area in mm2. The part 2 int8 and bf16 rows are the references."""
    rows = [r for r in rd("by_scheme.csv") if "common" not in r["point"]]      # paper operating points
    order = ["int8 (part 2)", "bf16", "fp32", "W8A16", "W4A16"] + [s for s in dict.fromkeys(r["scheme"] for r in rows)
                                                                    if s.startswith("W8A8")]
    order = list(dict.fromkeys(order))
    models = list(dict.fromkeys((r["model"], r["point"]) for r in rows))
    short = lambda m, p: {"TIC-VLA (130 CoT tokens, no K/V pass)": "TIC-VLA lean"}.get(m, m) + "\n" + p.replace(" (10 Hz)", "")
    panels = [("one NPU, k = 1", "1", "one NPU, k = 1"), ("one NPU, S2 every k", "8", "one NPU, k = 8"),
              ("two NPUs, S2 every k", "8", "two NPUs, k = 8"), ("one NPU, S2 every k", "20", "one NPU, k = 20"),
              ("two NPUs, S2 every k", "20", "two NPUs, k = 20")]
    fig, axes = plt.subplots(3, 2, figsize=(11, 15))
    axes = axes.flat
    for ax, (dsn, k, title) in zip(axes, panels):
        cols = [(m, p) for m, p in models if any(r["model"] == m and r["point"] == p and r["design"] == dsn
                                                 and r["k"] == k for r in rows)]
        A = np.full((len(order), len(cols)), np.nan)
        for r in rows:
            if r["design"] == dsn and r["k"] == k and (r["model"], r["point"]) in cols and r["feasible"] == "True":
                A[order.index(r["scheme"]), cols.index((r["model"], r["point"]))] = float(r["area_mm2"])
        rel = A / np.nanmin(np.where(np.isnan(A), np.inf, A), axis=0)
        im = ax.imshow(np.log2(rel), cmap="YlOrRd", vmin=0, vmax=3, aspect="auto")
        for i in range(len(order)):
            for j in range(len(cols)):
                t = "inf." if np.isnan(A[i, j]) else (f"{A[i, j]:.1f}" if A[i, j] < 100 else f"{A[i, j]:.0f}")
                ax.text(j, i, t, ha="center", va="center", fontsize=7, color=S.MUTED if np.isnan(A[i, j]) else S.INK)
        ax.set_xticks(range(len(cols)), [short(*c).replace("\n", ", ") for c in cols], fontsize=6.5, rotation=40, ha="right")
        ax.set_yticks(range(len(order)), order, fontsize=7)
        ax.axhline(0.5, color="white", lw=2)
        ax.grid(False)
        ax.set_title(title, loc="left")
    last = fig.axes[5]
    last.axis("off")
    cb = fig.colorbar(im, ax=last, location="top", fraction=0.2, ticks=[0, 1, 2, 3])
    cb.ax.set_xticklabels(["1x", "2x", "4x", "8x or more"])
    cb.set_label("area relative to the least area of the model's column")
    last.text(0, 0.3, "Numbers: least area in mm2 (all NPUs on the scheme in the row).\n'inf.': no feasible design.\n"
              "Top row: part 2 int8, the no-conversion reference.", fontsize=8, transform=last.transAxes, va="top")
    fig.tight_layout()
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
    """Least area with the vector width fixed to 1, 2 or 4 on every NPU (vec_width_supported.csv), relative to the least of
    the three widths of the same design; one line per model, operating point and k. Colour: model; line style: k;
    marker: GR00T's 10 Hz point (square) against every other point (circle)."""
    from matplotlib.lines import Line2D
    rows = [r for r in rd("vec_width_supported.csv") if "common" not in r["point"]]     # paper operating points
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    models = list(dict.fromkeys(r["model"] for r in rows))
    cols = dict(zip(models, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#8a8984"]))
    styles = {"1": "-", "8": "--", "20": ":"}
    short = {"TIC-VLA (130 CoT tokens, no K/V pass)": "TIC-VLA lean"}
    groups = {}
    for r in rows:
        if r["feasible"] == "True":
            groups.setdefault((r["model"], r["point"], r["k"], r["design"], r["reuse"]), {})[int(r["vec_mult_fixed"])] = float(r["area_mm2"])
    for ax, one in zip(axes, (True, False)):
        for (m, p, k, dsn, ru), v in groups.items():
            if k not in styles or dsn.startswith("one") != one or len(v) < 2:
                continue
            lo = min(v.values())
            xs = sorted(v)
            ax.plot([[1, 2, 4].index(x) for x in xs], [v[x] / lo for x in xs], marker="s" if "10 Hz" in p else "o",
                    ms=4.5, lw=1.4, ls=styles[k], color=cols[m], alpha=0.85)
        ax.set_xticks([0, 1, 2], ["x1", "x2", "x4"])
        ax.set_xlabel("vector-unit width (multiple of the lane count, every NPU)")
        ax.set_title("one NPU (k = 1, 8, trained k)" if one else "two NPUs (k = 8, trained k)", loc="left")
    axes[0].set_ylabel("area / least area over the three widths")
    hm = [Line2D([], [], color=cols[m], lw=2, label=short.get(m, m)) for m in models]
    hk = [Line2D([], [], color=S.INK2, ls=st, lw=1.4, label=f"k = {k}" + (" (TIC-VLA trained k)" if k == "20" else ""))
          for k, st in styles.items()]
    hp = [Line2D([], [], color=S.INK2, marker="o", ls="none", label="operating point of the model"),
          Line2D([], [], color=S.INK2, marker="s", ls="none", label="GR00T s = 3 (10 Hz)")]
    axes[1].legend(handles=hm + hk + hp, fontsize=7, loc="upper left")
    fig.tight_layout()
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


MAIN_SETS = [("bf16 at least", "bf16 or fp32 only", "#eda100"),
             ("part 2 (no conversions)", "int8 without conversions (part 2)", "#8a8984"),
             ("supported schemes, mixing", "formats with evidence, with conversions", "#2a78d6"),
             ("all schemes, mixing", "any format, with conversions", "#a9c9ef")]
SHORT = {"TIC-VLA (130 CoT tokens, no K/V pass)": "TIC-VLA\nlean", "GR00T N1.7": "GR00T"}


def fig_area_main():
    """Deck figure: least area at k = 8 for each model and operating point, one NPU and two NPUs, for four scheme
    sets (designs.csv). Log scale; x = no feasible design."""
    rows = [r for r in rd("designs.csv") if r["k"] == "8" and "common" not in r["point"]]
    cols = list(dict.fromkeys((r["model"], r["point"]) for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, design in zip(axes, ["one NPU, S2 every k", "two NPUs, S2 every k"]):
        w = 0.21
        for i, (sset, lab, col) in enumerate(MAIN_SETS):
            for j, (m, pt) in enumerate(cols):
                r = next(r for r in rows if r["scheme_set"] == sset and r["design"] == design
                         and r["model"] == m and r["point"] == pt)
                x = j + (i - 1.5) * w
                a = area(r)
                if a is None:
                    ax.plot(x, 1.15, marker="x", color=col, ms=6, mew=1.6)
                else:
                    ax.bar(x, a, w, color=col, label=lab if j == 0 else None)
        ax.set_yscale("log")
        ax.set_ylim(1, 300)
        names = [SHORT.get(m, m) + ("\n10 Hz" if "10 Hz" in pt else "") for m, pt in cols]
        ax.set_xticks(range(len(cols)), names, fontsize=8)
        ax.set_title(design.replace("S2 every k", "k = 8"), loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("least area (mm$^2$, log)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=8)
    fig.text(0.99, 0.01, "x: no feasible design", ha="right", fontsize=7, color=S.INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    save(fig, "quant_area_main")


def fig_split_main():
    """Deck figure: time split of pi0.5 S2 and S1 on the part-1 edge NPU for five schemes (bounds.csv)."""
    rows = rd("bounds.csv")
    cols = [("array_pct", "array", "#2a78d6"), ("weight_wait_pct", "weight wait", "#8a8984"),
            ("vector_pct", "vector", "#eda100"), ("conversion_pct", "conversion", "#e87ba4"),
            ("dram_pct", "DRAM", "#1baf7a"), ("fixed_pct", "fixed", "#d8d6d0")]
    schemes = [("bf16", "bf16"), ("int8 (part 2)", "int8, no conversions (part 2)"),
               ("W4A16", "W4A16"),
               ("W8A8 dynamic attn-bf16 rescale-array", "W8A8, rescale on the array"),
               ("W8A8 dynamic attn-bf16 rescale-vector", "W8A8, rescale on the vector unit")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), width_ratios=(1.45, 1))
    for ax, sy in zip(axes, ["S2", "S1"]):
        sub = {r["scheme"]: r for r in rows if r["model"] == "π0.5" and r["system"] == sy
               and r["setting"].startswith("part-1")}
        y = np.arange(len(schemes))
        left = np.zeros(len(schemes))
        for c, lab, col in cols:
            v = np.array([float(sub[s][c]) for s, _ in schemes])
            ax.barh(y, v, left=left, color=col, label=lab, edgecolor="white", linewidth=0.6)
            left += v
        ax.set_yticks(y, [(f"{n}  " if sy == "S2" else "") + f"({float(sub[s]['ms']):.0f} ms)"
                          for s, n in schemes], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("share of time (%)")
        ax.set_title(f"π0.5 {'System 2' if sy == 'S2' else 'System 1'}", loc="left")
        ax.grid(axis="y", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "quant_split_main")


COMMON = [("SmolVLA", "s = 3 (100 ms, common)", "SmolVLA", "#2a78d6"),
          ("GR00T N1.7", "s = 3 (10 Hz)", "GR00T", "#eb6834"),
          ("π0.5", "s = 5 (100 ms, common)", "π0.5", "#1baf7a"),
          ("TIC-VLA", "P1 = 100 ms", "TIC-VLA", "#e87ba4"),
          ("TIC-VLA (130 CoT tokens, no K/V pass)", "P1 = 100 ms", "TIC-VLA lean", "#8a8984"),
          ("RoboDual", "P1 = 66.7 ms", "RoboDual (67 ms)", "#eda100")]


def fig_common():
    """Least area against k, every model at a 100 ms System-1 deadline (RoboDual at its own 67 ms, dashed), formats
    with evidence ("supported schemes, mixing"); left one NPU, right two NPUs (designs.csv)."""
    rows = [r for r in rd("designs.csv") if r["scheme_set"] == "supported schemes, mixing"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, kinds, title in ((axes[0], ("one NPU, k = 1", "one NPU, S2 every k"), "one NPU"),
                             (axes[1], ("two NPUs, S2 every k",), "two NPUs")):
        for m, pt, lab, col in COMMON:
            pts = sorted((int(r["k"]), area(r)) for r in rows
                         if r["model"] == m and r["point"] == pt and r["design"] in kinds)
            k = [p[0] for p in pts if p[1] is not None]
            a = [p[1] for p in pts if p[1] is not None]
            ax.plot(k, a, marker="o", ms=4, color=col, label=lab, ls="--" if "67 ms" in lab else "-")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ks = [1, 2, 4, 8, 16, 32]
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.minorticks_off()
        ax.set_xlabel("k (System-2 runs every k System-1 runs)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("least area (mm$^2$, log)")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, loc="upper center", ncol=6)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "quant_common")


if __name__ == "__main__":
    for f in (fig_area, fig_split, fig_vec, fig_spot, fig_area_main, fig_split_main, fig_common):
        f()
