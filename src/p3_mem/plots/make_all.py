#!/usr/bin/env python3
"""Part 3b figures from the committed CSVs in results/p3_mem/ (host matplotlib) -> figures/plots/p3b/. The designs are the
ones with evidence on accuracy (*_supported.csv, formats.SUPPORTED), at most 102.4 GB/s of DRAM and 8 MB of L2.
  mem_ablation    least area at hierarchy level off / checked / all, per model (main operating points)
  mem_l2          least feasible area with the L2 size fixed, per model and design kind (l2_curve_supported.csv)
  mem_contention  slowdown of the two engines on one chip (model) and the two-core PyTorchSim check
  mem_checks      PyTorchSim checks: per-tile error of the old and the new model; L2 block cycles
  mem_intensity   MACs per DRAM byte of one pass of every stage, against the ridge of the 64x64 edge NPU
  mem_tensor_map  L2 candidates by size and reads per second, with the largest L2 and the break-even rates
  mem_objective   least-area against least-power design per point (level checked), L2 marked
stage_intensity.csv, tensor_map.csv and breakeven.json are written by src/p3_mem/insights.py.
l2_curve_supported.csv is written by src/p3_mem/l2_curve.py (runs the dse_mem sweep, about 2 min).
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
        ("RoboDual", "P1 = 66.7 ms", "RoboDual"), ("TIC-VLA", "P1 = 100 ms", "TIC-VLA"),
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
    rows = rd("ablation_supported.csv")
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
    """Least feasible area with the L2 size fixed, through dse_mem's selection (l2_curve_supported.csv), level all."""
    rows = [r for r in rd("l2_curve_supported.csv") if r["level"] == "all"]
    kinds = [("one NPU, S2 every k", "one NPU"), ("two engines, one chip, S2 every k", "two engines on one chip")]
    cols = [BLUE, ORANGE, GREEN, YELLOW, "#e87ba4", GREY]
    grid = sorted({float(r["l2_mb"]) for r in rows})
    none = {}                                                    # models without a design at any L2 size
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    for ax, (dsn, title) in zip(axes, kinds):
        for (m, p, short), col in zip(MAIN, cols):
            r = {float(x["l2_mb"]): x for x in rows if x["model"] == m and x["point"] == p and x["design"] == dsn}
            if not r:
                continue
            k = next(iter(r.values()))["k"]
            xs = [g for g in grid if r[g]["feasible"] == "True"]
            if not xs:
                none.setdefault(short, k)
                continue
            ys = [float(r[g]["area_mm2"]) for g in xs]
            ax.plot(xs, ys, marker="o", ms=5, color=col, label=f"{short} (k = {k})", ls="--" if short == "TIC-VLA" else "-")
            for g in grid:
                if r[g]["feasible"] != "True":
                    ax.plot([g], [1.0], marker="x", ms=7, color=col)
        ax.set_yscale("log")
        ax.set_ylim(0.9, 20)
        ax.set_xscale("symlog", linthresh=1, base=2)
        ax.set_xticks(grid, [f"{g:g}" for g in grid])
        ax.set_xlabel("L2 size (MB), fixed")
        ax.set_title(title + ", level all", loc="left")
    axes[0].set_ylabel("least feasible area (mm$^2$)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=9, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.995, 0.125, "usual time limit of each model. No design at any L2 size: " + ", ".join(f"{m} (k = {k})" for m, k in none.items()),
             ha="right", fontsize=8, color=S.INK2)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    save(fig, "mem_l2")


def fig_contention():
    d = [r for r in rd("designs_supported.csv") if r["level"] == "checked" and r["options"] == ""
         and r["design"] == "two engines, one chip, S2 every k" and r["k"] == "8"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    cols = []
    for m, p, short in MAIN:
        r = [x for x in d if x["model"] == m and x["point"] == p]
        cols.append((short, r[0] if r and r[0]["feasible"] == "True" else None))
    w = 0.38
    for j, (key, alone, lab, col) in enumerate([("s1_ms", "s1_ms_alone", "System 1", BLUE),
                                                ("s2_ms", "s2_ms_alone", "System 2", ORANGE)]):
        for i, (_, r) in enumerate(cols):
            if r is not None:
                ax.bar(i + (j - 0.5) * w, float(r[key]) / float(r[alone]), w * 0.92, color=col, label=lab if i == 0 else None)
    for i, (short, r) in enumerate(cols):
        if r is None:
            ax.text(i, 1.01, "no feasible\ndesign", ha="center", va="bottom", fontsize=9, color=S.INK2)
    ax.axhline(1, color=S.INK2, lw=0.8, ls="--")
    ax.set_xticks(range(len(cols)), [c[0] for c in cols], rotation=30, ha="right")
    ax.set_ylabel("time with contention / time alone")
    ax.set_title("Model: chosen two-engine designs, k = 8\n(each engine streams only part of the time)", loc="left", fontsize=11)
    ax.set_ylim(0, 2)
    ax.legend(fontsize=10, loc="upper right")
    ax = axes[1]
    c = [r for r in rd("check_two_core.csv") if r["variant"] == "full" and r["params"] == "fill"
         and r["case"].endswith("throughout")]
    labs = ["System 1 (expert)\nwith System 2 running", "System 2 (Gemma)\nwith System 1 running"]
    ser = [("slowdown_measured", "PyTorchSim", S.INK), ("slowdown_fair_ualone", "fair: equal share of the bandwidth\nwhile both stream", BLUE),
           ("slowdown_split_ualone", "split: a fixed half of the bandwidth\nfor each engine", GREEN)]
    for j, (key, lab, col) in enumerate(ser):
        ax.bar(np.arange(len(c)) + (j - 1) * 0.26, [float(r[key]) for r in c], 0.24, color=col, label=lab)
    ax.set_xticks(range(len(c)), [labs[0] if r["system"] == "S1" else labs[1] for r in c])
    ax.set_ylabel("time together / time alone")
    ax.set_title("PyTorchSim check: two cores, both streaming\nall the time, one DRAM", loc="left", fontsize=11)
    ax.legend(fontsize=9, loc="upper left")
    ax.set_ylim(0, 3.4)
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


KEY_SHORT = {"smolvla": "SmolVLA", "groot": "GR00T", "pi05": "π0.5", "robodual": "RoboDual", "ticvla": "TIC-VLA",
             "ticvla_lean": "TIC-VLA lean"}
NAME_SHORT = {m: short for m, _, short in MAIN}
MODEL_COL = {"SmolVLA": BLUE, "GR00T": ORANGE, "π0.5": GREEN, "RoboDual": "#8a63c2", "TIC-VLA": YELLOW,
             "TIC-VLA lean": GREY}
S2_COL, S1_COL = "#2a78d6", "#eda100"


def breakeven():
    import json
    return json.loads((D / "breakeven.json").read_text())


def fig_intensity():
    rows = [r for r in rd("stage_intensity.csv") if r["model"] != "ticvla_lean"]
    be = breakeven()
    fig, ax = plt.subplots(figsize=(14, 4.8))
    x, ticks, labels, groups = 0, [], [], []
    for key in KEY_SHORT:
        rs = [r for r in rows if r["model"] == key]
        if not rs:
            continue
        x0 = x
        for r in rs:
            v = float(r["macs_per_byte"])
            dec = r["decode"] == "True"
            ax.bar(x, v, 0.8, color=S2_COL if r["system"] == "S2" else S1_COL, hatch="//" if dec else None,
                   edgecolor="white" if not dec else S.INK, linewidth=0.6)
            ax.text(x, v * 1.12, f"M={r['m_rows']}", ha="center", va="bottom", fontsize=7.5, color=S.INK)
            ticks.append(x)
            labels.append(r["stage"].replace("gen_", "").replace("spec_", "").replace("policy_encode", "pol. enc."))
            x += 1
        groups.append(((x0 + x - 1) / 2, KEY_SHORT[key]))
        x += 0.8
    ax.set_yscale("log")
    ax.set_ylim(0.5, 3000)
    ax.axhline(be["ridge_macs_per_byte"], color=S.INK, lw=1, ls="--")
    ax.text(x - 0.6, be["ridge_macs_per_byte"] * 1.1, "64×64 NPU, 51.2 GB/s: compute-bound above",
            ha="right", va="bottom", fontsize=9)
    ax.set_xticks(ticks, labels, rotation=40, ha="right", fontsize=9)
    for gx, name in groups:
        ax.text(gx, 330, name, ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("MACs per DRAM byte (one pass)")
    ax.set_xlim(-0.7, x - 0.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=S2_COL, label="System 2"), Patch(color=S1_COL, label="System 1"),
                       Patch(facecolor="white", edgecolor=S.INK, hatch="//", label="token-by-token decode")],
              fontsize=9, loc="upper left", ncol=3, frameon=False)
    fig.tight_layout()
    save(fig, "mem_intensity")


def fig_intensity_main():
    """Deck version of fig_intensity: per model, MACs per DRAM byte of one pass of System 2's non-decode stages,
    of System 1, and of the token-by-token decode stages (sum of MACs over sum of bytes)."""
    rows = [r for r in rd("stage_intensity.csv") if r["model"] != "ticvla_lean"]
    be = breakeven()
    cats = [("System 2", lambda r: r["system"] == "S2" and r["decode"] == "False", S2_COL, None),
            ("System 1", lambda r: r["system"] == "S1", S1_COL, None),
            ("LLM-style decode (in System 2)", lambda r: r["decode"] == "True", "white", "//")]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    names = [k for k in KEY_SHORT if k != "ticvla_lean"]
    w = 0.26
    for ci, (lab, f, col, hatch) in enumerate(cats):
        for mi, key in enumerate(names):
            rs = [r for r in rows if r["model"] == key and f(r)]
            if not rs:
                continue
            v = sum(float(r["macs"]) for r in rs) / sum(float(r["dram_bytes"]) for r in rs)
            ax.bar(mi + (ci - 1) * w, v, w, color=col, hatch=hatch, edgecolor=S.INK if hatch else "white",
                   linewidth=0.6, label=lab if mi == 0 or (hatch and key == "robodual") else None)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 600)
    ax.axhline(be["ridge_macs_per_byte"], color=S.INK, lw=1, ls="--")
    ax.text(len(names) - 0.5, be["ridge_macs_per_byte"] * 2, "above the line: compute sets the time (64×64, 51.2 GB/s)",
            ha="right", va="bottom", fontsize=9)
    ax.set_xticks(range(len(names)), [KEY_SHORT[k] for k in names], fontsize=10)
    ax.set_ylabel("MACs per DRAM byte")
    h, l = ax.get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    ax.legend(seen.values(), seen.keys(), fontsize=9, loc="upper left", ncol=3, frameon=False)
    fig.tight_layout()
    save(fig, "mem_intensity_main")


def fig_tensor_map(singles=True, name="mem_tensor_map"):
    rows = [r for r in rd("tensor_map.csv") if r["model"] != "ticvla_lean"]
    be = breakeven()
    fig, ax = plt.subplots(figsize=(10, 5.6) if singles else (7.2, 4.2))
    lo = be["area_reads_per_s_run"] * be["s1_duty_min"]
    ax.axhspan(lo, be["area_reads_per_s_run"], color=GREY, alpha=0.15, lw=0)
    x0 = 2e-4 if singles else 4e-2
    ax.text(x0, be["area_reads_per_s_run"] * 0.8, "L2 pays for area above this band\n(the band: how long System 1 "
            "runs per period)", fontsize=9, va="top")
    ax.axhline(be["power_reads_per_s"], color=ORANGE, lw=1.2, ls="--")
    ax.text(12, be["power_reads_per_s"] * 1.12, "L2 pays for power above", fontsize=9, color=ORANGE)
    ax.axvline(be["l2_max_mb"], color=S.INK, lw=1, ls=":")
    ax.text(be["l2_max_mb"] * 1.1, 0.12, "largest L2\nin the sweep", fontsize=9)
    marks = {("S1", "weights"): ("o", "S1 weights"), ("S2", "weights"): ("s", "S2 weights"),
             ("S1", "S2->S1 data"): ("^", "S2 → S1 data")}
    for key, short in KEY_SHORT.items():
        if key == "ticvla_lean":
            continue
        col = MODEL_COL[short]
        it = [r for r in rows if r["model"] == key and r["group"] == "False" and float(r["reads_per_s"]) > 0]
        if singles:
            ax.scatter([float(r["mb"]) for r in it], [float(r["reads_per_s"]) for r in it], s=6, color=col,
                       alpha=0.25, lw=0)
        for r in rows:
            if r["model"] == key and r["group"] == "True" and float(r["reads_per_s"]) > 0:
                m, _ = marks[(r["system"], r["kind"])]
                ax.scatter(float(r["mb"]), float(r["reads_per_s"]), s=90, marker=m, color=col, edgecolor=S.INK,
                           lw=0.6, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-4 if singles else 3e-2, 3e4)
    ax.set_ylim(0.1, 2e4)
    ax.set_xlabel("size (MB)")
    ax.set_ylabel("reads per second (average)")
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], ls="", marker="o", color=MODEL_COL[s], label=s) for s in KEY_SHORT.values()
          if s != "TIC-VLA lean"]
    h2 = [Line2D([], [], ls="", marker=m, color="white", markeredgecolor=S.INK, label=l) for m, l in marks.values()]
    if singles:
        h2.append(Line2D([], [], ls="", marker="o", markersize=3, color=GREY, alpha=0.5, label="single tensor"))
    l1 = ax.legend(handles=h1, fontsize=9, loc="upper right", title="model", title_fontsize=9)
    ax.add_artist(l1)
    ax.legend(handles=h2, fontsize=9, loc="lower left", title="whole group", title_fontsize=9)
    fig.tight_layout()
    save(fig, name)


def fig_objective():
    rows = [r for r in rd("objective_supported.csv") if r["level"] == "checked" and r["area_obj_area_mm2"]]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for r in rows:
        short = NAME_SHORT.get(r["model"], r["model"])
        col = MODEL_COL.get(short, GREY)
        xa, ya = float(r["area_obj_area_mm2"]), float(r["area_obj_power_w"])
        xp, yp = float(r["power_obj_area_mm2"]), float(r["power_obj_power_w"])
        ax.plot([xa, xp], [ya, yp], color=GREY, lw=0.6, alpha=0.6, zorder=1)
        ax.scatter(xa, ya, s=28, facecolor="white", edgecolor=col, lw=1.2, zorder=2)
        l2 = r["power_obj_l2_mb"] not in ("", "0")
        ax.scatter(xp, yp, s=40 if l2 else 28, marker="o" if l2 else "s", color=col if l2 else "white",
                   edgecolor=col, lw=1.2, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("chip area (mm²)")
    ax.set_ylabel("average power (W)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", color=MODEL_COL[s], label=s) for s in MODEL_COL]
    h += [Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor=S.INK, label="least area"),
          Line2D([], [], ls="", marker="s", markerfacecolor="white", markeredgecolor=S.INK,
                 label="least power, no L2"),
          Line2D([], [], ls="", marker="o", color=S.INK, label="least power, with L2")]
    ax.legend(handles=h, fontsize=9, loc="upper left", ncol=2)
    fig.tight_layout()
    save(fig, "mem_objective")


def fig_objective_main():
    """Deck version of fig_objective: per model, the least-power design over the least-area one (median and
    quartiles over the operating points at level checked), area on the left, power on the right."""
    import statistics as st
    rows = [r for r in rd("objective_supported.csv") if r["level"] == "checked" and r["area_obj_area_mm2"]
            and r["power_obj_area_mm2"]]
    models = [s for s in MODEL_COL if any(NAME_SHORT.get(r["model"], r["model"]) == s for r in rows)]
    data = {}
    for short in models:
        rs = [r for r in rows if NAME_SHORT.get(r["model"], r["model"]) == short]
        data[short] = ([float(r["power_obj_area_mm2"]) / float(r["area_obj_area_mm2"]) for r in rs],
                       [float(r["power_obj_power_w"]) / float(r["area_obj_power_w"]) for r in rs],
                       sum(r["power_obj_l2_mb"] not in ("", "0") for r in rs), len(rs))
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True)
    y = list(range(len(models)))[::-1]
    for ax, i, what in ((axes[0], 0, "area"), (axes[1], 1, "power")):
        for yy, short in zip(y, models):
            v = sorted(data[short][i])
            q1, med, q3 = st.quantiles(v, n=4) if len(v) > 1 else (v[0],) * 3
            ax.barh(yy, med, 0.6, color=MODEL_COL[short])
            ax.plot([q1, q3], [yy, yy], color=S.INK, lw=1.2)
            ax.text(med, yy + 0.36, f"×{med:.2f}", ha="center", va="bottom", fontsize=9)
        ax.axvline(1, color=S.INK, lw=1, ls="--")
        ax.set_title(f"{what}(P) / {what}(A)", fontsize=12)
        ax.set_xlim(0, 1.15 * max(st.quantiles(data[s][i], n=4)[2] for s in models))
    axes[0].set_yticks(y, [s + ("\n(L2 in every design)" if data[s][2] == data[s][3] else "") for s in models])
    axes[0].set_ylim(-0.6, len(models) - 0.2)
    fig.text(0.99, 0.01, "bar: median over the operating points; line: middle half", ha="right", fontsize=8.5,
             color=GREY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "mem_objective_main")


if __name__ == "__main__":
    for f in (fig_ablation, fig_l2, fig_contention, fig_checks, fig_intensity, fig_tensor_map, fig_objective,
              fig_objective_main):
        f()
    fig_tensor_map(singles=False, name="mem_tensor_map_main")
    fig_intensity_main()
