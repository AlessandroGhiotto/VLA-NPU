#!/usr/bin/env python3
"""Part-1 views for the three VLAs on the reference edge NPU (cost model), host matplotlib.

Reads results/p2_workloads/{analysis_stages,analysis_classes}.csv and <model>/timeline.csv
(src/p2_workloads/analyze_models.py) and writes figures/plots/p2/:
  models_roofline     roofline per stage: compulsory FLOP/B (ideal) vs FLOP/B of the modelled traffic
  models_roofline_main  deck version: one point per model, one panel per system
  models_classes      where the action chunk goes, per stage and kernel class
  models_timeline     the kernel sequence of one action chunk, coloured by kernel class
  models_time         where the time goes: array / vector / exposed DRAM / per-kernel latency, vs roofline ideal
  models_traffic      where the traffic comes from: compulsory / round trips / tiling re-reads, vs compulsory
Colours reuse part 1's validated slots (src/p1_profiling/plots/style.py): stage slots, kernel-class slots,
part-1 attribution colours.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p1_profiling" / "plots"))
import style as S  # noqa: E402

S.OUT = S.REPO / "figures" / "plots" / "p2"
WORK = S.RESULTS / "p2_workloads"
MODELS = ["SmolVLA", "GR00T N1.7", "π0.5", "RoboDual", "TIC-VLA", "TIC-VLA (130 CoT tokens, no K/V pass)"]
ALL = MODELS                                                         # panels of timeline, time, traffic
KEY = {"SmolVLA": "smolvla", "GR00T N1.7": "groot", "π0.5": "pi05", "RoboDual": "robodual", "TIC-VLA": "ticvla",
       "TIC-VLA (130 CoT tokens, no K/V pass)": "ticvla_lean"}
TITLE = {}
STAGE_COLOR = {**S.STAGE_COLOR, "adapter": S.STAGE_COLOR["connector"],
               "gen_vision": S.STAGE_COLOR["vision"], "gen_prefix": S.STAGE_COLOR["prefix"],
               "gen_decode": "#e87ba4", "spec_encode": "#8c8c8c", "spec_denoise": S.STAGE_COLOR["denoise"],
               "decode": "#e87ba4", "kv_forward": "#8e6bd1", "policy_encode": "#8c8c8c",
               "policy": S.STAGE_COLOR["denoise"]}
STAGE_NAME = {"vision": "vision", "connector": "connector", "prefix": "VLM prefix", "adapter": "VL adapter",
              "denoise": "action expert", "gen_vision": "generalist vision", "gen_prefix": "generalist prefill",
              "gen_decode": "generalist decode", "spec_encode": "specialist encoder",
              "spec_denoise": "specialist denoise", "decode": "VLM decode", "kv_forward": "VLM K/V pass",
              "policy_encode": "policy encoder", "policy": "policy"}
TIME = [("array_ms", "array busy"), ("vector_ms", "vector unit"), ("exposed_ms", "waiting on DRAM"),
        ("lat_ms", "kernel start-up")]
TIME_COLOR = ["#2a78d6", "#e87ba4", "#eda100", S.MUTED]
TRAFFIC = [("compulsory_mb", "compulsory"), ("roundtrip_mb", "kernel round trips"), ("reread_mb", "tiling re-reads")]
TRAFFIC_COLOR = ["#2a78d6", "#eb6834", "#eda100"]
PEAK_TFLOPS, BW = 8.192, 51.2                                         # reference NPU: 64x64 at 1 GHz, LPDDR5 x4
SUBTITLE = "reference edge NPU: 64×64, 4 MB, 51.2 GB/s, fp32 (cost model)"


def rows(name):
    return [{k: S._num(v) for k, v in r.items()} for r in S.read(f"p2_workloads/{name}")]


def label(r):
    return f"{STAGE_NAME[r['stage']]} ×{int(r['per_chunk'])}"


def roofline(stages):
    fig, axes = plt.subplots(1, len(MODELS), figsize=(20, 3.6), sharey=True)
    x = [1, PEAK_TFLOPS * 1e3 / BW, 3e3]                               # roof with its ridge point (160 FLOP/B)
    for ax, model in zip(axes, MODELS):
        ax.plot(x, [min(PEAK_TFLOPS, BW * v / 1e3) for v in x], color=S.INK2, lw=1)
        for r in (r for r in stages if r["model"] == model):
            c = STAGE_COLOR[r["stage"]]
            ideal = r["gflop"] * 1e3 / r["compulsory_roofline_mb"]
            actual = r["gflop"] * 1e3 / r["bytes_mb"]
            perf = r["gflop"] / r["ms"]
            ax.scatter(ideal, min(PEAK_TFLOPS, BW * ideal / 1e3), s=40, facecolor="white", edgecolor=c, lw=1.5,
                       zorder=3)
            ax.scatter(actual, perf, s=40, color=c, zorder=4, label=label(r))
            ax.annotate("", (actual, perf), (ideal, min(PEAK_TFLOPS, BW * ideal / 1e3)),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, shrinkA=4, shrinkB=4))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(0.05, 20)
        ax.set_title(model, loc="left")
        ax.set_xlabel("FLOP per DRAM byte")
        ax.legend(loc="lower right", fontsize=7)
    axes[0].set_ylabel("TFLOP/s")
    fig.suptitle(f"Roofline per stage: hollow = ideal (compulsory traffic only), filled = modelled. {SUBTITLE}",
                 fontsize=8.5, color=S.INK2, y=1.02)
    S.save(fig, "models_roofline")


def roofline_main(stages):
    """Deck version: one point per model (modelled traffic and time), one panel per system."""
    system = {(r["model"], r["stage"]): r["system"] for r in S.read("p2_workloads/workload_summary.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True, gridspec_kw={"wspace": 0.08})
    x = [1, PEAK_TFLOPS * 1e3 / BW, 1e3]
    right = {("SmolVLA", "S1"): -5, ("GR00T N1.7", "S1"): 6, ("RoboDual", "S1"): -5}   # label shift (points)
    for ax, (sysname, lab, c) in zip(axes, (("S2", "System 2", "#2a78d6"), ("S1", "System 1", "#eda100"))):
        ax.plot(x, [min(PEAK_TFLOPS, BW * v / 1e3) for v in x], color=S.INK2, lw=1.4)
        for model in MODELS[:5]:
            rs = [r for r in stages if r["model"] == model and system[model, r["stage"]] == sysname]
            tot = {k: sum(r[k] * r["per_chunk"] for r in rs) for k in ("gflop", "bytes_mb", "ms")}
            px, py = tot["gflop"] * 1e3 / tot["bytes_mb"], tot["gflop"] / tot["ms"]
            print(f"{model} {sysname}: {px:.1f} FLOP/B, {py:.2f} TFLOP/s")
            ax.scatter(px, py, s=60, color=c, zorder=4)
            side = -1 if (model, sysname) == ("SmolVLA", "S1") else 1
            dy = {("SmolVLA", "S1"): 6}.get((model, sysname), right.get((model, sysname), 0))
            ax.annotate(model, (px, py), xytext=(8 * side, dy), textcoords="offset points", fontsize=9.5,
                        ha="left" if side > 0 else "right", va="center")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(3, 1e3)
        ax.set_ylim(0.2, 14)
        ax.set_title(lab, loc="left", fontsize=11)
        ax.set_xlabel("FLOP per DRAM byte", fontsize=10)
        ax.text(170, 8.8, "limit of the array", fontsize=9, color=S.INK2, va="bottom")
        ax.text(45, 3.0, "limit of\nthe DRAM", fontsize=9, color=S.INK2, ha="right", va="bottom")
    axes[0].set_ylabel("TFLOP/s", fontsize=10)
    S.save(fig, "models_roofline_main")


def classes(cls_rows):
    fig, axes = plt.subplots(len(MODELS), 1, figsize=(12, 11),
                             gridspec_kw={"hspace": 0.95, "height_ratios": [4, 4, 3.6, 5, 6, 5]})
    for ax, model in zip(axes, MODELS):
        rs = [r for r in cls_rows if r["model"] == model]
        stages = list(dict.fromkeys(r["stage"] for r in rs))
        total = sum(r["ms"] * r["per_chunk"] for r in rs)
        for i, st in enumerate(stages):
            left = 0
            for cl in S.CLASSES:
                v = sum(r["ms"] * r["per_chunk"] for r in rs if r["stage"] == st and r["class"] == cl)
                ax.barh(i, v, left=left, height=0.62, color=S.CLASS_COLOR[cl], edgecolor="white", linewidth=1)
                left += v
            ax.text(left, i, f"  {left:,.0f} ms ({100 * left / total:.0f}%)", va="center", fontsize=7,
                    color=S.INK2)
        ax.set_yticks(range(len(stages)), [f"{STAGE_NAME[s]} ×{int(next(r['per_chunk'] for r in rs if r['stage'] == s))}"
                                           for s in stages])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.3 * max(sum(r["ms"] * r["per_chunk"] for r in rs if r["stage"] == s) for s in stages))
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{model}: action chunk {total:,.0f} ms", loc="left")
    axes[-1].set_xlabel("time per action chunk (ms)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=S.CLASS_COLOR[c]) for c in S.CLASSES]
    fig.legend(handles, [S.CLASS_LABEL[c].replace(" (vision)", "") for c in S.CLASSES], ncol=5,
               loc="lower center", bbox_to_anchor=(0.5, -0.04), fontsize=7.5)
    S.save(fig, "models_classes")


def timeline():
    fig, axes = plt.subplots(len(ALL), 1, figsize=(10, 10), gridspec_kw={"hspace": 2.1})
    for ax, model in zip(axes, ALL):
        meta = {r["stage"]: r for r in rows("analysis_stages.csv") if r["model"] == model}
        ks = S.read(f"p2_workloads/{KEY[model]}/timeline.csv")
        by_stage = defaultdict(list)
        for k in ks:
            by_stage[k["stage"]].append(k)
        groups = []                                                 # (label, [kernel lists]) in execution order
        for st in meta:                                             # stages.json order = execution order
            n = int(meta[st]["per_chunk"])
            if st == "connector":
                continue                                            # drawn with the vision stage
            if st == "vision" and "connector" in by_stage:          # SmolVLA: vision + connector per camera
                groups.append((f"vision + connector ×{n}", [by_stage["vision"] + by_stage["connector"]] * n))
            else:
                groups.append((f"{STAGE_NAME[st]}" + (f" ×{n}" if n > 1 else ""), [by_stage[st]] * n))
        t = 0.0
        segs = defaultdict(list)                                    # class -> [(start, width)]
        marks = []
        for lab, reps in groups:
            start = t
            for kl in reps:
                for k in kl:
                    d = int(k["cycles"]) / 1e6
                    segs[k["class"]].append((t, d))
                    t += d
            marks.append((start, t, lab))
        for cl, sg in segs.items():
            ax.broken_barh(sg, (-0.4, 0.8), facecolors=S.CLASS_COLOR[cl], linewidth=0)
        level = 0
        for a, b, lab in marks:
            ax.axvline(a, color=S.INK, lw=0.8)
            if (b - a) / t > 0.04:
                ax.text((a + b) / 2, 0.55, lab, ha="center", va="bottom", fontsize=7, color=S.INK2)
            else:                                                   # narrow stage: staggered label above the bar
                right = a / t > 0.85
                ax.annotate(lab, (a, 0.45), xytext=(-2 if right else 2, 18 + 11 * (level % 3)),
                            textcoords="offset points", ha="right" if right else "left", va="bottom", fontsize=6,
                            color=S.INK2, arrowprops=dict(arrowstyle="-", color=S.MUTED, lw=0.5))
                level += 1
        ax.set_xlim(0, t)
        ax.set_ylim(-0.45, 0.45)
        ax.set_yticks([])
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{TITLE.get(model, model)}: {t:,.0f} ms", loc="left", pad=44)
    axes[-1].set_xlabel("time (ms)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=S.CLASS_COLOR[c]) for c in S.CLASSES]
    fig.legend(handles, [S.CLASS_LABEL[c].replace(" (vision)", "") for c in S.CLASSES], ncol=5,
               loc="lower center", bbox_to_anchor=(0.5, -0.04), fontsize=7.5)
    S.save(fig, "models_timeline")


def stacked_panels(stages, parts, colors, ref, xlabel, name, title):
    fig, axes = plt.subplots(1, len(ALL), figsize=(21, 2.9), gridspec_kw={"wspace": 0.6})
    for ax, model in zip(axes, ALL):
        rs = [r for r in stages if r["model"] == model]
        xmax = 0
        for i, r in enumerate(rs):
            left = 0
            for (col, _), c in zip(parts, colors):
                v = r[col] / r[ref]
                ax.barh(i, v, left=left, height=0.62, color=c, edgecolor="white", linewidth=0.8)
                left += v
            ax.text(left, i, f" {left:.1f}×", va="center", fontsize=7, color=S.INK2)
            xmax = max(xmax, left)
        ax.axvline(1, color=S.INK, lw=0.8, ls=(0, (3, 2)))
        ax.set_yticks(range(len(rs)), [label(r) for r in rs])
        ax.invert_yaxis()
        ax.set_xlim(0, xmax * 1.22)
        ax.grid(axis="y", visible=False)
        ax.set_title(TITLE.get(model, model), loc="left")
        ax.set_xlabel(xlabel)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    handles.append(plt.Line2D([], [], color=S.INK, lw=0.8, ls=(0, (3, 2))))
    fig.legend(handles, [n for _, n in parts] + [title], ncol=len(parts) + 1, loc="lower center",
               bbox_to_anchor=(0.5, -0.12), fontsize=7.5)
    S.save(fig, name)


def main():
    stages = rows("analysis_stages.csv")
    roofline(stages)
    roofline_main(stages)
    classes(rows("analysis_classes.csv"))
    timeline()
    stacked_panels(stages, TIME, TIME_COLOR, "ideal_ms", "time / roofline ideal", "models_time",
                   "roofline ideal")
    stacked_panels(stages, TRAFFIC, TRAFFIC_COLOR, "compulsory_roofline_mb", "DRAM traffic / compulsory",
                   "models_traffic", "compulsory traffic")


if __name__ == "__main__":
    main()
