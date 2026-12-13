#!/usr/bin/env python3
"""Figures of the part-4 feasibility memo from results/p4_ideas/ (host matplotlib) -> figures/plots/p4/:
  ideas_fault_rates      critical rate per flip for each fault site and stage, at the noise floor and at the fixed
                         threshold, with 95% intervals (fault_rates.csv)
  ideas_fault_bits       critical rate per flip against the flipped bit, transient faults pooled over stages
                         (fault_bits.csv)
  ideas_vulnerability    critical chunks per upset per bit-second for S2, S1 and the KV cache on chip, and the
                         DRAM KV cache per control period, against k (vulnerability.csv)
  ideas_static_fraction  share of static tokens against the time between frames for each model's layout, at the
                         threshold 16, on the action-test frames, with each model's real gap (reuse_layout_fractions.csv,
                         reuse_saving.csv)
  ideas_reuse            action change of token reuse divided by the noise floor, against the gap (reuse_actions.csv)
  ideas_fresher          time and energy token reuse saves per encoder use, and the k System 2 can afford with
                         reuse at the same cost (reuse_saving.csv, fresher_s2.csv)
A figure whose input file does not exist is skipped with a message.
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p1_profiling" / "plots"))
import style as S  # noqa: E402

S.OUT = S.REPO / "figures" / "plots" / "p4"
D = S.RESULTS / "p4_ideas"
BLUE, ORANGE, GREEN, YELLOW, GREY, PINK = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8984", "#e87ba4"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11})
STAGES = ["vision", "prefix"] + [f"expert_{j}" for j in range(1, 11)]
LAYOUT = {"smolvla": ("SmolVLA", BLUE), "groot": ("GR00T N1.7", ORANGE), "pi05": ("π0.5", GREEN),
          "robodual_gen": ("RoboDual generalist", YELLOW), "robodual_spec": ("RoboDual specialist", PINK),
          "ticvla": ("TIC-VLA", GREY)}
USE_LABEL = {"smolvla": "SmolVLA", "groot": "GR00T N1.7", "pi05": "π0.5", "robodual_gen": "RoboDual\ngeneralist",
             "ticvla": "TIC-VLA\n(CoT, 2 s)", "ticvla_policy_encode": "TIC-VLA\npolicy encoder",
             "robodual_spec": "RoboDual\nspecialist"}


def rd(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def save(fig, name, out=None):
    out = Path(out or S.OUT)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def fig_fault_rates(rates, out=None):
    tr = {(r["site"], r["stage"]): r for r in rates if r["mode"] == "transient"}
    sites = [("weight", "int8 weights"), ("acc", "int32 GEMM outputs"), ("kv", "KV cache read by the expert")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    x = np.arange(len(STAGES))
    for ax, (site, title) in zip(axes, sites):
        for off, (col, lo, hi, lab, c) in zip((-0.2, 0.2), (("rate", "ci_lo", "ci_hi", "above the noise floor", BLUE),
                                                           ("rate_fixed", "ci_fixed_lo", "ci_fixed_hi",
                                                            "above 5% of the action range", ORANGE))):
            v, el, eh, xs = [], [], [], []
            for i, st in enumerate(STAGES):
                r = tr.get((site, st))
                if r is None:
                    continue
                p = 100 * float(r[col])
                xs.append(i + off)
                v.append(p)
                el.append(p - 100 * float(r[lo]))
                eh.append(100 * float(r[hi]) - p)
            ax.bar(xs, v, 0.4, color=c, label=lab, yerr=[el, eh], capsize=2, error_kw={"lw": 0.8})
        ax.axvspan(-0.5, 1.5, color=GREY, alpha=0.12, lw=0)
        ax.text(0.5, 0.98, "System 2", transform=ax.get_xaxis_transform(), ha="center", va="top", color=GREY,
                fontsize=9)
        ax.text(6.5, 0.98, "System 1 (denoising steps 1-10)", transform=ax.get_xaxis_transform(), ha="center",
                va="top", color=GREY, fontsize=9)
        ax.set_xticks(x, ["vision", "prefix"] + [str(j) for j in range(1, 11)])
        ax.set_xlim(-0.5, len(STAGES) - 0.5)
        ax.set_title(title)
    axes[0].set_ylabel("critical flips (%)")
    top = max(100 * float(r[c]) for r in tr.values() for c in ("ci_hi", "ci_fixed_hi"))
    axes[0].set_ylim(0, 1.2 * top)
    axes[0].legend(loc="upper right", bbox_to_anchor=(1.0, 0.9), frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, "ideas_fault_rates", out)


def fig_fault_bits(rows, out=None):
    tr = [r for r in rows if r["mode"] == "transient"]
    sites = [("weight", "int8 weights (bit 7 = sign)"), ("acc", "int32 GEMM outputs (bit 31 = sign)"),
             ("kv", "bf16 KV cache (14-7 exponent, 15 sign)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0), sharey=True,
                             gridspec_kw={"width_ratios": [8, 32, 16]})
    for ax, (site, title) in zip(axes, sites):
        rs = sorted((r for r in tr if r["site"] == site), key=lambda r: int(r["bit"]))
        b = np.array([int(r["bit"]) for r in rs])
        for off, col, lab, c in ((-0.2, "rate", "above the noise floor", BLUE),
                                 (0.2, "rate_fixed", "above 5% of the action range", ORANGE)):
            ax.bar(b + off, [100 * float(r[col]) for r in rs], 0.4, color=c, label=lab)
        if site == "kv":
            ax.axvspan(6.5, 14.5, color=GREY, alpha=0.12, lw=0)
        ax.set_xticks(b[::2] if len(b) > 16 else b)
        ax.set_xlim(b.min() - 0.6, b.max() + 0.6)
        ax.set_xlabel("flipped bit")
        ax.set_title(title)
    axes[0].set_ylabel("critical flips (%)")
    axes[2].legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, "ideas_fault_bits", out)


def fig_vulnerability(vuln, out=None):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
    groups = [("S2", "System 2 (vision + prefix)", BLUE, "o"), ("S1", "System 1 (action expert)", ORANGE, "s"),
              ("KV", "KV cache tile", GREEN, "^")]
    one = [r for r in vuln if r["design"].startswith("one NPU")]
    for ax, thr, title in ((axes[0], "floor", "on chip, noise floor"), (axes[1], "fixed", "on chip, 5% of range")):
        for g, lab, c, mk in groups:
            rs = sorted((r for r in one if r["domain"] == "onchip" and r["threshold"] == thr and r["system"] == g),
                        key=lambda r: int(r["k"]))
            if not rs:
                continue
            k = [int(r["k"]) for r in rs]
            v = [float(r["V_per_bit_s"]) for r in rs]
            hi = [float(r["V_hi"]) / float(r["bit_s"]) for r in rs]
            lo = [float(r["V_lo"]) / float(r["bit_s"]) for r in rs]
            pos = [i for i, x in enumerate(v) if x > 0]
            zero = [i for i, x in enumerate(v) if x <= 0]
            if pos:
                ax.errorbar([k[i] for i in pos], [v[i] for i in pos],
                            yerr=[[v[i] - lo[i] for i in pos], [hi[i] - v[i] for i in pos]], color=c, marker=mk,
                            label=lab, capsize=2, lw=1.2)
            if zero:
                ax.scatter([k[i] for i in zero], [hi[i] for i in zero], marker="v", color=c,
                           label=f"{lab}: none critical (upper bound)" if not pos else None)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("k (System-1 runs per System-2 run)")
        ax.set_title(title)
    axes[0].set_ylabel("critical chunks per upset\n(upset uniform over the live bit-seconds)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    ax = axes[2]
    series = [("onchip", g, lab, c, mk) for g, lab, c, mk in groups] + [("dram", "KV", "KV cache in DRAM", GREY, "D")]
    for dom, g, lab, c, mk in series:
        for thr, ls in (("floor", "-"), ("fixed", "--")):
            rs = sorted((r for r in one if r["domain"] == dom and r["threshold"] == thr and r["system"] == g
                         and float(r["V"]) > 0), key=lambda r: int(r["k"]))
            if rs:
                ax.plot([int(r["k"]) for r in rs], [float(r["V"]) for r in rs], marker=mk, color=c, ls=ls, ms=4,
                        label=lab if thr == "fixed" else None)
    ax.plot([], [], color="black", ls="-", label="noise floor")
    ax.plot([], [], color="black", ls="--", label="5% of range")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("k (System-1 runs per System-2 run)")
    ax.set_ylabel("critical chunks per control period\nper unit upset rate (1 / bit / s)")
    ax.set_title("exposure per control period (V)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    save(fig, "ideas_vulnerability", out)


def fig_static_fraction(out=None):
    rows = [r for r in rd(D / "reuse_layout_fractions.csv") if r["threshold"] == "16"]
    real = {r["use"]: float(r["gap_s"]) for r in rd(D / "reuse_saving.csv")}
    gap_of = {"smolvla": real.get("smolvla"), "groot": real.get("groot"), "pi05": real.get("pi05"),
              "robodual_gen": real.get("robodual_gen"), "robodual_spec": real.get("robodual_spec"),
              "ticvla": real.get("ticvla_policy_encode")}
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for lay, (lab, c) in LAYOUT.items():
        rs = sorted((r for r in rows if r["layout"] == lay), key=lambda r: float(r["gap_s"]))
        if not rs:
            continue
        g = [float(r["gap_s"]) for r in rs]
        f = [100 * float(r["frac_tokens"]) for r in rs]
        ls = {"robodual_gen": "--", "robodual_spec": ":"}.get(lay, "-")      # same 224-pixel layout as π0.5
        ax.plot(g, f, color=c, marker="o", ms=3, ls=ls, label=lab)
        if gap_of.get(lay):
            ax.scatter([gap_of[lay]], [100 * np.interp(math.log(gap_of[lay]), np.log(g), np.array(f) / 100)],
                       s=70, facecolor="white", edgecolor=c, zorder=5, lw=1.5)
    ax.set_xscale("log")
    ax.set_xlabel("time between the two frames (s)")
    ax.set_ylabel("static tokens (%)")
    ax.set_ylim(0, 100)
    ax.set_title("static tokens, threshold 16 (open circle: the model's real gap)")
    ax.text(0.98, 0.55, "π0.5 and RoboDual share one layout:\ntheir curves coincide", transform=ax.transAxes,
            ha="right", fontsize=8, color=GREY)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, "ideas_static_fraction", out)


def fig_reuse(out=None):
    rows = rd(D / "reuse_actions.csv")
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    thr = sorted({int(r["threshold"]) for r in rows})
    colors = dict(zip(thr, [BLUE, GREEN, ORANGE, PINK]))
    gaps = sorted({float(r["gap_s"]) for r in rows})
    for i, t in enumerate(thr):
        rs = [r for r in rows if int(r["threshold"]) == t]
        x = [float(r["gap_s"]) * (1 + 0.06 * (i - 1.5)) for r in rs]
        y = [float(r["dist_reuse"]) / float(r["floor"]) for r in rs]
        ax.scatter(x, y, s=12, color=colors[t], alpha=0.6)
        means = [np.mean([float(r["dist_reuse"]) / float(r["floor"]) for r in rs if float(r["gap_s"]) == g])
                 for g in gaps]
        ax.plot([g * (1 + 0.06 * (i - 1.5)) for g in gaps], means, color=colors[t], label=f"threshold {t}")
    ax.axhline(1.0, color="black", lw=1, ls="--")
    ax.text(gaps[0], 1.03, "noise floor", va="bottom", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("time between the reused frame and the current one (s)")
    ax.set_ylabel("action change / noise floor")
    ax.set_title("SmolVLA: action change with static tokens reused\n(dots: frame pairs, lines: mean)")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    save(fig, "ideas_reuse", out)


def fig_fresher(out=None):
    sav = rd(D / "reuse_saving.csv")
    fre = rd(D / "fresher_s2.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    x = np.arange(len(sav))
    t = [100 * float(r["t_saved"]) for r in sav]
    e = [100 * float(r["e_saved"]) for r in sav]
    ax.bar(x - 0.2, t, 0.4, color=BLUE, label="time saved")
    ax.bar(x + 0.2, e, 0.4, color=ORANGE, label="energy saved")
    for i, r in enumerate(sav):
        if r["go"] != "True":
            ax.text(i, max(t[i], e[i]) + 2, "fails", ha="center", fontsize=9, color=GREY)
    ax.axhline(15, color="black", lw=1, ls="--")
    ax.text(4, 16.5, "15% (go rule)", ha="center", fontsize=9)
    ax.set_xticks(x, [USE_LABEL.get(r["use"], r["use"]) for r in sav], fontsize=9)
    ax.set_ylabel("saved by token reuse (%)")
    ax.set_title("saving of the encoder's system on the part-3b design, at the real gap")
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    by = defaultdict(list)
    for r in fre:
        by[r["use"]].append((int(r["k"]), int(r["k_prime"])))
    for use, pts in by.items():
        pts.sort()
        lab = USE_LABEL.get(use, use).replace("\n", " ")
        c = LAYOUT.get(use, (None, GREY))[1]
        ax.plot([p[0] for p in pts], [p[1] / p[0] for p in pts], marker="o", color=c, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("k without reuse")
    ax.set_ylabel("k with reuse / k without")
    ax.set_title("System 2 every k' runs at the same cost (lower = fresher)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, "ideas_fresher", out)


def main():
    for name, fn, need in (("ideas_fault_rates", lambda: fig_fault_rates(rd(D / "fault_rates.csv")), "fault_rates.csv"),
                           ("ideas_fault_bits", lambda: fig_fault_bits(rd(D / "fault_bits.csv")), "fault_bits.csv"),
                           ("ideas_vulnerability", lambda: fig_vulnerability(rd(D / "vulnerability.csv")),
                            "vulnerability.csv"),
                           ("ideas_static_fraction", fig_static_fraction, "reuse_layout_fractions.csv"),
                           ("ideas_reuse", fig_reuse, "reuse_actions.csv"),
                           ("ideas_fresher", fig_fresher, "fresher_s2.csv")):
        if not (D / need).exists():
            print(f"skipped {name}: {need} missing")
            continue
        fn()
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
