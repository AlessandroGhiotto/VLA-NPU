#!/usr/bin/env python3
"""Phase C figures from results/p2_realtime/*.csv (src/p2_dse/realtime.py), host matplotlib -> figures/plots/p2/:
  realtime_latency  S2 + S1 latency of one inference per reference NPU and precision (1 GHz), vs the budget
  realtime_clock    S2, S1 and total latency vs core clock on the mid and large NPUs (bf16), vs the budget
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p1_profiling" / "plots"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import realtime as RT  # noqa: E402
import style as S  # noqa: E402

S.OUT = S.REPO / "figures" / "plots" / "p2"
S2C, S1C = S.STAGE_COLOR["vision"], S.STAGE_COLOR["denoise"]
NAMES = [m["name"] for m in RT.MODELS.values()]


def read(name):
    return [{k: S._num(v) for k, v in r.items()} for r in S.read(f"p2_realtime/{name}")]


def latency():
    rows = read("latency.csv")
    fig, axes = plt.subplots(1, len(RT.MODELS), figsize=(16, 3.3), gridspec_kw={"wspace": 0.85})
    for ax, (key, m) in zip(axes, RT.MODELS.items()):
        rs = [r for r in rows if r["model"] == m["name"]]
        for i, r in enumerate(rs):
            ax.barh(i, r["s2_ms"], height=0.62, color=S2C, edgecolor="white", linewidth=0.8)
            ax.barh(i, r["s1_ms"], left=r["s2_ms"], height=0.62, color=S1C, edgecolor="white", linewidth=0.8)
            ax.text(r["latency_ms"] * 1.18, i, f"{r['latency_ms']:,.0f}", va="center", fontsize=7, color=S.INK2)
        b = RT.budget(m) * 1e3
        ax.axvline(b, color=S.INK, lw=1, ls=(0, (3, 2)))
        ax.text(b, len(rs) - 0.45, f" budget {b:.0f} ms", fontsize=7, color=S.INK, va="bottom")
        ax.set_xscale("log")
        ax.set_xlim(10, 8 * max(r["latency_ms"] for r in rs))
        ax.set_yticks(range(len(rs)), [f"{r['npu'].split(',')[0]}, {r['precision']}" for r in rs])
        ax.set_ylim(len(rs) - 0.1, -0.6)
        ax.grid(axis="y", visible=False)
        sub = (f"{1e3 * m['dt']:.0f} ms steps, s = {m['s']} of {m['H']}" if "H" in m
               else f"no chunk, policy period {1e3 * m['P1']:g} ms")
        ax.set_title(f"{m['name']}\n{sub}", loc="left", pad=14, fontsize=8.5)
        ax.set_xlabel("latency of one inference (ms, log)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (S2C, S1C)]
    handles.append(plt.Line2D([], [], color=S.INK, lw=1, ls=(0, (3, 2))))
    fig.legend(handles, ["System 2 (vision + VLM)", "System 1 (all denoising steps)",
                         "S1 deadline (RTC models: min(s, H−s, d_max)·Δt)"], ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.12), fontsize=7.5)
    S.save(fig, "realtime_latency")


def clock():
    rows = read("clock.csv")
    fig, axes = plt.subplots(1, len(RT.MODELS), figsize=(16, 3.2), gridspec_kw={"wspace": 0.3})
    for ax, (key, m) in zip(axes, RT.MODELS.items()):
        for npu, ls in (("mid 128x128, 102 GB/s", (0, (4, 2))), ("large 256x256, 205 GB/s", "-")):
            rs = [r for r in rows if r["model"] == m["name"] and r["npu"] == npu and r["precision"] == "bf16"]
            f = [r["clock_ghz"] for r in rs]
            ax.plot(f, [r["s2_ms"] for r in rs], color=S2C, ls=ls, marker="o", ms=3)
            ax.plot(f, [r["s1_ms"] for r in rs], color=S1C, ls=ls, marker="o", ms=3)
            ax.plot(f, [r["s2_ms"] + r["s1_ms"] for r in rs], color=S.INK, ls=ls, lw=1)
        ax.axhline(RT.budget(m) * 1e3, color=S.INK, lw=1, ls=(0, (1, 2)))
        ax.set_yscale("log")
        for axis in (ax.yaxis,):
            axis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}" if str(v)[0] in "25" else ""))
        ax.tick_params(axis="y", which="minor", labelsize=7)
        ax.set_xlabel("core clock (GHz)")
        ax.set_title(m["name"], loc="left")
    axes[0].set_ylabel("latency (ms, log)")
    handles = [plt.Line2D([], [], color=S2C), plt.Line2D([], [], color=S1C), plt.Line2D([], [], color=S.INK, lw=1),
               plt.Line2D([], [], color=S.MUTED, ls=(0, (4, 2))), plt.Line2D([], [], color=S.MUTED),
               plt.Line2D([], [], color=S.INK, lw=1, ls=(0, (1, 2)))]
    fig.legend(handles, ["System 2", "System 1 (all steps)", "total", "128×128, 102 GB/s", "256×256, 205 GB/s",
                         "RTC budget"], ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.1), fontsize=7.5)
    fig.suptitle("bf16; DRAM bandwidth fixed in GB/s, so memory-bound latency stops falling with the clock",
                 fontsize=8.5, color=S.INK2, y=1.0)
    S.save(fig, "realtime_clock")


if __name__ == "__main__":
    latency()
    clock()
