#!/usr/bin/env python3
"""Real-time model of the VLAs (phase C): latency budgets, feasibility, and the clock of each system.

Timing model (Real-Time Chunking, papers/6.1, §2-3): the controller runs at period dt and consumes one action per
step; a chunk has H actions, of which s (the execution horizon) are executed before the next chunk takes over.
With asynchronous inference the next chunk is computed while the current one executes. Its inference delay is
d = ceil(latency / dt) controller steps, counted from the observation to the moment the chunk is available (the
paper floors δ/Δt, ignoring sub-step timing; we round up to be safe). RTC freezes the first d actions of the new
chunk (they are executed before it arrives) and requires
    d <= H - s        the new chunk arrives before the current one runs out
    d <= s            the previous inference has ended when the next one starts (one inference at a time)
    d <= d_max        π0.7 was trained with simulated delays up to 12 steps (240 ms)
so the latency budget at execution horizon s is min(s, H - s, d_max) * dt, at most floor(H/2) * dt. If the latency
is longer than s dt, RTC's loop simply replans less often (s grows to d): the robot keeps moving but reacts later.
Without asynchronous inference (synchronous: the robot stops while the next chunk is computed) the robot is
stopped for a fraction latency / (s dt + latency) of the time.

System 2 (vision + VLM [+ adapter]) gives the context, System 1 (n denoising steps of the action expert) gives the
chunk. Every released model runs S2 then S1 at each inference, so the delay is T_S2 + T_S1. Three ways to run them:
  sequential  one NPU, S2 then S1:                T_S2 + T_S1 <= min(s, H - s, d_max) dt        (`budget`)
  pipelined   two engines; the S2 engine starts on the next observation while the S1 engine denoises. The delay
              is still T_S2 + T_S1, but "one inference at a time" now holds per engine:
              T_S2 <= s dt, T_S1 <= s dt, T_S2 + T_S1 <= min(H - s, d_max) dt                   (`pipeline_ok`)
  dual-rate   S2 refreshed every P2 > s dt, S1 replans every s dt from the latest S2 output, so only T_S1 counts
              as delay. No released model works like this: S1 would need its own fresh observation (GR00T's
              expert gets the robot state directly, SmolVLA and π0.7 get it through the VLM). It is evaluated in
              dse.py as a what-if for models trained that way (e.g. Figure's Helix).
Clock: stage times come from the calibrated cost model (src/p2_dse/cost_model.py) at core clock f; compute cycles
are fixed, DRAM time is fixed in seconds (bandwidth in GB/s), so memory-bound stages stop scaling with f. Dynamic
energy per compute cycle is taken proportional to V(f)^2 with an assumed linear DVFS curve (DVFS below).

  python3 src/p2_dse/realtime.py
  -> results/p2_realtime/budgets.csv     per model: dt, H, s, steps, latency budgets
     results/p2_realtime/latency.csv     model x NPU x precision (1 GHz): S2, S1, total latency, feasibility
     results/p2_realtime/clock.csv       model x NPU x precision x clock: S2 and S1 latency
"""
import csv
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(REPO / "src" / "common")]
import cost_model as CM  # noqa: E402
import kernels as KM  # noqa: E402

WORK = REPO / "results" / "p2_workloads"
OUT = REPO / "results" / "p2_realtime"

# Control parameters from the papers and the vendors' documentation. `work`: recorded workload (results/p2_workloads).
MODELS = {
    "smolvla": {"name": "SmolVLA", "work": "smolvla", "dt": 1 / 30, "H": 50, "s": 15, "steps": 10, "d_max": None,
                "source": "SmolVLA paper: 30 fps, chunk n = 50, async threshold g = 0.7 (new chunk when 35 remain)"},
    "groot": {"name": "GR00T N1.7", "work": "groot", "dt": 1 / 30, "H": 40, "s": 8, "steps": 4, "d_max": None,
              "target": 0.1,
              "source": "Isaac-GR00T docs: 30 FPS execution, execution horizon 8 for real-time deployment "
                        "(policy.md, eval_so100.py); recommended inference rate >= 10 Hz (`target`, 100 ms)"},
    "pi07_min": {"name": "π0.7 minimal", "work": "pi07_min", "dt": 0.02, "H": 50, "s": 15, "steps": 5, "d_max": 12,
                 "source": "π0.7 paper: 50 Hz, executes 15-25 of 50 actions, RTC trained with delays up to 12 "
                           "steps; 3 cameras, no history, no subgoal images (38 ms on an H100)"},
    "pi07": {"name": "π0.7 full context", "work": "pi07", "dt": 0.02, "H": 50, "s": 15, "steps": 5, "d_max": 12,
             "source": "as above with 6 frames per camera and 3 subgoal images (127 ms worst case on an H100)"},
}
S2_STAGES = ("vision", "connector", "prefix", "adapter")

# Reference NPUs: one N x N WS array with N vector lanes and 64 KB of scratchpad per lane; LPDDR5(X)-class DRAM.
NPUS = {"edge 64x64, 51 GB/s": (64, 51.2), "mid 128x128, 102 GB/s": (128, 102.4),
        "large 256x256, 205 GB/s": (256, 204.8)}
PRECISION = {"fp32": 4, "bf16": 2}
CLOCKS = [0.25, 0.375, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
DVFS = (0.5, 0.6, 2.0, 1.0)            # assumed linear V(f): 0.6 V at 0.5 GHz ... 1.0 V at 2 GHz


def volt(f):
    f0, v0, f1, v1 = DVFS
    return v0 + (v1 - v0) * (min(max(f, f0), f1) - f0) / (f1 - f0)


def budget(m, s=None):
    """Latency budget (s) at execution horizon s: min(s, H - s, d_max) controller steps."""
    s = m["s"] if s is None else s
    d = min(s, m["H"] - s, m["d_max"] or m["H"])
    return d * m["dt"]


def pipeline_ok(m, t2, t1):
    """Two engines in a pipeline: each fits the replan period, the total delay fits the chunk and d_max."""
    replan = m["s"] * m["dt"]
    return t2 <= replan and t1 <= replan and t2 + t1 <= min(m["H"] - m["s"], m["d_max"] or m["H"]) * m["dt"]


def best_budget(m):
    return max(budget(m, s) for s in range(1, m["H"]))


def min_horizon(m, latency):
    """Smallest execution horizon s (most reactive) that tolerates `latency`, or None."""
    d = math.ceil(latency / m["dt"] - 1e-9)
    if m["d_max"] and d > m["d_max"]:
        return None
    return d if d <= m["H"] - d else None


@lru_cache(maxsize=None)
def stage_kernels(key):
    work = WORK / MODELS[key]["work"]
    meta = {s: v for s, v in json.load(open(work / "stages.json")).items() if not s.startswith("_")}
    return {s: (KM.group(KM.load_ops(work / f"ops_{s}.csv"), v["outputs"]), v["multiplier"])
            for s, v in meta.items()}


def system_times(key, lanes, bw, eb, f, prm):
    """(T_S2, T_step) in seconds: one System-2 pass (all its stage instances) and one denoising step."""
    hw = CM.Hardware(lanes, 64 << 10, bw, f, eb, preload_free=False)
    t2, step = 0.0, 0.0
    for st, (ks, mult) in stage_kernels(key).items():
        t = CM.stage_cost(ks, hw, prm)["cycles"] / (f * 1e9)
        if st in S2_STAGES:
            t2 += mult * t
        else:
            step = t
    return t2, step


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    prm = CM.load_params()
    write("budgets.csv", [{"model": m["name"], "dt_ms": round(1e3 * m["dt"], 2), "H": m["H"], "s": m["s"],
                           "steps": m["steps"], "d_max": m["d_max"] or "", "budget_ms": round(1e3 * budget(m), 1),
                           "best_budget_ms": round(1e3 * best_budget(m), 1),
                           "replan_hz": round(1 / (m["s"] * m["dt"]), 1),
                           "target_ms": round(1e3 * m["target"]) if m.get("target") else "", "source": m["source"]}
                          for m in MODELS.values()])
    lat, clk = [], []
    for key, m in MODELS.items():
        for npu, (lanes, bw) in NPUS.items():
            for prec, eb in PRECISION.items():
                for f in CLOCKS:
                    t2, step = system_times(key, lanes, bw, eb, f, prm)
                    clk.append({"model": m["name"], "npu": npu, "precision": prec, "clock_ghz": f,
                                "s2_ms": round(1e3 * t2, 2), "s1_ms": round(1e3 * m["steps"] * step, 2)})
                    if f != 1.0:
                        continue
                    delta = t2 + m["steps"] * step
                    s_min = min_horizon(m, delta)
                    s1 = m["steps"] * step
                    lat.append({"model": m["name"], "npu": npu, "precision": prec, "s2_ms": round(1e3 * t2, 1),
                                "s1_ms": round(1e3 * s1, 1), "latency_ms": round(1e3 * delta, 1),
                                "budget_ms": round(1e3 * budget(m), 1), "meets_budget": delta <= budget(m),
                                "speedup_needed": round(delta / budget(m), 2),
                                "pipelined_ok": pipeline_ok(m, t2, s1), "min_s": s_min or "",
                                "sync_frozen_pct": round(100 * delta / (m["s"] * m["dt"] + delta), 1)})
    write("latency.csv", lat)
    write("clock.csv", clk)

    print("budgets (nominal s | best s = H/2):")
    for m in MODELS.values():
        print(f"  {m['name']:17s} dt {1e3 * m['dt']:5.1f} ms  H {m['H']}  s {m['s']:2d}  steps {m['steps']:2d}  "
              f"budget {1e3 * budget(m):6.1f} ms | {1e3 * best_budget(m):6.1f} ms")
    print(f"\n{'model':17s} {'NPU':24s} {'prec':4s} {'S2 ms':>8s} {'S1 ms':>7s} {'lat ms':>8s} {'budget':>7s} "
          f"{'x needed':>8s} {'min s':>5s} {'pipelined':>9s} {'sync stopped':>12s}")
    for r in lat:
        print(f"{r['model']:17s} {r['npu']:24s} {r['precision']:4s} {r['s2_ms']:8.1f} {r['s1_ms']:7.1f} "
              f"{r['latency_ms']:8.1f} {r['budget_ms']:7.1f} {r['speedup_needed']:8.2f} {str(r['min_s']):>5s} "
              f"{str(r['pipelined_ok']):>9s} {r['sync_frozen_pct']:11.0f}%")


if __name__ == "__main__":
    main()
