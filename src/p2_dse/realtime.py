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
    d <= d_max        a trained limit on the delay, if the model has one (π0.7: 12 steps, 240 ms)
so the latency budget at execution horizon s is min(s, H - s, d_max) * dt, at most floor(H/2) * dt. If the latency
is longer than s dt, RTC's loop simply replans less often (s grows to d): the robot keeps moving but reacts later.
Without asynchronous inference (synchronous: the robot stops while the next chunk is computed) the robot is
stopped for a fraction latency / (s dt + latency) of the time.

System 2 (vision + VLM [+ adapter]) gives the context, System 1 (n denoising steps of the action expert) gives the
chunk. Every released model runs S2 then S1 at each inference (k_trained = 1). The designs studied run S2 once
every k S1 runs, k in K_SWEEP; S1 keeps its own period P1 = s dt and deadline D1 = min(s, H - s, d_max) dt (RoboDual and TIC-VLA have no chunk:
P1 and D1 are given directly), and reuses the latest S2 output in between. For k >= 2 the reuse is a what-if (`reuse` label) for these models:
  one NPU, k = 1         T_S2 + T_S1 <= D1                                          (`one_npu_ok`)
  one NPU, S2 every k    T_S1 <= D1 and T_S2 / (k P1) + T_S1 / P1 <= 1; S1 has priority, S2 uses the idle time
  two NPUs, S2 every k   T_S1 <= D1 on the S1 NPU, T_S2 <= k P1 on the S2 NPU          (`two_npu_ok`)
Two NPUs at k = 1 are not offered. The link between the two NPUs carries `interface_elems`
elements per S2 output, on average interface / (k P1) (`link_mb_s`); it is reported, not a constraint.
Clock: stage times come from the calibrated cost model (src/p2_dse/cost_model.py) at core clock f; compute cycles
are fixed, DRAM time is fixed in seconds (bandwidth in GB/s), so memory-bound stages stop scaling with f. Dynamic
energy per compute cycle is taken proportional to V(f)^2 with an assumed linear DVFS curve (DVFS below).

  python3 src/p2_dse/realtime.py
  -> results/p2_realtime/budgets.csv     per model: dt, H, s, steps, latency budgets
     results/p2_realtime/latency.csv     model x NPU x precision (1 GHz): S2, S1, total latency, feasibility per design and k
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
                "k_trained": 1, "reuse": "what-if, state fresh",
                "reuse_note": "state token refresh not costed: one-token pass through the 16 prefix layers, about 5% of S1",
                # prefix K/V: 32 buffers x 77120 elements (ops_prefix.csv outputs in stages.json minus the hidden state)
                "interface_elems": 2467840,
                "source": "SmolVLA paper: 30 fps, chunk n = 50, async threshold g = 0.7 (new chunk when 35 remain)"},
    "groot": {"name": "GR00T N1.7", "work": "groot", "dt": 1 / 30, "H": 40, "s": 8, "steps": 4, "d_max": None,
              "target": 0.1, "k_trained": 1, "reuse": "what-if, state fresh",
              "reuse_note": "state encoder runs in the S2 adapter stage; moving it to S1 is not costed (small)",
              # adapter backbone tokens read by denoise (ops_adapter.csv B75, 1220608 B / 4); the state features are a fresh S1 input
              "interface_elems": 305152,
              "source": "Isaac-GR00T docs: 30 FPS execution, execution horizon 8 for real-time deployment "
                        "(policy.md, eval_so100.py); recommended inference rate >= 10 Hz (`target`, 100 ms)"},
    "pi05": {"name": "π0.5", "work": "pi05", "dt": 0.02, "H": 50, "s": 25, "steps": 10, "d_max": None,
             "k_trained": 1, "reuse": "what-if, state stale", "reuse_note": "",
             "interface_elems": 2 * 18 * 1 * 968 * 256,       # prefix K/V: 2 x 18 layers x 968 tokens x 256
             "source": "openpi pi05_base: H = 50, 10 denoising steps (sample_actions default); RTC paper (papers/6.1, §4.2): π0.5 at 50 Hz (dt = 20 ms), executes s = 25 actions; 76 ms on an RTX 4090 with 5 steps"},
    # No RTC chunk: S1 is a policy that runs at a fixed rate (P1, D1) and reads the latest S2 output; there is no
    # H, s, steps or d_max. The k trained for is the S2 reuse the authors use.
    "robodual": {"name": "RoboDual", "work": "robodual", "dt": 0.05, "P1": 0.05, "D1": 0.05, "k_trained": 8,
                 "reuse": "trained", "reuse_note": "",
                 # generalist hidden states of the prompt and the generated tokens (stages.json _model.interface_elems)
                 "interface_elems": 131072,          # 32 positions x 4096 (one action: 24 + 1 + 7)
                 "source": "RoboDual §4.4 and Fig. 1 (20 Hz specialist), evaluate_calvin.py (generalist every 8 steps, "
                           "10 DDIM steps, CFG)"},
    "ticvla": {"name": "TIC-VLA", "work": "ticvla", "dt": 0.1, "P1": 0.1, "D1": 0.1, "k_trained": 20,
               "reuse": "trained", "reuse_note": "",
               # values of the last VLM layer's cache over image, text and generated tokens (stages.json _model.interface_elems)
               "interface_elems": 207488,
               "source": "TIC-VLA eval section: policy 10 Hz, VLM 0.5 Hz"},
    # Sensitivity variant of TIC-VLA: the CoT annotation length (130 tokens, configs/p2/models/ticvla.json
    # _generated_source) instead of the 200-token cap, and the K/V taken from the generation pass (no kv_forward stage).
    "ticvla_lean": {"name": "TIC-VLA (130 CoT tokens, no K/V pass)", "work": "ticvla_lean", "dt": 0.1, "P1": 0.1,
                    "D1": 0.1, "k_trained": 20, "reuse": "trained", "reuse_note": "",
                    # stages.json _model.interface_elems: (1421 + 130) positions x 128
                    "interface_elems": 198528,
                    "source": "as TIC-VLA; recorded with --cot-tokens 130 --no-kv-forward"},
    # π0.7 (pi07_min, pi07) was replaced by π0.5 after the second presentation: see git tag p2a.
}
S2_STAGES = ("vision", "connector", "prefix", "adapter")
for _m in MODELS.values():
    if "H" in _m:                                  # RTC models: P1 = s dt, D1 = budget
        _m["P1"] = _m["s"] * _m["dt"]
        _m["D1"] = min(_m["s"], _m["H"] - _m["s"], _m["d_max"] or _m["H"]) * _m["dt"]
K_SWEEP = [1, 2, 4, 8, 16, 24, 32]

# Reference NPUs: one N x N WS array with N vector lanes and 64 KB of scratchpad per lane; LPDDR5(X)-class DRAM.
NPUS = {"edge 64x64, 51 GB/s": (64, 51.2), "mid 128x128, 102 GB/s": (128, 102.4),
        "large 256x256, 205 GB/s": (256, 204.8)}
PRECISION = {"fp32": 4, "bf16": 2}
CLOCKS = [0.25, 0.375, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
DVFS = (0.5, 0.6, 2.0, 1.0)            # assumed linear V(f): 0.6 V at 0.5 GHz ... 1.0 V at 2 GHz


def volt(f):
    f0, v0, f1, v1 = DVFS
    return v0 + (v1 - v0) * (min(max(f, f0), f1) - f0) / (f1 - f0)


def k_values(m):
    """k values evaluated for a model: K_SWEEP plus the k it was trained with."""
    return sorted(set(K_SWEEP) | {m["k_trained"]})


def budget(m, s=None):
    """Latency budget (s) at execution horizon s: min(s, H - s, d_max) controller steps; D1 if there is no chunk."""
    if "H" not in m:
        return m["D1"]
    s = m["s"] if s is None else s
    d = min(s, m["H"] - s, m["d_max"] or m["H"])
    return d * m["dt"]


def s1_period(m):
    """Period P1 (s) at which S1 must deliver a chunk; recomputed from s for RTC models (dse overrides s)."""
    return m["s"] * m["dt"] if "H" in m else m["P1"]


def s1_deadline(m):
    """Deadline D1 (s) of S1 after its start; recomputed from s for RTC models."""
    return budget(m) if "H" in m else m["D1"]


def one_npu_ok(m, t2, t1, k):
    """One NPU: k = 1 runs S2 then S1 in the deadline; k >= 2 gives S1 priority and S2 the idle time."""
    p1, d1 = s1_period(m), s1_deadline(m)
    if k == 1:
        return t2 + t1 <= d1
    return t1 <= d1 and t2 / (k * p1) + t1 / p1 <= 1


def two_npu_ok(m, t2, t1, k):
    """Two NPUs, S2 every k S1 runs (k >= 2): S1 meets its deadline, S2 meets k periods. Not offered at k = 1."""
    if k == 1:
        return False
    return t1 <= s1_deadline(m) and t2 <= k * s1_period(m)


def link_mb_s(m, k, elem_bytes):
    """Average S2 -> S1 traffic (MB/s): interface_elems per S2 output, one output every k S1 periods."""
    return m["interface_elems"] * elem_bytes / (k * s1_period(m)) / 1e6


def best_budget(m):
    if "H" not in m:
        return m["D1"]
    return max(budget(m, s) for s in range(1, m["H"]))


def min_horizon(m, latency):
    """Smallest execution horizon s (most reactive) that tolerates `latency`, or None (also without an RTC chunk)."""
    if "H" not in m:
        return None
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


@lru_cache(maxsize=None)
def stage_systems(key):
    """{stage: "S2" or "S1"}: the `system` field of stages.json; SmolVLA's file has none, so S2_STAGES decides."""
    meta = json.load(open(WORK / MODELS[key]["work"] / "stages.json"))
    return {s: v.get("system") or ("S2" if s in S2_STAGES else "S1") for s, v in meta.items() if not s.startswith("_")}


def system_times(key, lanes, bw, eb, f, prm):
    """(T_S2, T_S1) in seconds: every stage instance of System 2 (one S2 pass, including decode and kv_forward where
    a model has them), and of System 1 (one S1 run: all denoising steps for the RTC models, the encoder and policy
    stages for RoboDual and TIC-VLA). Each stage is multiplied by its
    recorded multiplier; for the RTC models the denoising multiplier is `steps`."""
    hw = CM.Hardware(lanes, 64 << 10, bw, f, eb, preload_free=False)
    syst = stage_systems(key)
    t = {"S2": 0.0, "S1": 0.0}
    for st, (ks, mult) in stage_kernels(key).items():
        assert st != "denoise" or mult == MODELS[key]["steps"], "denoise multiplier must equal steps"
        t[syst[st]] += mult * CM.stage_cost(ks, hw, prm)["cycles"] / (f * 1e9)
    return t["S2"], t["S1"]


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    prm = CM.load_params()
    write("budgets.csv", [{"model": m["name"], "dt_ms": round(1e3 * m["dt"], 2), "H": m.get("H", ""),
                           "s": m.get("s", ""), "steps": m.get("steps", ""), "d_max": m.get("d_max") or "",
                           "budget_ms": round(1e3 * budget(m), 1),
                           "best_budget_ms": round(1e3 * best_budget(m), 1),
                           "replan_hz": round(1 / s1_period(m), 1),
                           "target_ms": round(1e3 * m["target"]) if m.get("target") else "",
                           "P1_ms": round(1e3 * s1_period(m), 1), "D1_ms": round(1e3 * s1_deadline(m), 1),
                           "k_trained": m["k_trained"], "reuse": m["reuse"],
                           "reuse_note": m["reuse_note"],
                           "interface_mb_bf16": round(2 * m["interface_elems"] / 1e6, 2), "source": m["source"]}
                          for m in MODELS.values()])
    lat, clk = [], []
    for key, m in MODELS.items():
        for npu, (lanes, bw) in NPUS.items():
            for prec, eb in PRECISION.items():
                for f in CLOCKS:
                    t2, s1 = system_times(key, lanes, bw, eb, f, prm)
                    clk.append({"model": m["name"], "npu": npu, "precision": prec, "clock_ghz": f,
                                "s2_ms": round(1e3 * t2, 2), "s1_ms": round(1e3 * s1, 2)})
                    if f != 1.0:
                        continue
                    delta = t2 + s1
                    s_min = min_horizon(m, delta)
                    lat.append({"model": m["name"], "npu": npu, "precision": prec, "s2_ms": round(1e3 * t2, 1),
                                "s1_ms": round(1e3 * s1, 1), "latency_ms": round(1e3 * delta, 1),
                                "budget_ms": round(1e3 * budget(m), 1), "meets_budget": delta <= budget(m),
                                "speedup_needed": round(delta / budget(m), 2),
                                "min_s": s_min or "",
                                "sync_frozen_pct": round(100 * delta / (s1_period(m) + delta), 1),
                                **{f"ok_one_npu_k{k}": one_npu_ok(m, t2, s1, k) for k in K_SWEEP[1:]},
                                **{f"ok_two_npu_k{k}": two_npu_ok(m, t2, s1, k) for k in K_SWEEP[1:]},
                                "link_mb_s_k8": round(link_mb_s(m, 8, 2), 2)})
    write("latency.csv", lat)
    write("clock.csv", clk)

    print("budgets (nominal s | best s = H/2):")
    for m in MODELS.values():
        shape = (f"H {m['H']}  s {m['s']:2d}  steps {m['steps']:2d}" if "H" in m
                 else f"P1 {1e3 * m['P1']:g} ms, no chunk")
        print(f"  {m['name']:17s} dt {1e3 * m['dt']:5.1f} ms  {shape}  "
              f"budget {1e3 * budget(m):6.1f} ms | {1e3 * best_budget(m):6.1f} ms")
    print(f"\n{'model':17s} {'NPU':24s} {'prec':4s} {'S2 ms':>8s} {'S1 ms':>7s} {'lat ms':>8s} {'budget':>7s} "
          f"{'x needed':>8s} {'min s':>5s} {'1 NPU k8':>8s} {'2 NPU k8':>8s} {'sync stopped':>12s}")
    for r in lat:
        print(f"{r['model']:17s} {r['npu']:24s} {r['precision']:4s} {r['s2_ms']:8.1f} {r['s1_ms']:7.1f} "
              f"{r['latency_ms']:8.1f} {r['budget_ms']:7.1f} {r['speedup_needed']:8.2f} {str(r['min_s']):>5s} "
              f"{str(r['ok_one_npu_k8']):>8s} {str(r['ok_two_npu_k8']):>8s} {r['sync_frozen_pct']:11.0f}%")


if __name__ == "__main__":
    main()
