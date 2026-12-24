#!/usr/bin/env python3
"""Design-space exploration of edge NPUs for the three VLAs (phase D), on the calibrated cost model (host).

Knobs (one weight-stationary N x N array with N vector lanes, as in PyTorchSim):
  array N            32 ... 512                 PEs = N^2
  scratchpad         32 ... 256 KB per lane     SRAM = N x that
  DRAM bandwidth     12.8 ... 409.6 GB/s        LPDDR5-class channels of 12.8 GB/s
  precision          fp32 / bf16 / int8         bytes per element (weights and activations), PE energy and area
  core clock         0.5 ... 1.5 GHz            compute time and dynamic energy (V(f)^2, realtime.DVFS)
  tiling             PyTorchSim's heuristic / traffic-minimising (src/common/mapping.py)
Weight preload is physical (max(T, R) per fold). Compute cycles and DRAM bytes of every kernel depend only on
(N, scratchpad, precision, tiling), so each kernel is costed once per such point and the bandwidth x clock grid is
evaluated in closed form: time = sum_k max(compute_k / f, bytes_k / (eta_k BW)) + lat / f.

Energy and area (configs/p2/energy.json, stated assumptions; ENERGY_PARAMS names another file, src/common/energy.py): MACs, vector lane-ops and SRAM bytes at
V(f)^2 / V(1 GHz)^2, DRAM bytes at a fixed pJ/B, leakage per mm^2; area = PEs + lanes + SRAM + DRAM PHY.
SRAM traffic is approximated as 2 x the DRAM bytes (fill and drain) + 2 x MACs x element / N (operand feeds).

Systems: S2 = all System-2 stage instances of one S2 run (vision x cameras/frames, connector/adapter, prefix, and for
RoboDual and TIC-VLA the autoregressive decode and, for TIC-VLA, the kv_forward pass);
S1 = all System-1 stages of one S1 run (all denoising steps; for RoboDual and TIC-VLA also the encoders and the policy). S1 runs every P1 and must finish within D1 (realtime.s1_period,
s1_deadline); S2 runs once every k S1 runs, k in realtime.k_values (K_SWEEP and the trained k) (k = 1: S2 then S1 at every replan). Designs
(constraints from src/p2_dse/realtime.py):
  one NPU, k = 1            S2 then S1 at every replan: T_S2 + T_S1 <= D1
                            (same hardware for both; the clock may differ per system, as with DVFS)
  one NPU, S2 every k       k >= 2; S1 has priority: T_S1 <= D1 and T_S2 / (k P1) + T_S1 / P1 <= 1
  two NPUs, S2 every k      k >= 2; an S2 engine and an S1 engine, each with its own knobs: T_S2 <= k P1, T_S1 <= D1.
                            Not offered at k = 1. The S2 -> S1 link traffic (MB/s) is reported (realtime.link_mb_s).
Power: S1 energy per P1 plus S2 energy per k P1, plus leakage.
Objective: least area, then least average power. For the one-NPU designs the power with a single clock for both
systems is also reported. A design with no feasible hardware point is written with feasible = False.

  python3 src/p2_dse/dse.py
  -> results/p2_dse/space.csv     every (model, system, knobs): time, energy, area
     results/p2_dse/designs.csv   cheapest feasible design per model x operating point x design
     results/p2_dse/designs_margin10.csv   the same with every predicted time 10% longer
     results/p2_dse/knobs.csv     per stage: speed-up / energy change of each knob from a base point
"""
import csv
import itertools
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(REPO / "src" / "common")]
import cost_model as CM  # noqa: E402
import energy as EP  # noqa: E402
import dse_space as DS  # noqa: E402
import realtime as RT  # noqa: E402

OUT = REPO / "results" / os.environ.get("P2_DSE_OUT", "p2_dse")   # P2_DSE_OUT: results subdirectory
EN = EP.load_energy()                    # configs/p2/energy.json, or the file named by ENERGY_PARAMS

ARRAYS = [32, 64, 128, 256, 512]
SPAD_KB = [32, 64, 128, 256]
BWS = [12.8, 25.6, 51.2, 102.4, 204.8, 409.6]
CLOCKS = DS.clocks([0.5, 0.75, 1.0, 1.5])  # DSE_CLOCKS / DSE_CLOCK_CAP_GHZ override (src/common/dse_space.py)
PRECISION = {"fp32": 4, "bf16": 2, "int8": 1}
POLICIES = ["heuristic", "min_traffic"]
HW = ("N", "spad_kb", "precision", "tiling", "bw_gbs")
PRECISION_SETS = {"int8 allowed": ("fp32", "bf16", "int8"), "bf16 at least": ("fp32", "bf16")}

_gemm = CM.gemm_cost


@lru_cache(maxsize=None)
def _gemm_cached(M, N, K, lanes, spl, eb, policy):
    return _gemm(M, N, K, CM.Hardware(lanes, spl, 1.0, 1.0, eb, policy, {}, False))


CM.gemm_cost = lambda M, N, K, hw, forced=True: (
    _gemm(M, N, K, hw, forced) if forced and hw.tiles else
    _gemm_cached(M, N, K, hw.lanes, hw.spad_per_lane, hw.elem_bytes, hw.policy))


def macs(k):
    d = k.dims
    if k.kind in ("gemm", "bmm"):
        return d["M"] * d["N"] * d["K"] * d.get("batch", 1)
    if k.kind == "attention":
        return 2 * d["B"] * d["H"] * d["L"] * d["S"] * d["E"]
    return 0


def lane_ops(k):
    if k.kind == "attention":
        d = k.dims
        return 5 * d["B"] * d["H"] * d["L"] * d["S"]                # scale, max, exp, sum, rescale per score
    return k.elem + k.trans


@lru_cache(maxsize=None)
def kernel_arrays(key, system, N, spad_kb, prec, policy):
    """Per-kernel compute cycles, bytes, eta, weights + energy event counts of one system (S2 or S1)."""
    prm = CM.load_params()
    m = RT.MODELS[key]
    eb = PRECISION[prec]
    hw = CM.Hardware(N, spad_kb << 10, 1.0, 1.0, eb, policy, {}, False)
    comp, byts, eta, w, lat = [], [], [], [], []
    ev = {"macs": 0.0, "lane_ops": 0.0, "sram": 0.0, "dram": 0.0, "kernels": 0}
    for st, (ks, mult) in RT.stage_kernels(key).items():
        if RT.stage_systems(key)[st] != system:
            continue
        reps = mult
        for k in ks:
            c = CM.kernel_cost(k, hw, prm)
            comp.append(c["compute"])
            byts.append(c["bytes"])
            eta.append(CM.kernel_eta(k, prm))
            w.append(reps)
            lat.append(CM.kernel_lat(k, prm))
            mc = macs(k)
            ev["macs"] += reps * mc
            ev["lane_ops"] += reps * lane_ops(k)
            ev["dram"] += reps * c["bytes"]
            ev["sram"] += reps * (2 * c["bytes"] + 2 * mc * eb / N)
            ev["kernels"] += reps
    return (np.array(comp), np.array(byts), np.array(eta), np.array(w), ev, np.array(lat))


@lru_cache(maxsize=None)
def _serial():
    """cost_model.Params.serial (part of the shorter of compute and DRAM time not overlapped), 0 if not set."""
    return CM.load_params().serial or 0.0


def system_time(arrs, bw, f):
    comp, byts, eta, w, ev, lat = arrs
    c, m = comp / (f * 1e9), byts / (eta * bw * 1e9)
    t = np.maximum(c, m) + _serial() * np.minimum(c, m) + lat / (f * 1e9)       # lat: per-kernel cycles
    return float((w * t).sum())


def system_energy(arrs, prec, f):
    ev = arrs[4]
    v2 = (RT.volt(f) / RT.volt(1.0)) ** 2
    dyn = (ev["macs"] * EN["mac_pj"][prec] + ev["lane_ops"] * EN["lane_op_pj"][prec]
           + ev["sram"] * EN["sram_pj_per_byte"]) * v2
    return (dyn + ev["dram"] * EN["dram_pj_per_byte"]) * 1e-12


def logic_area(N, prec):
    """mm2 of logic (PEs and vector lanes): area without SRAM and PHY (energy.leakage_w)."""
    return N * N * EN["pe_mm2"][prec] + N * EN["lane_mm2"]


def area(N, spad_kb, prec, bw):
    return (N * N * EN["pe_mm2"][prec] + N * EN["lane_mm2"] + N * spad_kb / 1024 * EN["sram_mm2_per_mb"]
            + bw / 12.8 * EN["dram_phy_mm2_per_12_8_gbs"])


def sweep():
    rows = []
    for key in RT.MODELS:
        for system in ("S2", "S1"):
            for N, spad, prec, pol in itertools.product(ARRAYS, SPAD_KB, PRECISION, POLICIES):
                arrs = kernel_arrays(key, system, N, spad, prec, pol)
                for bw, f in itertools.product(BWS, CLOCKS):
                    rows.append({"model": key, "system": system, "N": N, "spad_kb": spad, "precision": prec,
                                 "tiling": pol, "bw_gbs": bw, "clock_ghz": f,
                                 "time_ms": round(1e3 * system_time(arrs, bw, f), 3),
                                 "energy_mj": round(1e3 * system_energy(arrs, prec, f), 4),
                                 "area_mm2": round(area(N, spad, prec, bw), 3),
                                 "dram_mb": round(arrs[4]["dram"] / 1e6, 1)})
            print(f"  swept {key} {system}", flush=True)
    return rows


def label(r, clock=True):
    return (f"{r['N']}x{r['N']} {r['precision']} {r['spad_kb'] * r['N'] // 1024} MB {r['bw_gbs']:g} GB/s "
            + (f"{r['clock_ghz']:g} GHz " if clock else "") + r["tiling"])


def best_designs(space, margin=None):
    """Least-area designs per precision set. `margin` (default: DSE_TIME_MARGIN, else 1) multiplies every predicted
    time first: with 1.1 the designs meet their deadlines even if the cost model is 10% optimistic."""
    margin = float(os.environ.get("DSE_TIME_MARGIN", 1)) if margin is None else margin
    if margin != 1:
        space = [{**r, "time_ms": r["time_ms"] * margin} for r in space]
    out = []
    for pset, allowed in PRECISION_SETS.items():
        out += [{**d, "precisions": pset} for d in _best([r for r in space if r["precision"] in allowed])]
    return out


def operating_points(m):
    """The nominal execution horizon and, if the vendor states a latency target, the horizon that meets it."""
    if "H" not in m:                                # no RTC chunk: the S1 period is the operating point
        return [(f"P1 = {1e3 * m['P1']:.3g} ms", m)]
    pts = [(f"s = {m['s']}", m)]
    if m.get("target"):
        s = round(m["target"] / m["dt"])
        pts.append((f"s = {s} ({1 / m['target']:g} Hz)", {**m, "s": s}))
    return pts


def _best(space):
    by = {}
    for r in space:
        by.setdefault((r["model"], r["system"]), {}).setdefault(tuple(r[k] for k in HW), {})[r["clock_ghz"]] = r
    def logic(rs):
        return np.array([logic_area(r["N"], r["precision"]) for r in rs])
    out = []
    for key, m0 in RT.MODELS.items():
        s2, s1 = by[(key, "S2")], by[(key, "S1")]
        flat2 = [r for d in s2.values() for r in d.values()]
        flat1 = [r for d in s1.values() for r in d.values()]
        col = lambda rs, k: np.array([r[k] for r in rs])
        for point, m in operating_points(m0):
            P1, D1 = RT.s1_period(m), RT.s1_deadline(m)

            def power(r2, r1, p2, a):
                """Average power: S2 energy per p2, S1 energy per P1, leakage of r1's hardware (area a)."""
                return (r2["energy_mj"] * 1e-3 / p2 + r1["energy_mj"] * 1e-3 / P1
                        + EP.leakage_w(EN, a, logic_area(r1["N"], r1["precision"])))

            def one_npu(ok, p2):
                """Least-area hardware and clock pair; also the least power on that hardware with one clock."""
                cands = [(r1["area_mm2"], power(r2, r1, p2, r1["area_mm2"]), r2, r1)
                         for hw in s1 for r2 in s2[hw].values() for r1 in s1[hw].values()
                         if ok(r2["time_ms"] / 1e3, r1["time_ms"] / 1e3)]
                if not cands:
                    return None
                a, pw, r2, r1 = min(cands, key=lambda c: (c[0], c[1]))
                same = [c[1] for c in cands if c[2]["clock_ghz"] == c[3]["clock_ghz"]
                        and all(c[3][k] == r1[k] for k in HW)]
                return {"area_mm2": a, "power_w": pw, "r2": r2, "r1": r1,
                        "s2_engine": label(r1, clock=False), "s1_engine": "same",
                        "power_one_clock_w": round(min(same), 2) if same else ""}

            def two_engines(ok2, ok1, ok_sum, p2):
                r2s = [r for r in flat2 if ok2(r["time_ms"] / 1e3)]
                r1s = [r for r in flat1 if ok1(r["time_ms"] / 1e3)]
                if not r2s or not r1s:
                    return None
                t = col(r2s, "time_ms")[:, None] / 1e3 + col(r1s, "time_ms")[None, :] / 1e3
                a = col(r2s, "area_mm2")[:, None] + col(r1s, "area_mm2")[None, :]
                la = logic(r2s)[:, None] + logic(r1s)[None, :]
                pw = (col(r2s, "energy_mj")[:, None] * 1e-3 / p2 + col(r1s, "energy_mj")[None, :] * 1e-3 / P1
                      + EP.leakage_w(EN, a, la))
                ok = ok_sum(t)
                if not ok.any():
                    return None
                a = np.where(ok, a, np.inf)
                pw = np.where(a <= a.min() + 1e-9, pw, np.inf)
                i, j = np.unravel_index(np.argmin(pw), pw.shape)
                return {"area_mm2": float(a[i, j]), "power_w": float(pw[i, j]), "r2": r2s[i], "r1": r1s[j],
                        "s2_engine": label(r2s[i], clock=False), "s1_engine": label(r1s[j], clock=False),
                        "power_one_clock_w": ""}

            for k in RT.k_values(m):
                designs = {}
                if k == 1:
                    designs["one NPU, k = 1"] = one_npu(lambda t2, t1: RT.one_npu_ok(m, t2, t1, 1), P1)
                else:
                    designs["one NPU, S2 every k"] = one_npu(lambda t2, t1, k=k: RT.one_npu_ok(m, t2, t1, k),
                                                             k * P1)
                    designs["two NPUs, S2 every k"] = two_engines(lambda t2, k=k: t2 <= k * P1,
                                                                  lambda t1: t1 <= D1, lambda t: t < np.inf, k * P1)
                for design, d in designs.items():
                    row = {"precisions": None, "model": m["name"], "point": point, "k": k, "reuse": m["reuse"],
                           "design": design, "budget_ms": round(1e3 * D1)}
                    if d is None:
                        out.append({**row, "feasible": False})
                        continue
                    r2, r1 = d.pop("r2"), d.pop("r1")
                    link = RT.link_mb_s(m, k, PRECISION[r2["precision"]])
                    out.append({**row, "feasible": True, "area_mm2": round(d["area_mm2"], 2),
                                "power_w": round(d["power_w"], 2), "power_one_clock_w": d["power_one_clock_w"],
                                "s2_ms": r2["time_ms"], "s1_ms": r1["time_ms"], "s2_clock_ghz": r2["clock_ghz"],
                                "s1_clock_ghz": r1["clock_ghz"], "s2_engine": d["s2_engine"],
                                "s1_engine": d["s1_engine"], "s2_mj": r2["energy_mj"], "s1_mj": r1["energy_mj"],
                                "link_mb_s": round(link, 3)})
    return out


BASE = {"N": 128, "spad_kb": 64, "precision": "bf16", "tiling": "heuristic", "bw_gbs": 102.4, "clock_ghz": 1.0}
MOVES = {"array 2x": ("N", 256), "scratchpad 4x": ("spad_kb", 256), "bandwidth 2x": ("bw_gbs", 204.8),
         "clock 1.5x": ("clock_ghz", 1.5), "int8": ("precision", "int8"), "min-traffic tiling": ("tiling", "min_traffic")}


def knob_table():
    """Per stage (one instance): speed-up and energy ratio of each single knob move from BASE."""
    rows = []
    for key in RT.MODELS:
        for st, (ks, _) in RT.stage_kernels(key).items():

            def run(cfg):
                hw = CM.Hardware(cfg["N"], cfg["spad_kb"] << 10, 1.0, 1.0, PRECISION[cfg["precision"]],
                                 cfg["tiling"], {}, False)
                prm = CM.load_params()
                comp, byts, eta = [], [], []
                ev = {"macs": 0.0, "lane_ops": 0.0, "sram": 0.0, "dram": 0.0, "kernels": len(ks)}
                for k in ks:
                    c = CM.kernel_cost(k, hw, prm)
                    comp.append(c["compute"])
                    byts.append(c["bytes"])
                    eta.append(CM.kernel_eta(k, prm))
                    ev["macs"] += macs(k)
                    ev["lane_ops"] += lane_ops(k)
                    ev["dram"] += c["bytes"]
                    ev["sram"] += 2 * c["bytes"] + 2 * macs(k) * hw.elem_bytes / hw.lanes
                arrs = (np.array(comp), np.array(byts), np.array(eta), np.ones(len(ks)), ev,
                        np.array([CM.kernel_lat(k, prm) for k in ks]))
                return (system_time(arrs, cfg["bw_gbs"], cfg["clock_ghz"]),
                        system_energy(arrs, cfg["precision"], cfg["clock_ghz"]))
            t0, e0 = run(BASE)
            row = {"model": RT.MODELS[key]["name"], "stage": st, "base_ms": round(1e3 * t0, 2)}
            for name, (k, v) in MOVES.items():
                t, e = run({**BASE, k: v})
                row[f"{name} speedup"] = round(t0 / t, 2)
                row[f"{name} energy"] = round(e / e0, 2)
            rows.append(row)
    return rows


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def space_sizes():
    """Points of the single-engine sweep per model, operating point and system (spec A6)."""
    dims = {"array": len(ARRAYS), "scratchpad": len(SPAD_KB), "precision": len(PRECISION), "tiling": len(POLICIES),
            "bandwidth": len(BWS), "clock": len(CLOCKS)}
    return [r for key, m in RT.MODELS.items() for point, _ in operating_points(m) for system in ("S2", "S1")
            for r in DS.size_rows("dse.py", m["name"], point, system, dims)]


def main():
    space = sweep()
    write("space.csv", space)
    designs = best_designs(space)
    write("designs.csv", designs)
    write("designs_margin10.csv", best_designs(space, margin=1.1))
    knobs = knob_table()
    write("knobs.csv", knobs)
    DS.write_sizes(OUT / "space_size.csv", space_sizes())
    print(f"\n{'precisions':13s} {'model':17s} {'point':13s} {'k':>2s} {'design':21s} {'area':>7s} {'W':>6s} "
          f"{'1-clk W':>7s} {'S2 ms':>8s} {'S1 ms':>7s} {'f2':>4s} {'f1':>4s}  engines")
    shown = {m["k_trained"] for m in RT.MODELS.values()} | {8}
    for d in designs:
        if d["k"] not in shown:
            continue
        head = f"{d['precisions']:13s} {d['model']:17s} {d['point']:13s} {d['k']:2d} {d['design']:21s}"
        if not d["feasible"]:
            print(f"{head}  infeasible")
            continue
        print(f"{head} {d['area_mm2']:7.1f} {d['power_w']:6.2f} {str(d['power_one_clock_w']):>7s} "
              f"{d['s2_ms']:8.1f} {d['s1_ms']:7.1f} {d['s2_clock_ghz']:4g} {d['s1_clock_ghz']:4g}  "
              f"S2: {d['s2_engine']} | S1: {d['s1_engine']}")
    print("\nknob moves from 128x128 bf16, 8 MB, 102.4 GB/s, 1 GHz, heuristic (speed-up / energy ratio):")
    for r in knobs:
        print(f"  {r['model']:17s} {r['stage']:9s} {r['base_ms']:8.1f} ms  " +
              "  ".join(f"{n}: {r[n + ' speedup']:.2f}/{r[n + ' energy']:.2f}" for n in MOVES))


if __name__ == "__main__":
    main()
