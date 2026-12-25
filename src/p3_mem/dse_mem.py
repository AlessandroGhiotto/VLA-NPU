#!/usr/bin/env python3
"""Design sweep with the memory hierarchy (part 3b, host).

The part-3a sweep (src/p3_quant/dse_quant.py) on the schemes 3a chose and the W8A8 scheme with
accuracy evidence, at vector width 1, with the part-3b terms (src/p3_mem/hierarchy.py) switched on level by level (hierarchy.LEVELS):
  off      = part 3a: cost_params.json, no fill, all operands double-buffered, no L2, separate DRAMs, no boundary
  checked  exposed fill with the refitted lat / c_tile (configs/p3/cost_params_fill.json), per-operand double
           buffering (tiling "min_traffic_any_db"), L2, one shared LPDDR for two engines on one chip (contention),
           the S2 -> S1 boundary conversion when the two systems' interface formats differ
  all      checked + weight prefetch + on-chip int32 ("analytical, not simulator-checked")
Knobs: dse.ARRAYS, SPAD_KB, BWS, CLOCKS; tiling heuristic / min_traffic (+ min_traffic_any_db at checked / all);
schemes MEM_SCHEMES; L2_GRID (checked / all; off has no L2).

Per-kernel arrays: each kernel is costed once per (model, level, system, N, scratchpad, scheme, tiling)
(hierarchy._row + apply_stage_terms, as kernel_rows; jobs run in parallel, DSE_WORKERS processes). The L2 plan
(hierarchy.l2_plan on l2_items) depends on (model, options, L2 size, S2 scheme, S1 scheme) only, not on the
bandwidth, clock, array or tiling: it is computed once in the parent and applied by splitting each kernel's
by_buffer / nodb_by / fill_by entries into DRAM and L2 bytes (no kernel is costed again). Since the pinned set of one
system depends on the other system's scheme (System-1 items are pinned first, then System 2), every system array
has a partner-scheme axis: S2 arrays per (own scheme, S1 scheme), S1 arrays per (own scheme, S2 scheme); the S1
arrays also carry the boundary conversion (hierarchy.boundary_rows, added once per S1 run) at checked / all.
Bandwidth and clock enter in closed form, the per-kernel formula of hierarchy.system_time_l2 in seconds:
  t = sum reps ( max(c, m, l) + serial min(c, m) + (nodb + F) / (eta BW) + (c_tile tile_iters + lat) / f )
  c = compute / f, m = (dram - nodb - F) / (eta BW), l = l2 / (L2_BYTES_PER_LANE_CYCLE lanes f),
written in the operation order of dse.system_time, so level off gives part 3a's times bit for bit.
DRAM-busy time (dram_ms, the contention input) = sum reps dram / (eta BW). Energy = hw_cost.system_energy_q with its
DRAM term on the DRAM bytes after the hierarchy terms, plus hw_cost.l2_energy_j on the L2 bytes (scaled by V(f)^2).
Area: engine = hw_cost.npu_area without PHY; chip = hw_cost.chip_area (one PHY, one L2 per chip).

Designs (best_designs), least area then least average power (S2 energy per k P1 + S1 energy per P1 + leakage x
area), times rounded to 3 decimals in ms and multiplied by DSE_TIME_MARGIN as in dse_quant:
  off            the three 3a kinds, selection identical to dse_quant._best with mixing (tests/test_p3_mem_dse.py):
                 "one NPU, k = 1", "one NPU, S2 every k", "two NPUs, S2 every k" (separate DRAMs, each NPU its own
                 bandwidth and PHY, no contention, average-rate link)
  checked, all   "one NPU, k = 1", "one NPU, S2 every k": one chip with one engine, chip_area(one engine, bw, L2),
                 S2 and S1 may use different schemes (union of MAC formats and units, as 3a), one L2 plan for both,
                 no contention (one engine runs one system at a time), boundary conversion on S1 when the
                 interface formats differ;
                 "two engines, one chip, S2 every k" (CHIP): an S2 engine and an S1 engine with equal bw_gbs and l2_mb
                 on one LPDDR; each engine has its own N, scratchpad, tiling, clock and scheme;
                 fair sharing. S1 time = contention.s1_time_worst(t1, m1, t2, m2): the run that S2 overlaps
                 entirely, because every S1 run has the deadline;
                 S2 time = contention.s2_time_stretched(t2, m2, m1, P1): S2 loses DRAM time to every S1 run it meets;
                 feasible when S1 (shared) <= D1 and S2 (shared) <= k P1; area = chip_area([S2, S1], bw, L2).
                 The pair search is exact: per (bw, L2, S2 scheme, S1 scheme) group each side keeps only the rows
                 not dominated in (engine area, time, DRAM-busy time, energy) (the constraints and the objective
                 are monotone in all four on the feasible region t1 <= P1, t2 <= k P1), then all pairs are checked.
Workload options (OPTION_SETS, main(): level all only): pi0.5 with "pi05_adarms_table", GR00T with "groot_kv_once";
their rows carry `options` (the main rows ""). designs.csv: the 3a columns (without scheme_set) plus level, options,
l2_mb, l2_mb_used, l2_items (pinned tensors "stage/buffer"), contention_rule, s1_ms_alone, s2_ms_alone, the area
split and `terms` (the part-3b terms active at the design). ablation.csv: per model, point, k and kind, the least
area at off / checked / all and the terms at the winners (the two-engine kind compares with off's "two NPUs").

space.csv (gitignored) holds one row per model, options, level, system, N, scratchpad, scheme, tiling, bandwidth,
L2, clock, with the partner scheme equal to the own scheme (the selection uses every scheme pair).

  python3 src/p3_mem/dse_mem.py
  -> results/p3_mem/space.csv, designs.csv, ablation.csv
     designs_supported.csv (only formats.SUPPORTED), designs_margin10.csv and designs_supported_margin10.csv (every
     predicted time 10% longer), and *_supported versions of ablation, designs_power and objective
  MEM_BW_MAX=inf MEM_L2_MAX=inf MEM_OUT=p3_mem_unbounded python3 src/p3_mem/dse_mem.py   (without the limits)
"""
import csv
import itertools
import multiprocessing as mp
import os
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "p3_quant"), str(ROOT / "p2_dse"),
                str(ROOT / "common")]
import contention as CT  # noqa: E402
import cost_model as CM  # noqa: E402
import dse  # noqa: E402
import dse_quant as DQ  # noqa: E402
import hierarchy as HI  # noqa: E402
import energy as EP  # noqa: E402
import dse_space as DS  # noqa: E402
import hw_cost as H  # noqa: E402
import realtime as RT  # noqa: E402
import stages as ST  # noqa: E402
from formats import SCHEMES, SUPPORTED, interface_format  # noqa: E402

# Limits (part-3 feedback): DRAM about 100 GB/s and L2 8 MB by default. MEM_BW_MAX (GB/s) and MEM_L2_MAX (MB) change
# them ("inf" = the whole grid) and MEM_OUT names the results directory (default results/p3_mem).
OUT = ROOT.parent / "results" / os.environ.get("MEM_OUT", "p3_mem")
FILL_PARAMS = ROOT.parent / "configs" / "p3" / "cost_params_fill.json"
_BW_MAX = float(os.environ.get("MEM_BW_MAX", 102.4))
_L2_MAX = float(os.environ.get("MEM_L2_MAX", 8))
ARRAYS, SPAD_KB, CLOCKS = dse.ARRAYS, dse.SPAD_KB, dse.CLOCKS
BWS = [b for b in dse.BWS if b <= _BW_MAX]
MEM_SCHEMES = ("bf16", "W8A8 static attn-int8 rescale-vector", "W8A8 static attn-int8 rescale-array", "W4A16",
               "W8A8 dynamic attn-bf16 rescale-vector", "W8A8 dynamic attn-bf16 rescale-array")
NS = len(MEM_SCHEMES)
L2_GRID = tuple(m for m in (0, 1, 2, 4, 8, 16, 32) if m <= _L2_MAX)
LEVEL_NAMES = ("off", "checked", "all")
LEVEL_POLICIES = {"off": ("heuristic", "min_traffic"),
                  "checked": ("heuristic", "min_traffic", "min_traffic_any_db"),
                  "all": ("heuristic", "min_traffic", "min_traffic_any_db")}
OPTION_SETS = {"pi05": ("pi05_adarms_table",), "groot": ("groot_kv_once",)}
ONE_K1, ONE_K, TWO_NPU = "one NPU, k = 1", "one NPU, S2 every k", "two NPUs, S2 every k"
CHIP = "two engines, one chip, S2 every k"
EN = dse.EN
SPLIT_LEAK = "logic_leakage_w_per_mm2" in EN     # logic and SRAM/PHY leak at different rates (energy.leakage_w)
DRAM_PJ = dse.EN["dram_pj_per_byte"]
BW_A, F_A = np.array(BWS, dtype=float), np.array(CLOCKS, dtype=float)
V2 = np.array([(RT.volt(f) / RT.volt(1.0)) ** 2 for f in CLOCKS])
SID = {s: i for i, s in enumerate(MEM_SCHEMES)}


@lru_cache(maxsize=None)
def params(level):
    """Params of a level: off = cost_params.json (part 3a), checked / all = cost_params_fill.json (fill on, c_tile)."""
    return CM.load_params() if level == "off" else CM.load_params(FILL_PARAMS)


def phy_mm2(bw):
    return bw / 12.8 * dse.EN["dram_phy_mm2_per_12_8_gbs"]


def _units(*schemes):
    sc = [SCHEMES[s] for s in schemes]
    return (frozenset().union(*(s.mac_formats for s in sc)), any(s.rescale_unit for s in sc),
            any(s.dequantizer for s in sc))


@lru_cache(maxsize=None)
def engine_area(N, spad_kb, s2, s1=None):
    """mm2 of one engine without PHY running schemes s2 (and s1), inf when no PE covers the union."""
    try:
        return H.npu_area(N, spad_kb, 0, 1, *_units(s2, s1 or s2))
    except ValueError:
        return np.inf


@lru_cache(maxsize=None)
def engine_logic(N, s2, s1=None):
    """mm2 of logic of engine_area's engine (energy.leakage_w), inf when no PE covers the union."""
    try:
        return H.npu_logic(N, 1, *_units(s2, s1 or s2))
    except ValueError:
        return np.inf


@lru_cache(maxsize=None)
def one_chip_area(N, spad_kb, bw, l2, s2, s1):
    """mm2 (rounded to 3 decimals) of a chip with one engine running S2 under s2 and S1 under s1 (union of MAC formats
    and units), PHY for bw and an L2 of l2 MB; inf when no PE covers the union. = dse_quant._area_r at l2 = 0."""
    try:
        return round(H.chip_area([(N, spad_kb, 1, *_units(s2, s1))], bw, l2), 3)
    except ValueError:
        return np.inf


# ---------------------------------------------------------------- per-kernel arrays


_PLANS = {}         # (key, options, s2 scheme, s1 scheme, l2_mb) -> frozenset of (stage, buffer); filled before fork
_ITEMS = {}         # (key, options, s2 scheme, s1 scheme) -> l2_items


def _copy_row(r):
    return {**r, "by_buffer": dict(r["by_buffer"]), "fill_by": dict(r["fill_by"]), "nodb_by": dict(r["nodb_by"])}


def system_rows(key, system, scheme, hw, prm, mem, options=()):
    """(rows, [(kernel, reps)], kernel_cost DRAM bytes per run, (prefetch fill bytes saved, on-chip bytes saved)):
    the rows of hierarchy.kernel_rows (same calls, same order) and what the two level-"all" terms remove."""
    stg = HI.apply_options(key, ST.stage_kernels_q(key, scheme), options)
    systems = HI.stage_systems_opt(key, stg)
    rows, kr = [], []
    dram_kc = pre = on = 0.0
    for st, (ks, mult) in stg.items():
        if systems[st] != system:
            continue
        sr = [HI._row(k, hw, prm, st, i, mult) for i, k in enumerate(ks)]
        for r in sr:
            dram_kc += mult * r["bytes"]
        if mem.prefetch or mem.onchip_acc:
            ref = [_copy_row(r) for r in sr]
            HI.apply_stage_terms(ks, ref, hw, HI.Memory(onchip_acc=mem.onchip_acc))
            on += mult * (sum(r["bytes"] for r in sr) - sum(r["bytes"] for r in ref))
            HI.apply_stage_terms(ks, sr, hw, mem)
            pre += mult * (sum(r["fill_bytes"] for r in ref) - sum(r["fill_bytes"] for r in sr))
        rows += sr
        kr += [(k, mult) for k in ks]
    return rows, kr, dram_kc, (pre, on)


def _arrays(rows, prm):
    a = {"comp": np.array([r["compute"] for r in rows], dtype=float),
         "eta": np.array([r["eta"] for r in rows], dtype=float),
         "fixed": np.array([prm.c_tile * r["tile_iters"] + r["lat"] for r in rows], dtype=float),
         "reps": np.array([r["reps"] for r in rows], dtype=float),
         "bytes": np.array([r["bytes"] for r in rows], dtype=float),
         "nodb": np.array([r["nodb_bytes"] for r in rows], dtype=float),
         "fill": np.array([r["fill_bytes"] for r in rows], dtype=float)}
    keys, er, ek, eby, ein, enodb, efill = {}, [], [], [], [], [], []
    for i, r in enumerate(rows):
        names = list(dict.fromkeys(list(r["by_buffer"]) + list(r["nodb_by"]) + list(r["fill_by"])))
        for n in names:
            er.append(i)
            ek.append(keys.setdefault((r["stage"], n), len(keys)))
            eby.append(r["by_buffer"].get(n, 0.0))
            ein.append(n in r["by_buffer"])
            enodb.append(r["nodb_by"].get(n, 0.0))
            efill.append(r["fill_by"].get(n, 0.0))
    a.update(keys=keys, er=np.array(er, dtype=int), ek=np.array(ek, dtype=int), eby=np.array(eby, dtype=float),
             ein=np.array(ein, dtype=bool), enodb=np.array(enodb, dtype=float), efill=np.array(efill, dtype=float))
    return a


def _split(a, plan):
    """(dram, l2, nodb, fill) per kernel under a pinned set (= hierarchy.split_rows)."""
    if not plan:
        return a["bytes"], np.zeros_like(a["bytes"]), a["nodb"], a["fill"]
    pin_key = np.zeros(len(a["keys"]), dtype=bool)
    for kk in plan:
        j = a["keys"].get(kk)
        if j is not None:
            pin_key[j] = True
    p = pin_key[a["ek"]] & a["ein"]
    if not p.any():
        return a["bytes"], np.zeros_like(a["bytes"]), a["nodb"], a["fill"]
    n = len(a["bytes"])
    anyp = np.bincount(a["er"], weights=p.astype(float), minlength=n) > 0
    l2 = np.bincount(a["er"], weights=a["eby"] * p, minlength=n)
    dram = np.where(anyp, a["bytes"] - l2, a["bytes"])
    nodb_u = np.bincount(a["er"], weights=a["enodb"] * ~p, minlength=n)
    fill_u = np.bincount(a["er"], weights=a["efill"] * ~p, minlength=n)
    nodb = np.where(anyp, np.minimum(np.minimum(nodb_u, dram), a["nodb"]), a["nodb"])
    fill = np.where(anyp, np.minimum(fill_u, a["fill"]), a["fill"])
    return dram, np.where(anyp, l2, 0.0), nodb, fill


def _times(a, dram, l2, nodb, fill, lanes, prm):
    """(T (BW, F) seconds of one run, M (BW,) DRAM-busy seconds of one run)."""
    F = np.minimum(fill, np.maximum(dram - nodb, 0.0)) if prm.fill else 0.0
    bw, f = BW_A[:, None, None], F_A[None, :, None]
    eta = a["eta"]
    c = a["comp"] / (f * 1e9)
    m = (dram - nodb - F) / (eta * bw * 1e9)
    t = np.maximum(c, m)
    if np.any(l2):
        t = np.maximum(t, l2 / (HI.L2_BYTES_PER_LANE_CYCLE * lanes * f * 1e9))
    t = t + (prm.serial or 0.0) * np.minimum(c, m) + (nodb + F) / (eta * bw * 1e9) + a["fixed"] / (f * 1e9)
    T = (a["reps"] * t).sum(-1)
    M = (a["reps"] * dram / (eta * BW_A[:, None] * 1e9)).sum(-1)
    return T, M


def _job(args):
    """Per-system arrays of one (model, options, level, N, scratchpad, scheme, tiling):
    {system: (T (P, L, BW, F), M (P, L, BW), E (P, L, F), D (P, L), L2B (P, L), flags)}; P = partner schemes
    (MEM_SCHEMES; 1 at level off), L = L2_GRID (1 at off); flags = (single-buffered DRAM bytes, prefetch fill bytes
    saved, on-chip bytes saved) per run."""
    key, opts, level, N, spad, scheme, pol = args
    prm, mem = params(level), HI.LEVELS[level]
    hw = CM.Hardware(N, spad << 10, 1.0, 1.0, DQ.elem_bytes(scheme), pol, {}, False)
    out = {}
    for system in ("S2", "S1"):
        rows, kr, dram_kc, (pre, on) = system_rows(key, system, scheme, hw, prm, mem, opts)
        a = _arrays(rows, prm)
        e1 = H.system_energy_q(kr, SCHEMES[scheme], N, 1.0, hw, prm)
        dram_j = dram_kc * DRAM_PJ * 1e-12
        dyn = e1 - dram_j
        nodb_tot = float((a["reps"] * a["nodb"]).sum())
        flags = (nodb_tot, pre, on)
        if level == "off":
            T, M = _times(a, a["bytes"], np.zeros_like(a["bytes"]), a["nodb"], a["fill"], N, prm)
            E = dyn * V2 + dram_j
            D = dram_kc
            out[system] = (T[None, None], M[None, None], E[None, None], np.array([[D]]), np.zeros((1, 1)), flags)
            continue
        P, L = len(MEM_SCHEMES), len(L2_GRID)
        T, M = np.zeros((P, L, len(BWS), len(CLOCKS))), np.zeros((P, L, len(BWS)))
        E, D, L2B = np.zeros((P, L, len(CLOCKS))), np.zeros((P, L)), np.zeros((P, L))
        cache = {}
        for pi, partner in enumerate(MEM_SCHEMES):
            s2, s1 = (scheme, partner) if system == "S2" else (partner, scheme)
            for li, l2 in enumerate(L2_GRID):
                plan = _PLANS[(key, opts, s2, s1, l2)] if l2 else frozenset()
                mine = frozenset(kk for kk in plan if kk in a["keys"])
                if mine not in cache:
                    dram, l2b, nodb, fill = _split(a, mine)
                    t, mm = _times(a, dram, l2b, nodb, fill, N, prm)
                    db, lb = float((a["reps"] * dram).sum()), float((a["reps"] * l2b).sum())
                    e = dyn * V2 + db * DRAM_PJ * 1e-12 + H.l2_energy_j(lb) * V2
                    cache[mine] = (t, mm, e, db, lb)
                T[pi, li], M[pi, li], E[pi, li], D[pi, li], L2B[pi, li] = cache[mine]
            if system == "S1":                                  # boundary conversion, once per S1 run
                bk = HI.boundary_kernel(key, s2, s1)
                if bk is not None:
                    br = HI.boundary_rows(key, s2, s1, hw, prm)
                    ba = _arrays(br, prm)
                    bt, bm = _times(ba, ba["bytes"], np.zeros(1), ba["nodb"], ba["fill"], N, prm)
                    eb = H.system_energy_q([(bk, 1)], SCHEMES[s1], N, 1.0, hw, prm)
                    bdram = float(ba["bytes"].sum())
                    bdj = bdram * DRAM_PJ * 1e-12
                    T[pi] += bt
                    M[pi] += bm
                    E[pi] += (eb - bdj) * V2 + bdj
                    D[pi] += bdram
        out[system] = (T, M, E, D, L2B, flags)
    return args, out


def _items_job(args):
    key, opts, s2, s1 = args
    return args, HI.l2_items(key, s2, s1, options=opts)


# ---------------------------------------------------------------- sweep


class Space:
    """Swept arrays per (model, options, level): bundle["hws"] = [(N, spad, tiling)], bundle[system] = dict of
    T (H, own, partner, L, BW, F) seconds, M (H, own, partner, L, BW) DRAM-busy seconds, E (H, own, partner, L, F)
    joules, D / L2B (H, own, partner, L) DRAM / L2 bytes per run, FL (H, own, 3) flags. Off bundles have partner and
    L axes of size 1. Iterating yields the space.csv rows (partner = own scheme)."""

    def __init__(self):
        self.bundles = {}
        self.l2_used = {}           # (key, opts) -> (S2 scheme, S1 scheme, L) MB pinned
        self.l2_names = {}          # (key, opts, s2, s1, l2) -> "stage/buffer ..." of the pinned items

    def _idx(self, key, opts, level, N, spad, pol):
        b = self.bundles[(key, tuple(opts), level)]
        return b, b["hws"].index((N, spad, pol))

    def time_s(self, key, opts, level, system, N, spad, pol, own, partner, l2, bw, f):
        b, h = self._idx(key, opts, level, N, spad, pol)
        T = b[system]["T"]
        p = 0 if T.shape[2] == 1 else SID[partner]
        li = 0 if T.shape[3] == 1 else L2_GRID.index(l2)
        return float(T[h, SID[own], p, li, BWS.index(bw), CLOCKS.index(f)])

    def __iter__(self):
        for (key, opts, level), b in self.bundles.items():
            L = (0,) if level == "off" else L2_GRID
            for system in ("S2", "S1"):
                s = b[system]
                for h, (N, spad, pol) in enumerate(b["hws"]):
                    for si, sch in enumerate(MEM_SCHEMES):
                        p = 0 if level == "off" else si
                        ea = round(engine_area(N, spad, sch), 3)
                        for li, l2 in enumerate(L):
                            used = 0.0 if level == "off" else self.l2_used[(key, opts)][si, si, li]
                            for bi, bw in enumerate(BWS):
                                for fi, f in enumerate(CLOCKS):
                                    yield {"model": key, "options": "+".join(opts), "level": level, "system": system,
                                           "N": N, "spad_kb": spad, "scheme": sch, "tiling": pol, "bw_gbs": bw,
                                           "l2_mb": l2, "clock_ghz": f,
                                           "time_ms": round(1e3 * s["T"][h, si, p, li, bi, fi], 3),
                                           "dram_ms": round(1e3 * s["M"][h, si, p, li, bi], 3),
                                           "energy_mj": round(1e3 * s["E"][h, si, p, li, fi], 4),
                                           "engine_area_mm2": ea, "dram_mb": round(s["D"][h, si, p, li] / 1e6, 1),
                                           "l2_mb_used": round(used, 3),
                                           "l2_traffic_mb": round(s["L2B"][h, si, p, li] / 1e6, 1)}


def _pool(fn, jobs, label):
    workers = int(os.environ.get("DSE_WORKERS", max(1, (os.cpu_count() or 2) - 2)))
    t0 = time.time()
    if workers > 1 and len(jobs) > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            for i, r in enumerate(pool.imap_unordered(fn, jobs, chunksize=1)):
                yield r
                if (i + 1) % 500 == 0:
                    print(f"  {i + 1}/{len(jobs)} {label}, {time.time() - t0:.0f} s", flush=True)
    else:
        for j in jobs:
            yield fn(j)


def sweep(models=None, levels=LEVEL_NAMES, option_sets=None):
    """Space of every (model, level, N, spad_kb, scheme, tiling, bw, l2_mb, clock) and partner scheme.
    `models`: subset of realtime.MODELS keys (default all); `option_sets`: {model: options} swept at level "all" only
    (default none; main() passes OPTION_SETS)."""
    models = list(models or RT.MODELS)
    runs = [(key, (), lv) for key in models for lv in levels]
    for key, opts in (option_sets or {}).items():
        if key in models:
            runs.append((key, tuple(opts), "all"))
    for key in models:                              # load once in the parent; forked workers share them
        for s in MEM_SCHEMES:
            ST.stage_kernels_q(key, s)
    space = Space()
    t0 = time.time()
    l2_runs = sorted({(key, opts) for key, opts, lv in runs if lv != "off"})
    ijobs = [(key, opts, a, b) for key, opts in l2_runs for a in MEM_SCHEMES for b in MEM_SCHEMES]
    for (key, opts, a, b), items in _pool(_items_job, ijobs, "L2 item lists"):
        _ITEMS[(key, opts, a, b)] = items
    for key, opts in l2_runs:
        used = np.zeros((NS, NS, len(L2_GRID)))
        for a, b in itertools.product(MEM_SCHEMES, MEM_SCHEMES):
            items = _ITEMS[(key, opts, a, b)]
            for li, l2 in enumerate(L2_GRID):
                plan = HI.l2_plan(items, l2) if l2 else frozenset()
                _PLANS[(key, opts, a, b, l2)] = plan
                pinned = [i for i in items if set(i["keys"]) <= plan]
                used[SID[a], SID[b], li] = sum(i["bytes"] for i in pinned) / 2 ** 20
                space.l2_names[(key, opts, a, b, l2)] = " ".join(i["name"] for i in pinned)
        space.l2_used[(key, opts)] = used
    if ijobs:
        print(f"  L2 plans: {len(ijobs)} item lists, {time.time() - t0:.0f} s", flush=True)
    order = {"robodual": 0, "ticvla": 1, "groot": 2, "pi05": 3}
    jobs = [(key, opts, lv, N, spad, s, pol) for key, opts, lv in sorted(runs, key=lambda r: order.get(r[0], 9))
            for N, spad, s, pol in itertools.product(ARRAYS, SPAD_KB, MEM_SCHEMES, LEVEL_POLICIES[lv])]
    res = dict(_pool(_job, jobs, "kernel arrays"))
    for key, opts, lv in runs:
        hws = list(itertools.product(ARRAYS, SPAD_KB, LEVEL_POLICIES[lv]))
        b = {"hws": hws}
        for system in ("S2", "S1"):
            parts = [[res[(key, opts, lv, N, spad, s, pol)][system] for s in MEM_SCHEMES] for N, spad, pol in hws]
            b[system] = {name: np.array([[p[i] for p in row] for row in parts])
                         for i, name in enumerate(("T", "M", "E", "D", "L2B", "FL"))}
        space.bundles[(key, opts, lv)] = b
    print(f"  swept {len(runs)} (model, level) runs, {len(jobs)} kernel-array jobs, {time.time() - t0:.0f} s",
          flush=True)
    return space


def rows_3a(space):
    """Level-off rows (options none) in dse_quant.sweep's format (vec_mult 1, area = dse_quant.pair_area): the input
    of dse_quant._best for the reproduction test."""
    out = []
    for (key, opts, level), b in space.bundles.items():
        if level != "off" or opts:
            continue
        for system in ("S2", "S1"):
            s = b[system]
            for h, (N, spad, pol) in enumerate(b["hws"]):
                for si, sch in enumerate(MEM_SCHEMES):
                    for bi, bw in enumerate(BWS):
                        a = round(DQ.pair_area(N, spad, bw, 1, sch, sch), 3)
                        for fi, f in enumerate(CLOCKS):
                            out.append({"model": key, "system": system, "N": N, "spad_kb": spad, "scheme": sch,
                                        "tiling": pol, "bw_gbs": bw, "vec_mult": 1, "clock_ghz": f,
                                        "time_ms": round(1e3 * s["T"][h, si, 0, 0, bi, fi], 3),
                                        "energy_mj": round(1e3 * s["E"][h, si, 0, 0, fi], 4), "area_mm2": a,
                                        "dram_mb": round(s["D"][h, si, 0, 0] / 1e6, 1)})
    return out


# ---------------------------------------------------------------- designs


def _round(x, nd):
    x = np.asarray(x, dtype=float)
    return np.array([round(v, nd) for v in x.ravel()]).reshape(x.shape)


def _sel_arrays(b, level, margin):
    """Selection arrays of a bundle: times / DRAM-busy in seconds from values rounded to 3 decimals in ms (x margin),
    energies in mJ rounded to 4 decimals, all with axes (H, S2 scheme, S1 scheme, L, BW, F) (E without BW)."""
    out = {}
    for system in ("S2", "S1"):
        s = b[system]
        T = _round(1e3 * s["T"], 3)
        M = _round(1e3 * s["M"], 3)
        if margin != 1:
            T, M = T * margin, M * margin
        E = _round(1e3 * s["E"], 4)
        if level == "off":                          # no partner dependence: broadcast the partner axis
            T, M, E = (np.repeat(x, NS, axis=2) for x in (T, M, E))
        if system == "S1":                          # own axis = S1 scheme, partner = S2 scheme -> (S2, S1)
            T, M, E = (np.swapaxes(x, 1, 2) for x in (T, M, E))
        out[system] = (T / 1e3, M / 1e3, E)
    return out


def label(N, spad_kb, scheme, bw, tiling, l2=0):
    return DQ.label(N, spad_kb, scheme, 1, bw, tiling) + (f" L2 {l2:g} MB" if l2 else "")


def _boundary(s2, s1):
    return interface_format(SCHEMES[s2]) != interface_format(SCHEMES[s1])


def _terms(level, design, s2, s1, l2, used, fl2, fl1):
    if level == "off":
        return ""
    t = ["fill"]
    if fl2[0] > 0 or fl1[0] > 0:
        t.append("single-buffered operands")
    if l2 and used > 0:
        t.append(f"L2 {l2:g} MB")
    if design == CHIP:
        t.append("shared DRAM")
    if _boundary(s2, s1):
        t.append("boundary conversion")
    if level == "all":
        if fl2[1] > 0 or fl1[1] > 0:
            t.append("prefetch")
        if fl2[2] > 0 or fl1[2] > 0:
            t.append("on-chip int32")
    return "; ".join(t)


def _pareto(V):
    """Indices of the rows of V (n, d) not dominated (<= everywhere, < somewhere) by another row."""
    ok = np.isfinite(V).all(1)
    idx = np.flatnonzero(ok)
    W = V[idx]
    le = (W[:, None, :] <= W[None, :, :]).all(-1)
    lt = (W[:, None, :] < W[None, :, :]).any(-1)
    dom = (le & lt).any(0)
    return idx[~dom]


def _bundle_designs(space, key, opts, level, margin, l2_only=None, objective="area", supported=False):
    """supported: only the schemes with accuracy evidence (formats.SUPPORTED).
    l2_only: restrict the L2 size to this value (MB) in both design kinds (used by l2_curve.py); None = the sweep.
    objective: "area" = least area, then least average power (the main selection); "power" = least average power,
    then least area."""
    assert objective in ("area", "power"), objective
    use = [not supported or s in SUPPORTED for s in MEM_SCHEMES]
    b = space.bundles[(key, opts, level)]
    hws = b["hws"]
    Hn, L = len(hws), (1 if level == "off" else len(L2_GRID))
    l2s = (0,) if level == "off" else L2_GRID
    sel = _sel_arrays(b, level, margin)
    T2, M2, E2 = sel["S2"]
    T1, M1, E1 = sel["S1"]
    FL2, FL1 = b["S2"]["FL"], b["S1"]["FL"]
    used = space.l2_used.get((key, opts), np.zeros((NS, NS, len(L2_GRID))))
    # one chip with one engine: area (H, S2, S1, L, BW)
    AR = np.array([[[[[one_chip_area(N, spad, bw, l2, a, c) for bw in BWS] for l2 in l2s] for c in MEM_SCHEMES]
                    for a in MEM_SCHEMES] for N, spad, _ in hws])
    AR = np.where(np.logical_and.outer(use, use)[None, :, :, None, None], AR, np.inf)
    if l2_only is not None and level != "off":
        AR = np.where(np.array(l2s)[None, None, None, :, None] == l2_only, AR, np.inf)
    LG = np.array([[[engine_logic(N, a, c) for c in MEM_SCHEMES] for a in MEM_SCHEMES]
                   for N, spad, _ in hws])[:, :, :, None, None]
    m0 = RT.MODELS[key]
    out = []

    fronts = {}
    if level != "off":
        for (bi, bw), li, (i, s2), (j, s1) in itertools.product(enumerate(BWS), range(L), enumerate(MEM_SCHEMES),
                                                                enumerate(MEM_SCHEMES)):
            sides = []
            for T, M, E, own in ((T2, M2, E2, s2), (T1, M1, E1, s1)):
                ea = np.array([engine_area(N, spad, own) for N, spad, _ in hws])
                el = np.array([engine_logic(N, own) for N, spad, _ in hws])
                cols = [np.repeat(ea, len(CLOCKS)), T[:, i, j, li, bi].ravel(),
                        np.repeat(M[:, i, j, li, bi], len(CLOCKS)), E[:, i, j, li].ravel(), np.repeat(el, len(CLOCKS))]
                # the logic area is a front axis only when it changes the leakage (split rates); otherwise the
                # fronts (and so every tie) stay those of part 3
                V = np.stack(cols if SPLIT_LEAK else cols[:4], 1)
                if own == s2 and T is T2:       # S1's worst run grows with S2's DRAM share: a slower S2 can be better
                    V = np.column_stack([V, cols[2] / cols[1]])
                keep = _pareto(V)
                sides.append(([divmod(int(x), len(CLOCKS)) for x in keep],
                              tuple(np.stack(cols, 1)[keep, c] for c in range(5))))
            fronts[(bi, li, i, j)] = sides

    for point, m in DQ.operating_points(m0):
        P1, D1 = RT.s1_period(m), RT.s1_deadline(m)
        G2, G1 = T2[..., :, None], T1[..., None, :]                 # (H, A, B, L, BW, F2, F1)
        GE2, GE1 = E2[:, :, :, :, None, :, None], E1[:, :, :, :, None, None, :]
        ARg = AR[..., None, None]
        LGg = LG[..., None, None]

        def one_npu(k):
            p2 = k * P1
            ok = (G2 + G1 <= D1) if k == 1 else ((G1 <= D1) & (G2 / (k * P1) + G1 / P1 <= 1))
            ok = ok & np.isfinite(ARg)
            if not ok.any():
                return None
            a = np.where(ok, ARg, np.inf)
            pw_all = GE2 * 1e-3 / p2 + GE1 * 1e-3 / P1 + EP.leakage_w(EN, ARg, LGg)
            if objective == "power":
                pwo = np.where(ok, pw_all, np.inf)
                pw = np.where(pwo == pwo.min(), pwo, np.inf)
                h, i, j, li, bi, f2, f1 = np.unravel_index(np.argmin(np.where(pw < np.inf, a, np.inf)), pw.shape)
            else:
                pw = np.where(a == a.min(), pw_all, np.inf)
                h, i, j, li, bi, f2, f1 = np.unravel_index(np.argmin(pw), pw.shape)
            same = np.diagonal(ok[h, i, j, li, bi])
            pw1 = np.diagonal(pw_all[h, i, j, li, bi])
            N, spad, pol = hws[h]
            s2, s1 = MEM_SCHEMES[i], MEM_SCHEMES[j]
            both = s2 if s2 == s1 else f"{s2} / {s1}"
            l2 = l2s[li]
            return {"area_mm2": float(AR[h, i, j, li, bi]), "power_w": float(pw[h, i, j, li, bi, f2, f1]),
                    "power_one_clock_w": round(float(pw1[same].min()), 2) if same.any() else "",
                    "s2_ms": round(float(T2[h, i, j, li, bi, f2]) * 1e3, 3),
                    "s1_ms": round(float(T1[h, i, j, li, bi, f1]) * 1e3, 3),
                    "s2_ms_alone": "", "s1_ms_alone": "", "contention_rule": "",
                    "s2_clock_ghz": CLOCKS[f2], "s1_clock_ghz": CLOCKS[f1],
                    "s2_engine": label(N, spad, both, BWS[bi], pol, l2), "s1_engine": "same",
                    "s2_mj": float(E2[h, i, j, li, f2]), "s1_mj": float(E1[h, i, j, li, f1]),
                    "s2_scheme": s2, "s1_scheme": s1, "l2_mb": l2, "bw": BWS[bi],
                    "s2_dram_ms": round(float(M2[h, i, j, li, bi]) * 1e3, 3),
                    "s1_dram_ms": round(float(M1[h, i, j, li, bi]) * 1e3, 3),
                    "s2_engine_area_mm2": round(float(engine_area(N, spad, s2, s1)), 3), "s1_engine_area_mm2": 0.0,
                    "fl2": FL2[h, i], "fl1": FL1[h, j]}

        def two_npus(k):
            """Part 3a's two NPUs (level off): independent rows, each NPU its own bandwidth and PHY."""
            p2 = k * P1
            # S2 rows (H, A, BW, F), S1 rows (H, B, BW, F); level off: no partner dependence (index 0)
            t2, t1 = T2[:, :, 0, 0], T1[:, 0, :, 0]
            e2 = np.broadcast_to(E2[:, :, 0, 0][:, :, None, :], t2.shape)
            e1 = np.broadcast_to(E1[:, 0, :, 0][:, :, None, :], t1.shape)
            ar = np.array([[[round(DQ.pair_area(N, spad, bw, 1, s, s), 3) for bw in BWS] for s in MEM_SCHEMES]
                           for N, spad, _ in hws])[..., None]
            ar = np.broadcast_to(ar, t2.shape)
            lg = np.array([[[engine_logic(N, s) for bw in BWS] for s in MEM_SCHEMES] for N, spad, _ in hws])[..., None]
            lg = np.broadcast_to(lg, t2.shape)
            u = np.array(use)[None, :, None, None]
            ok2, ok1 = (t2 <= k * P1) & u, (t1 <= D1) & u
            if not ok2.any() or not ok1.any():
                return None
            arf, e2f, e1f, lgf = ar.ravel(), e2.ravel(), e1.ravel(), lg.ravel()
            if objective == "power":
                # the two NPUs are independent: each one's least power (its energy rate plus its leakage)
                q2 = np.where(ok2.ravel(), e2f * 1e-3 / p2 + EP.leakage_w(EN, arf, lgf), np.inf)
                q1 = np.where(ok1.ravel(), e1f * 1e-3 / P1 + EP.leakage_w(EN, arf, lgf), np.inf)
                s2i = np.flatnonzero(q2 <= q2.min() * (1 + 1e-12))
                s1i = np.flatnonzero(q1 <= q1.min() * (1 + 1e-12))
            else:
                s2i = np.flatnonzero((ok2 & (ar <= ar[ok2].min() + 1e-9)).ravel())
                s1i = np.flatnonzero((ok1 & (ar <= ar[ok1].min() + 1e-9)).ravel())
            a = arf[s2i][:, None] + arf[s1i][None, :]
            la = lgf[s2i][:, None] + lgf[s1i][None, :]
            pw = e2f[s2i][:, None] * 1e-3 / p2 + e1f[s1i][None, :] * 1e-3 / P1 + EP.leakage_w(EN, a, la)
            if objective == "power":
                i, j = np.unravel_index(np.argmin(np.where(pw <= pw.min() * (1 + 1e-12), a, np.inf)), pw.shape)
            else:
                pw = np.where(a <= a.min() + 1e-9, pw, np.inf)
                i, j = np.unravel_index(np.argmin(pw), pw.shape)
            h2, a2, b2, f2 = np.unravel_index(s2i[i], t2.shape)
            h1, a1, b1, f1 = np.unravel_index(s1i[j], t1.shape)
            (N2, sp2, pol2), (N1, sp1, pol1) = hws[h2], hws[h1]
            s2, s1 = MEM_SCHEMES[a2], MEM_SCHEMES[a1]
            return {"area_mm2": float(a[i, j]), "power_w": float(pw[i, j]), "power_one_clock_w": "",
                    "s2_ms": round(float(t2[h2, a2, b2, f2]) * 1e3, 3), "s1_ms": round(float(t1[h1, a1, b1, f1]) * 1e3, 3),
                    "s2_ms_alone": "", "s1_ms_alone": "", "contention_rule": "",
                    "s2_clock_ghz": CLOCKS[f2], "s1_clock_ghz": CLOCKS[f1],
                    "s2_engine": label(N2, sp2, s2, BWS[b2], pol2), "s1_engine": label(N1, sp1, s1, BWS[b1], pol1),
                    "s2_mj": float(e2[h2, a2, b2, f2]), "s1_mj": float(e1[h1, a1, b1, f1]),
                    "s2_scheme": s2, "s1_scheme": s1, "l2_mb": 0, "bw": f"{BWS[b2]:g}/{BWS[b1]:g}",
                    "s2_dram_ms": round(float(M2[h2, a2, 0, 0, b2]) * 1e3, 3),
                    "s1_dram_ms": round(float(M1[h1, 0, a1, 0, b1]) * 1e3, 3),
                    "s2_engine_area_mm2": round(float(engine_area(N2, sp2, s2)), 3),
                    "s1_engine_area_mm2": round(float(engine_area(N1, sp1, s1)), 3),
                    "fl2": FL2[h2, a2], "fl1": FL1[h1, a1]}

        def chip(k):
            p2 = k * P1
            best = None
            for (bi, bw), (li, l2), (i, s2), (j, s1) in itertools.product(enumerate(BWS), enumerate(l2s),
                                                                         enumerate(MEM_SCHEMES), enumerate(MEM_SCHEMES)):
                if (l2_only is not None and l2 != l2_only) or not (use[i] and use[j]):
                    continue
                c2, c1 = fronts[(bi, li, i, j)]
                if not len(c2) or not len(c1):
                    continue
                A2, t2, m2, e2, L2e = (x[:, None] for x in c2[1])
                A1, t1, m1, e1, L1e = (x[None, :] for x in c1[1])
                t1s = CT.s1_time_worst(t1, m1, t2, m2)
                t2s = CT.s2_time_stretched(t2, m2, m1, P1)
                ok = (t1s <= D1) & (t2s <= p2)
                if not ok.any():
                    continue
                area = np.round(A2 + A1 + phy_mm2(bw) + l2 * H.EN["sram_mm2_per_mb"], 3)
                a = np.where(ok, area, np.inf)
                pw_all = np.where(ok, e2 * 1e-3 / p2 + e1 * 1e-3 / P1 + EP.leakage_w(EN, area, L2e + L1e), np.inf)
                if objective == "power":
                    # least power lies on the fronts: power grows with engine area and energy, both front axes
                    pmin = pw_all.min()
                    if best is not None and pmin > best[0]:
                        continue
                    x, y = np.unravel_index(np.argmin(np.where(pw_all == pmin, a, np.inf)), a.shape)
                    cand = (float(pmin), float(a[x, y]))
                else:
                    amin = a.min()
                    if best is not None and amin > best[0]:
                        continue
                    pw = np.where(a == amin, pw_all, np.inf)
                    x, y = np.unravel_index(np.argmin(pw), pw.shape)
                    cand = (amin, float(pw[x, y]))
                if best is None or cand < best[:2]:
                    best = cand + ((bi, li, i, j, c2[0][x], c1[0][y], float(t2s[x, y]), float(t1s[x, y])),)
            if best is None:
                return None
            if objective == "power":
                best = (best[1], best[0], best[2])
            bi, li, i, j, (h2, f2), (h1, f1), t2s, t1s = best[2]
            (N2, sp2, pol2), (N1, sp1, pol1) = hws[h2], hws[h1]
            s2, s1, bw, l2 = MEM_SCHEMES[i], MEM_SCHEMES[j], BWS[bi], l2s[li]
            e2u = (N2, sp2, 1, *_units(s2))
            e1u = (N1, sp1, 1, *_units(s1))
            area = round(H.chip_area([e2u, e1u], bw, l2), 3)
            return {"area_mm2": area, "power_w": best[1], "power_one_clock_w": "",
                    "s2_ms": round(t2s * 1e3, 3), "s1_ms": round(t1s * 1e3, 3),
                    "s2_ms_alone": round(float(T2[h2, i, j, li, bi, f2]) * 1e3, 3),
                    "s1_ms_alone": round(float(T1[h1, i, j, li, bi, f1]) * 1e3, 3),
                    "contention_rule": CT.DEFAULT_RULE,
                    "s2_clock_ghz": CLOCKS[f2], "s1_clock_ghz": CLOCKS[f1],
                    "s2_engine": label(N2, sp2, s2, bw, pol2, l2), "s1_engine": label(N1, sp1, s1, bw, pol1, l2),
                    "s2_mj": float(E2[h2, i, j, li, f2]), "s1_mj": float(E1[h1, i, j, li, f1]),
                    "s2_scheme": s2, "s1_scheme": s1, "l2_mb": l2, "bw": bw,
                    "s2_dram_ms": round(float(M2[h2, i, j, li, bi]) * 1e3, 3),
                    "s1_dram_ms": round(float(M1[h1, i, j, li, bi]) * 1e3, 3),
                    "s2_engine_area_mm2": round(float(engine_area(N2, sp2, s2)), 3),
                    "s1_engine_area_mm2": round(float(engine_area(N1, sp1, s1)), 3),
                    "fl2": FL2[h2, i], "fl1": FL1[h1, j]}

        for k in RT.k_values(m):
            designs = {}
            if k == 1:
                designs[ONE_K1] = one_npu(1)
            else:
                designs[ONE_K] = one_npu(k)
                if level == "off":
                    designs[TWO_NPU] = two_npus(k)
                else:
                    designs[CHIP] = chip(k)
            for design, d in designs.items():
                r = {"model": m["name"], "point": point, "k": k, "reuse": m["reuse"], "design": design,
                     "budget_ms": round(1e3 * D1), "level": level, "options": "+".join(opts)}
                if d is None:
                    out.append({**r, "feasible": False})
                    continue
                s2, s1, l2 = d["s2_scheme"], d["s1_scheme"], d["l2_mb"]
                u = float(used[SID[s2], SID[s1], L2_GRID.index(l2)]) if l2 else 0.0
                link = ST.interface_bytes(key, s2) / (k * P1) / 1e6
                fl2, fl1 = d.pop("fl2"), d.pop("fl1")
                bw = d.pop("bw")
                out.append({**r, "feasible": True, "area_mm2": round(d["area_mm2"], 2), "power_w": round(d["power_w"], 2),
                            "power_one_clock_w": d["power_one_clock_w"], "s2_ms": d["s2_ms"], "s1_ms": d["s1_ms"],
                            "s2_ms_alone": d["s2_ms_alone"], "s1_ms_alone": d["s1_ms_alone"],
                            "contention_rule": d["contention_rule"], "s2_clock_ghz": d["s2_clock_ghz"],
                            "s1_clock_ghz": d["s1_clock_ghz"], "s2_engine": d["s2_engine"],
                            "s1_engine": d["s1_engine"], "s2_mj": d["s2_mj"], "s1_mj": d["s1_mj"],
                            "link_mb_s": "" if design == CHIP else round(link, 3), "s2_scheme": s2, "s1_scheme": s1, "vec_mult": 1,
                            "bw_gbs": bw, "l2_mb": l2, "l2_mb_used": round(u, 3),
                            "l2_items": space.l2_names.get((key, opts, s2, s1, l2), "") if l2 else "",
                            "s2_dram_ms": d["s2_dram_ms"], "s1_dram_ms": d["s1_dram_ms"],
                            "s2_engine_area_mm2": d["s2_engine_area_mm2"], "s1_engine_area_mm2": d["s1_engine_area_mm2"],
                            "phy_mm2": round(phy_mm2(bw), 3) if design != TWO_NPU else
                            round(sum(phy_mm2(float(x)) for x in str(bw).split("/")), 3),
                            "l2_area_mm2": round(l2 * H.EN["sram_mm2_per_mb"], 3),
                            "terms": _terms(level, design, s2, s1, l2, u, fl2, fl1)})
    return out


def best_designs(space, l2_only=None, keys=None, levels=None, objective="area", supported=False, margin=None):
    """Least-area (objective "area") or least-power ("power") feasible designs per (model, options, level) x
    operating point x k x kind. l2_only / keys / levels restrict the L2 size, the models and the levels;
    supported keeps only the schemes with accuracy evidence; margin (default DSE_TIME_MARGIN, else 1) multiplies
    every predicted time."""
    margin = float(os.environ.get("DSE_TIME_MARGIN", 1)) if margin is None else margin
    out = []
    for key, opts, level in space.bundles:
        if (keys is not None and key not in keys) or (levels is not None and level not in levels):
            continue
        out += _bundle_designs(space, key, opts, level, margin, l2_only, objective, supported)
    return out


_SPACE = None          # the swept space, inherited by the forked workers of select


def _select_job(kw):
    return best_designs(_SPACE, **kw)


def select(space, variants):
    """[best_designs(space, **kw) for kw in variants], one process per variant (the selections are independent)."""
    global _SPACE
    _SPACE = space
    workers = min(len(variants), int(os.environ.get("DSE_WORKERS", max(1, (os.cpu_count() or 2) - 2))))
    try:
        if workers < 2:
            return [_select_job(kw) for kw in variants]
        with mp.get_context("fork").Pool(workers) as pool:
            return pool.map(_select_job, variants, chunksize=1)
    finally:
        _SPACE = None


def worst_window(d, key):
    """Largest DRAM share of S2 in a window as long as one S1 run, on a two-engine design row (S2's kernels in order;
    no L2 credit). dse_mem uses S2's average share (contention.s1_time_worst); this column shows the difference."""
    N, mb, pol = re.match(r"(\d+)x\d+ .* vec x1 (\d+) MB [\d.]+ GB/s (\w+)", d["s2_engine"]).groups()
    hw = CM.Hardware(int(N), int(mb) * 2 ** 20 // int(N), d["bw_gbs"], d["s2_clock_ghz"], DQ.elem_bytes(d["s2_scheme"]),
                     pol, {}, False)
    prm, cyc = params(d["level"]), hw.freq_ghz * 1e6
    stages = {}
    for r in HI.kernel_rows(key, "S2", d["s2_scheme"], hw, prm, HI.LEVELS[d["level"]]):
        t = HI.row_cycles(r, hw, prm) / cyc
        stages.setdefault(r["stage"], (r["reps"], []))[1].append((t, min(t, r["bytes"] / (r["eta"] * hw.bw_gbs * 1e6))))
    seq = np.array([x for reps, ks in stages.values() for x in ks * int(reps)])
    t, m = (np.concatenate([[0.0], np.cumsum(c)]) for c in seq.T)
    w = d["s1_ms"]
    if t[-1] <= w:
        return float(m[-1] / w)
    s = np.concatenate([t[t + w <= t[-1]], t[t >= w] - w])
    return float((np.interp(s + w, t, m) - np.interp(s, t, m)).max() / w)


def add_worst_window(designs):
    """Column s2_dram_share_worst on the feasible two-engine rows without a workload option and without an L2."""
    keys = {m["name"]: k for k, m in RT.MODELS.items()}
    for d in designs:
        if d["design"] == CHIP and d["feasible"] and not d["options"] and not d["l2_mb"]:
            d["s2_dram_share_worst"] = round(worst_window(d, keys[d["model"]]), 3)
    return designs


FAMILY = {ONE_K1: ONE_K1, ONE_K: ONE_K, TWO_NPU: CHIP, CHIP: CHIP}


def ablation(designs):
    """Per model, point, k and kind: the least area at off / checked / all and the terms at the winners (main rows;
    the two-engine kind compares with off's "two NPUs, S2 every k", separate DRAMs)."""
    rows = {}
    for d in designs:
        if d["options"]:
            continue
        kk = (d["model"], d["point"], d["k"], FAMILY[d["design"]])
        r = rows.setdefault(kk, {"model": d["model"], "point": d["point"], "k": d["k"], "design": kk[3],
                                 "budget_ms": d["budget_ms"]})
        lv = d["level"]
        if lv == "off":
            r["design_off"] = d["design"]
        r[f"area_{lv}"] = d["area_mm2"] if d["feasible"] else ""
        r[f"schemes_{lv}"] = (d["s2_scheme"] if d["s2_scheme"] == d["s1_scheme"]
                              else f"{d['s2_scheme']} / {d['s1_scheme']}") if d["feasible"] else ""
        if lv != "off":
            r[f"l2_mb_{lv}"] = d.get("l2_mb", "") if d["feasible"] else ""
            r[f"terms_{lv}"] = d.get("terms", "") if d["feasible"] else ""
    cols = ["model", "point", "k", "design", "design_off", "budget_ms", "area_off", "area_checked", "area_all",
            "schemes_off", "schemes_checked", "schemes_all", "l2_mb_checked", "l2_mb_all", "terms_checked", "terms_all"]
    return [{c: r.get(c, "") for c in cols} for r in rows.values()]


def objective_table(by_area, by_power):
    """One row per main (no workload option) model, point, k, kind and level: the least-area design and the
    least-power design side by side (area, power, L2, DRAM bandwidth, schemes, clocks)."""
    def key(d):
        return (d["model"], d["point"], d["k"], d["design"], d["level"])
    pw = {key(d): d for d in by_power if not d["options"]}
    out = []
    for d in by_area:
        if d["options"]:
            continue
        q = pw[key(d)]
        r = {"model": d["model"], "point": d["point"], "k": d["k"], "design": d["design"], "level": d["level"],
             "budget_ms": d["budget_ms"]}
        for tag, x in (("area_obj", d), ("power_obj", q)):
            ok = x["feasible"]
            sch = "" if not ok else (x["s2_scheme"] if x["s2_scheme"] == x["s1_scheme"]
                                     else f"{x['s2_scheme']} / {x['s1_scheme']}")
            r.update({f"{tag}_area_mm2": x["area_mm2"] if ok else "", f"{tag}_power_w": x["power_w"] if ok else "",
                      f"{tag}_l2_mb": x["l2_mb"] if ok else "", f"{tag}_bw_gbs": x["bw_gbs"] if ok else "",
                      f"{tag}_schemes": sch if ok else "",
                      f"{tag}_clocks_ghz": f"{x['s2_clock_ghz']}/{x['s1_clock_ghz']}" if ok else "",
                      f"{tag}_engines": f"{x['s2_engine']} | {x['s1_engine']}" if ok else ""})
        out.append(r)
    return out


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    it = iter(rows)
    first = next(it, None)
    with (OUT / name).open("w", newline="") as fh:
        if first is None:
            return
        if isinstance(rows, list):
            keys = list(dict.fromkeys(k for r in rows for k in r))
        else:
            keys = list(first)
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerow(first)
        for r in it:
            w.writerow(r)


def space_sizes():
    """Points of the single-engine sweep per model, operating point, level and system (spec A6); the partner scheme
    is the other system's scheme on the same chip."""
    rows = []
    for key, m in RT.MODELS.items():
        for point, _ in DQ.operating_points(m):
            for lv in LEVEL_NAMES:
                dims = {"array": len(ARRAYS), "scratchpad": len(SPAD_KB), "scheme": len(MEM_SCHEMES),
                        "partner scheme": 1 if lv == "off" else len(MEM_SCHEMES), "tiling": len(LEVEL_POLICIES[lv]),
                        "bandwidth": len(BWS), "L2": 1 if lv == "off" else len(L2_GRID), "clock": len(CLOCKS)}
                for system in ("S2", "S1"):
                    rows += DS.size_rows(f"dse_mem.py level {lv}", m["name"], point, system, dims)
    return rows


def main():
    t0 = time.time()
    space = sweep(option_sets=OPTION_SETS)
    t1 = time.time()
    designs, supported, margin10, supported10, designs_pw, supported_pw = select(space, [
        {}, {"supported": True}, {"margin": 1.1}, {"supported": True, "margin": 1.1}, {"objective": "power"},
        {"supported": True, "objective": "power"}])
    print(f"  designs: {time.time() - t1:.0f} s", flush=True)
    write("designs.csv", add_worst_window(designs))
    write("designs_supported.csv", add_worst_window(supported))
    write("designs_margin10.csv", margin10)
    write("designs_supported_margin10.csv", supported10)
    DS.write_sizes(OUT / "space_size.csv", space_sizes())
    abl = ablation(designs)
    write("ablation.csv", abl)
    write("ablation_supported.csv", ablation(supported))
    write("designs_power.csv", designs_pw)
    write("designs_supported_power.csv", supported_pw)
    write("objective_supported.csv", objective_table(supported, supported_pw))
    obj = objective_table(designs, designs_pw)
    write("objective.csv", obj)
    t2 = time.time()
    write("space.csv", space)
    print(f"  space.csv: {time.time() - t2:.0f} s", flush=True)
    shown = {m["k_trained"] for m in RT.MODELS.values()} | {1, 8}
    print(f"\n{'model':17s} {'point':24s} {'k':>2s} {'design':34s} {'off':>7s} {'checked':>7s} {'all':>7s} "
          f"{'L2 c/a':>7s}  terms at all")
    for r in abl:
        if r["k"] not in shown:
            continue
        f = lambda v: f"{v:7.2f}" if v != "" else "    inf"
        print(f"{r['model']:17.17s} {r['point']:24.24s} {r['k']:2d} {r['design']:34s} {f(r['area_off'])} "
              f"{f(r['area_checked'])} {f(r['area_all'])} {str(r['l2_mb_checked']):>3s}/{str(r['l2_mb_all']):3s}  "
              f"{r['terms_all']}")
    print("\noptions (level all):")
    for d in designs:
        if d["options"] and d["k"] in shown:
            a = f"{d['area_mm2']:7.2f}" if d["feasible"] else "    inf"
            print(f"{d['model']:17.17s} {d['point']:24.24s} {d['k']:2d} {d['design']:34s} {a}  {d['options']}")
    print("\nleast area against least power (main rows, feasible): designs with an L2")
    for lv in ("checked", "all"):
        rows = [r for r in obj if r["level"] == lv and r["area_obj_area_mm2"] != ""]
        na = sum(1 for r in rows if r["area_obj_l2_mb"] not in ("", 0))
        npw = sum(1 for r in rows if r["power_obj_l2_mb"] not in ("", 0))
        print(f"  {lv:8s} {len(rows)} designs: L2 in {na} (least area), {npw} (least power)")
    print(f"\ntotal {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
