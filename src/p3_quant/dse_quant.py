#!/usr/bin/env python3
"""Design sweep over quantization schemes (part 3a, host).

The part-2 sweep (src/p2_dse/dse.py) with the precision knob replaced by a quantization scheme (formats.SCHEMES) and
one more knob, the vector-unit width:
  array N, scratchpad, DRAM bandwidth, clock, tiling   dse.ARRAYS, SPAD_KB, BWS, CLOCKS, POLICIES (same grids)
  scheme                                                every entry of formats.SCHEMES (all swept)
  vec_mult                                              vector lanes = vec_mult x N, vec_mult in VEC_MULTS
Kernels come from stages.stage_kernels_q (formats on every buffer, conversion ops). Hardware follows dse.py:
Hardware(N, spad_kb << 10, ..., preload_free = False), default dataflow; elem_bytes is the uniform format's bytes for
fp32 / bf16 / "int8 (part 2)" (the kernels then cost exactly what part 2 costs) and 2 otherwise (unused there: every
buffer has its own format).

Each kernel is costed once per (model, system, N, scratchpad, scheme, tiling) at vector width N (kernel_arrays,
run in parallel); the vector width enters in closed form: a vector or copy kernel's compute divides by vec_mult, a
flash-attention kernel's vector part per tile pair divides by vec_mult (cost_model._attention_parts), GEMM / bmm
compute does not change. Bandwidth and clock enter as in dse.system_time: time = sum_k reps_k (max(compute_k / f,
bytes_k / (eta_k BW)) + lat_k / f). Energy (hw_cost.system_energy_q) does not depend on bandwidth or vector width;
its clock dependence is V(f)^2 on the dynamic part, so it is computed once at 1 GHz and split into dynamic and DRAM
energy. Area: hw_cost.npu_area with the scheme's MAC formats, rescale unit and dequantizer.

Designs (best_designs): the three kinds and constraints of dse.py, for five scheme sets (SCHEME_SETS):
  "all schemes, mixing"        every scheme except "int8 (part 2)"; one NPU may run S2 and S1 under different
                               schemes and then carries the union of their MAC formats and units (pair_area); a
                               union without a PE area (fp32 with any other format, e.g. fp32 + bf16) is not offered
  "all schemes, one per NPU"   the same schemes; one NPU runs one scheme for both systems
  "supported schemes, mixing"  only the schemes with accuracy evidence on VLAs (formats.SUPPORTED)
  "part 2 (no conversions)"    fp32, bf16, int8 (part 2), vec_mult 1 = part 2's "int8 allowed"
                               ("int8 (part 2)", every tensor int8 without conversions, is the reference only and
                               appears in this set alone)
  "bf16 at least"              fp32, bf16, vec_mult 1 = part 2's "bf16 at least"
Two NPUs: each engine has its own scheme, vector width and knobs (the two "all schemes" sets give the same design).
The one-NPU hardware key is (N, scratchpad, tiling, bandwidth, vec_mult) (plus the scheme when not mixing); the two
systems may use different clocks, as in part 2. Ties: least area, then least average power (S2 energy per k P1 + S1
energy per P1 + leakage x area). link_mb_s = stages.interface_bytes(model, S2 scheme) / (k P1) / 1e6.
designs.csv has the columns of results/p2_dse/designs.csv (precisions renamed scheme_set) plus s2_scheme, s1_scheme
and vec_mult (for two NPUs with different widths: "S2/S1", e.g. "2/1"). Engine labels read
"64x64 W8A8 static attn-int8 rescale-vector vec x2 2 MB 51.2 GB/s min_traffic"; a mixed one-NPU label names both
schemes as "S2 scheme / S1 scheme".

No knob value is pruned. space.csv holds every swept row (one per model, system, N, scratchpad, scheme, tiling,
bandwidth, vec_mult, clock). DSE_WORKERS (environment) sets the number of processes (default: CPUs - 2).

  python3 src/p3_quant/dse_quant.py
  -> results/p3_quant/space.csv     every (model, system, knobs): time, energy, area
     results/p3_quant/designs.csv   least-area feasible design per scheme set x model x operating point x k x design
     results/p3_quant/designs_margin10.csv   the same with every predicted time 10% longer
"""
import csv
import itertools
import multiprocessing as mp
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "p2_dse"), str(ROOT / "common")]
import cost_model as CM  # noqa: E402
import dse  # noqa: E402
import energy as EP  # noqa: E402
import dse_space as DS  # noqa: E402
import hw_cost as H  # noqa: E402
import realtime as RT  # noqa: E402
import stages as ST  # noqa: E402
from formats import FORMAT_BYTES, SCHEMES, SUPPORTED  # noqa: E402

OUT = ROOT.parent / "results" / os.environ.get("QUANT_OUT", "p3_quant")
ARRAYS, SPAD_KB, BWS, CLOCKS, POLICIES = dse.ARRAYS, dse.SPAD_KB, dse.BWS, dse.CLOCKS, dse.POLICIES
VEC_MULTS = (1, 2, 4)
ALL = tuple(s for s in SCHEMES if s != "int8 (part 2)")      # int8 (part 2) is the no-conversion reference
SCHEME_SETS = {"all schemes, mixing": (ALL, True),
               "all schemes, one per NPU": (ALL, False),
               "supported schemes, mixing": (SUPPORTED, True),
               "part 2 (no conversions)": (("fp32", "bf16", "int8 (part 2)"), False),
               "bf16 at least": (("fp32", "bf16"), False)}
SET_VECS = {"part 2 (no conversions)": (1,), "bf16 at least": (1,)}


def elem_bytes(scheme):
    u = SCHEMES[scheme].uniform
    return FORMAT_BYTES[u] if u else 2


# ---------------------------------------------------------------- per-kernel arrays


_ARRS = {}
_PRM = []


def _prm():
    if not _PRM:
        _PRM.append(CM.load_params())
    return _PRM[0]


def _compute_arrays(key, system, N, spad_kb, scheme, policy):
    """Per-kernel arrays of one system at vector width N: (fixed compute, vector compute, flash pairs, flash array
    cycles per pair, flash vector cycles per pair, bytes, eta, reps, lat, dynamic J at 1 GHz, DRAM J, DRAM bytes);
    the last three are totals of one run."""
    prm = _prm()
    hw = CM.Hardware(N, spad_kb << 10, 1.0, 1.0, elem_bytes(scheme), policy, {}, False)
    cols = [[] for _ in range(9)]
    kr = []
    dram = 0.0
    systems = RT.stage_systems(key)
    for st, (ks, mult) in ST.stage_kernels_q(key, scheme).items():
        if systems[st] != system:
            continue
        for k in ks:
            c = CM.kernel_cost(k, hw, prm)
            fixed = vec = pairs = arr = av = 0.0
            if k.kind in ("gemm", "bmm"):
                fixed = c["compute"]
            elif k.kind == "attention":
                arr, av, _, _ = CM._attention_parts(k, hw, prm)
                d = k.dims
                pairs = d["B"] * d["H"] * -(-d["L"] // N) * -(-d["S"] // N)
            else:
                vec = c["compute"]
            for col, v in zip(cols, (fixed, vec, pairs, arr, av, c["bytes"], CM.kernel_eta(k, prm), mult,
                                     CM.kernel_lat(k, prm))):
                col.append(v)
            kr.append((k, mult))
            dram += mult * c["bytes"]
    e1 = H.system_energy_q(kr, SCHEMES[scheme], N, 1.0, hw, prm)
    dram_j = dram * dse.EN["dram_pj_per_byte"] * 1e-12
    return tuple(np.array(c, dtype=float) for c in cols) + (e1 - dram_j, dram_j, dram)


def kernel_arrays(key, system, N, spad_kb, scheme, policy):
    """Cached _compute_arrays (sweep fills the cache in parallel)."""
    k = (key, system, N, spad_kb, scheme, policy)
    if k not in _ARRS:
        _ARRS[k] = _compute_arrays(*k)
    return _ARRS[k]


def _compute(arrs, vec_mult):
    fixed, vec, pairs, arr, av = arrs[:5]
    a = av / vec_mult
    return fixed + vec / vec_mult + pairs * (arr + a - _prm().overlap * np.minimum(arr, a))


def system_time(arrs, bw, f, vec_mult=1):
    """Seconds of one run: dse.system_time with the compute of vector width vec_mult x N."""
    comp = _compute(arrs, vec_mult)
    byts, eta, w, lat = arrs[5:9]
    return dse.system_time((comp, byts, eta, w, None, lat), bw, f)


def system_energy(arrs, f):
    """Joules of one run at clock f (= hw_cost.system_energy_q)."""
    dyn, dram_j = arrs[9], arrs[10]
    return dyn * (RT.volt(f) / RT.volt(1.0)) ** 2 + dram_j


def _job(args):
    out = {}
    for system in ("S2", "S1"):
        arrs = _compute_arrays(*args[:1], system, *args[1:])
        times = {}
        for vm in VEC_MULTS:
            comp = _compute(arrs, vm)
            a = (comp, arrs[5], arrs[6], arrs[7], None, arrs[8])
            for bw, f in itertools.product(BWS, CLOCKS):
                times[(bw, vm, f)] = dse.system_time(a, bw, f)
        out[system] = (arrs, times)
    return args, out


# ---------------------------------------------------------------- area


@lru_cache(maxsize=None)
def pair_area(N, spad_kb, bw, vec_mult, s2, s1):
    """mm2 of one NPU that runs S2 under scheme s2 and S1 under s1 (union of MAC formats and units), or None when
    no PE covers the union."""
    a, b = SCHEMES[s2], SCHEMES[s1]
    try:
        return H.npu_area(N, spad_kb, bw, vec_mult, a.mac_formats | b.mac_formats, a.rescale_unit or b.rescale_unit,
                          a.dequantizer or b.dequantizer)
    except ValueError:
        return None


@lru_cache(maxsize=None)
def _logic_r(N, vec_mult, s2, s1):
    """mm2 of logic of pair_area's NPU (energy.leakage_w), inf when no PE covers the union."""
    a, b = SCHEMES[s2], SCHEMES[s1]
    try:
        return H.npu_logic(N, vec_mult, a.mac_formats | b.mac_formats, a.rescale_unit or b.rescale_unit,
                           a.dequantizer or b.dequantizer)
    except ValueError:
        return np.inf


@lru_cache(maxsize=None)
def _area_r(N, spad_kb, bw, vec_mult, s2, s1):
    a = pair_area(N, spad_kb, bw, vec_mult, s2, s1)
    return np.inf if a is None else round(a, 3)


# ---------------------------------------------------------------- sweep


def sweep(models=None):
    """One row per model, system, N, spad_kb, scheme, tiling, bw, vec_mult, clock (time_ms, energy_mj, area_mm2,
    dram_mb). `models`: subset of realtime.MODELS keys (default all)."""
    models = list(models or RT.MODELS)
    for key in models:                              # load once in the parent; forked workers share them
        for s in SCHEMES:
            ST.stage_kernels_q(key, s)
    jobs = [(key, N, spad, s, pol) for key in models
            for N, spad, s, pol in itertools.product(ARRAYS, SPAD_KB, SCHEMES, POLICIES)]
    workers = int(os.environ.get("DSE_WORKERS", max(1, (os.cpu_count() or 2) - 2)))
    res = {}
    t0 = time.time()
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            for i, (args, out) in enumerate(pool.imap_unordered(_job, jobs, chunksize=2)):
                res[args] = out
                if (i + 1) % 500 == 0:
                    print(f"  {i + 1}/{len(jobs)} kernel arrays, {time.time() - t0:.0f} s", flush=True)
    else:
        for args in jobs:
            res[args] = _job(args)[1]
    rows = []
    for key in models:
        for system in ("S2", "S1"):
            for N, spad, s, pol in itertools.product(ARRAYS, SPAD_KB, SCHEMES, POLICIES):
                arrs, times = res[(key, N, spad, s, pol)][system]
                _ARRS[(key, system, N, spad, s, pol)] = arrs
                en = {f: round(1e3 * system_energy(arrs, f), 4) for f in CLOCKS}
                dram_mb = round(arrs[11] / 1e6, 1)
                for bw, vm in itertools.product(BWS, VEC_MULTS):
                    a = round(pair_area(N, spad, bw, vm, s, s), 3)
                    for f in CLOCKS:
                        rows.append({"model": key, "system": system, "N": N, "spad_kb": spad, "scheme": s,
                                     "tiling": pol, "bw_gbs": bw, "vec_mult": vm, "clock_ghz": f,
                                     "time_ms": round(1e3 * times[(bw, vm, f)], 3), "energy_mj": en[f],
                                     "area_mm2": a, "dram_mb": dram_mb})
    print(f"  swept {len(models)} models: {len(rows)} rows, {time.time() - t0:.0f} s", flush=True)
    return rows


# ---------------------------------------------------------------- designs


def label(N, spad_kb, scheme, vec_mult, bw, tiling):
    return f"{N}x{N} {scheme} vec x{vec_mult} {spad_kb * N // 1024} MB {bw:g} GB/s {tiling}"


def _row_label(r):
    return label(r["N"], r["spad_kb"], r["scheme"], r["vec_mult"], r["bw_gbs"], r["tiling"])


def _margin(space, margin=None):
    """`margin` (default: DSE_TIME_MARGIN, else 1) multiplies every time."""
    margin = float(os.environ.get("DSE_TIME_MARGIN", 1)) if margin is None else margin
    return space if margin == 1 else [{**r, "time_ms": r["time_ms"] * margin} for r in space]


def best_by_scheme(space):
    """Least-area designs with every NPU on one single scheme (the schemes of "all schemes, one per NPU" and the
    part-2 int8 reference, which keeps the part-2 vector width of 1), through the same selection."""
    space, out = _margin(space), []
    for sch in SCHEMES:
        vecs = {1} if sch == "int8 (part 2)" else set(VEC_MULTS)
        rows = [r for r in space if r["scheme"] == sch and r["vec_mult"] in vecs]
        out += [{"scheme": sch, **d} for d in _best(rows, False)]
    return out


def best_by_vec(space, schemes=ALL):
    """Least-area designs with mixing over `schemes` and the vector width fixed to 1, 2 or 4 on every NPU."""
    space, out = _margin(space), []
    for v in VEC_MULTS:
        rows = [r for r in space if r["scheme"] in set(schemes) and r["vec_mult"] == v]
        out += [{"vec_mult_fixed": v, **d} for d in _best(rows, True)]
    return out


def best_designs(space, margin=None):
    """Least-area designs per scheme set."""
    space = _margin(space, margin)
    out = []
    for name, (schemes, mixing) in SCHEME_SETS.items():
        allowed, vecs = set(schemes), set(SET_VECS.get(name, VEC_MULTS))
        rows = [r for r in space if r["scheme"] in allowed and r["vec_mult"] in vecs]
        out += [{"scheme_set": name, **d} for d in _best(rows, mixing)]
    return out


def _cols(rows):
    c = {k: np.array([r[k] for r in rows]) for k in ("time_ms", "energy_mj", "area_mm2", "clock_ghz")}
    c["t"] = c["time_ms"] / 1e3
    c["logic"] = np.array([_logic_r(r["N"], r["vec_mult"], r["scheme"], r["scheme"]) for r in rows])
    return c


def _groups(rows, mixing):
    """{hardware key: [row indices]} in order of first appearance."""
    g = {}
    for i, r in enumerate(rows):
        hw = (r["N"], r["spad_kb"], r["tiling"], r["bw_gbs"], r["vec_mult"]) + (() if mixing else (r["scheme"],))
        g.setdefault(hw, []).append(i)
    return g


COMMON_D1 = 0.1        # s: the deadline shared by every model (part 3a comparison across models)


def operating_points(m):
    """dse.operating_points plus a common 100 ms deadline for the chunk (RTC) models: s = COMMON_D1 / dt, when no
    point has that s yet (GR00T's 10 Hz target already is s = 3). RoboDual (50 ms) and TIC-VLA (100 ms) keep their
    own period."""
    pts = dse.operating_points(m)
    if "H" in m:
        s = round(COMMON_D1 / m["dt"])
        if all(mp["s"] != s for _, mp in pts):
            pts.append((f"s = {s} (100 ms, common)", {**m, "s": s}))
    return pts


def _best(space, mixing):
    by = {}
    for r in space:
        by.setdefault((r["model"], r["system"]), []).append(r)
    out = []
    for key, m0 in RT.MODELS.items():
        if (key, "S2") not in by:
            continue
        rows2, rows1 = by[(key, "S2")], by[(key, "S1")]
        c2, c1 = _cols(rows2), _cols(rows1)
        g2, g1 = _groups(rows2, mixing), _groups(rows1, mixing)
        hws = list(g1)
        I1 = np.array([g1[h] for h in hws])                           # (G, n) S1 rows per hardware key
        I2 = np.array([g2[h] for h in hws])
        sch2 = np.array([r["scheme"] for r in rows2])[I2]
        sch1 = np.array([r["scheme"] for r in rows1])[I1]
        if mixing:                                                    # (G, n2, n1) area of each S2 x S1 pair
            names = sorted(set(sch2.flat) | set(sch1.flat))
            sid = {s: n for n, s in enumerate(names)}
            to2, to1 = np.vectorize(sid.get)(sch2), np.vectorize(sid.get)(sch1)
            tbl = {}
            for h in hws:
                if h[:2] + h[3:5] not in tbl:
                    tbl[h[:2] + h[3:5]] = np.array([[_area_r(h[0], h[1], h[3], h[4], a, b) for b in names]
                                                     for a in names])
            AR = np.stack([tbl[h[:2] + h[3:5]][to2[g]][:, to1[g]] for g, h in enumerate(hws)])
            tbl_l = {}
            for h in hws:
                if (h[0], h[4]) not in tbl_l:
                    tbl_l[(h[0], h[4])] = np.array([[_logic_r(h[0], h[4], a, b) for b in names] for a in names])
            LG = np.stack([tbl_l[(h[0], h[4])][to2[g]][:, to1[g]] for g, h in enumerate(hws)])
        else:
            AR = np.broadcast_to(c1["area_mm2"][I1][:, None, :], (len(hws), I2.shape[1], I1.shape[1]))
            LG = np.broadcast_to(c1["logic"][I1][:, None, :], AR.shape)
        T2, T1 = c2["t"][I2][:, :, None], c1["t"][I1][:, None, :]
        E2, E1 = c2["energy_mj"][I2][:, :, None], c1["energy_mj"][I1][:, None, :]
        F2, F1 = c2["clock_ghz"][I2][:, :, None], c1["clock_ghz"][I1][:, None, :]
        for point, m in operating_points(m0):
            P1, D1 = RT.s1_period(m), RT.s1_deadline(m)

            def one_npu(k):
                p2 = k * P1
                ok = (T2 + T1 <= D1) if k == 1 else ((T1 <= D1) & (T2 / (k * P1) + T1 / P1 <= 1))
                ok &= np.isfinite(AR)
                if not ok.any():
                    return None
                a = np.where(ok, AR, np.inf)
                pw_all = E2 * 1e-3 / p2 + E1 * 1e-3 / P1 + EP.leakage_w(dse.EN, AR, LG)
                pw = np.where(a == a.min(), pw_all, np.inf)
                g, i, j = np.unravel_index(np.argmin(pw), pw.shape)
                # one clock for both systems, same hardware and schemes
                same = ok[g] & (sch2[g][:, None] == sch2[g, i]) & (sch1[g][None, :] == sch1[g, j]) & (F2[g] == F1[g])
                r2, r1 = rows2[I2[g, i]], rows1[I1[g, j]]
                both = r2["scheme"] if r2["scheme"] == r1["scheme"] else f"{r2['scheme']} / {r1['scheme']}"
                return {"area_mm2": float(AR[g, i, j]), "power_w": float(pw[g, i, j]), "r2": r2, "r1": r1,
                        "s2_engine": label(r1["N"], r1["spad_kb"], both, r1["vec_mult"], r1["bw_gbs"], r1["tiling"]),
                        "s1_engine": "same", "vec_mult": r1["vec_mult"],
                        "power_one_clock_w": round(float(pw_all[g][same].min()), 2) if same.any() else ""}

            def two_engines(k):
                p2 = k * P1
                ok2, ok1 = c2["t"] <= k * P1, c1["t"] <= D1
                if not ok2.any() or not ok1.any():
                    return None
                # area and power add up over the two engines: only least-area rows of each can win
                s2i = np.flatnonzero(ok2 & (c2["area_mm2"] <= c2["area_mm2"][ok2].min() + 1e-9))
                s1i = np.flatnonzero(ok1 & (c1["area_mm2"] <= c1["area_mm2"][ok1].min() + 1e-9))
                a = c2["area_mm2"][s2i][:, None] + c1["area_mm2"][s1i][None, :]
                la = c2["logic"][s2i][:, None] + c1["logic"][s1i][None, :]
                pw = (c2["energy_mj"][s2i][:, None] * 1e-3 / p2 + c1["energy_mj"][s1i][None, :] * 1e-3 / P1
                      + EP.leakage_w(dse.EN, a, la))
                pw = np.where(a <= a.min() + 1e-9, pw, np.inf)
                i, j = np.unravel_index(np.argmin(pw), pw.shape)
                r2, r1 = rows2[s2i[i]], rows1[s1i[j]]
                vm = r2["vec_mult"] if r2["vec_mult"] == r1["vec_mult"] else f"{r2['vec_mult']}/{r1['vec_mult']}"
                return {"area_mm2": float(a[i, j]), "power_w": float(pw[i, j]), "r2": r2, "r1": r1,
                        "s2_engine": _row_label(r2), "s1_engine": _row_label(r1), "vec_mult": vm,
                        "power_one_clock_w": ""}

            for k in RT.k_values(m):
                designs = {}
                if k == 1:
                    designs["one NPU, k = 1"] = one_npu(1)
                else:
                    designs["one NPU, S2 every k"] = one_npu(k)
                    designs["two NPUs, S2 every k"] = two_engines(k)
                for design, d in designs.items():
                    row = {"model": m["name"], "point": point, "k": k, "reuse": m["reuse"], "design": design,
                           "budget_ms": round(1e3 * D1)}
                    if d is None:
                        out.append({**row, "feasible": False})
                        continue
                    r2, r1 = d.pop("r2"), d.pop("r1")
                    link = ST.interface_bytes(key, r2["scheme"]) / (k * P1) / 1e6
                    out.append({**row, "feasible": True, "area_mm2": round(d["area_mm2"], 2),
                                "power_w": round(d["power_w"], 2), "power_one_clock_w": d["power_one_clock_w"],
                                "s2_ms": r2["time_ms"], "s1_ms": r1["time_ms"], "s2_clock_ghz": r2["clock_ghz"],
                                "s1_clock_ghz": r1["clock_ghz"], "s2_engine": d["s2_engine"],
                                "s1_engine": d["s1_engine"], "s2_mj": r2["energy_mj"], "s1_mj": r1["energy_mj"],
                                "link_mb_s": round(link, 3), "s2_scheme": r2["scheme"], "s1_scheme": r1["scheme"],
                                "vec_mult": d["vec_mult"]})
    return out


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def space_sizes():
    """Points of the single-engine sweep per model, operating point and system (spec A6)."""
    dims = {"array": len(ARRAYS), "scratchpad": len(SPAD_KB), "scheme": len(SCHEMES), "vector width": len(VEC_MULTS),
            "tiling": len(POLICIES), "bandwidth": len(BWS), "clock": len(CLOCKS)}
    return [r for key, m in RT.MODELS.items() for point, _ in operating_points(m) for system in ("S2", "S1")
            for r in DS.size_rows("dse_quant.py", m["name"], point, system, dims)]


def main():
    t0 = time.time()
    space = sweep()
    write("space.csv", space)
    designs = best_designs(space)
    write("designs.csv", designs)
    write("designs_margin10.csv", best_designs(space, margin=1.1))
    write("by_scheme.csv", best_by_scheme(space))
    write("vec_width.csv", best_by_vec(space))
    write("vec_width_supported.csv", best_by_vec(space, SUPPORTED))
    DS.write_sizes(OUT / "space_size.csv", space_sizes())
    shown = {m["k_trained"] for m in RT.MODELS.values()} | {1, 8}
    print(f"\n{'scheme set':25s} {'model':17s} {'point':13s} {'k':>2s} {'design':21s} {'area':>7s} {'W':>6s} "
          f"{'S2 ms':>8s} {'S1 ms':>7s}  engines")
    for d in designs:
        if d["k"] not in shown:
            continue
        head = f"{d['scheme_set']:25s} {d['model']:17.17s} {d['point']:13s} {d['k']:2d} {d['design']:21s}"
        if not d["feasible"]:
            print(f"{head}  infeasible")
            continue
        print(f"{head} {d['area_mm2']:7.2f} {d['power_w']:6.2f} {d['s2_ms']:8.1f} {d['s1_ms']:7.1f}  "
              f"S2: {d['s2_engine']} | S1: {d['s1_engine']}")
    print(f"\ntotal {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
