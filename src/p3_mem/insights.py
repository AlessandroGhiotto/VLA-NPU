#!/usr/bin/env python3
"""Inputs of the part-3b design-rule figures (host) -> results/p3_mem/:
  stage_intensity.csv  per model and stage: MACs per DRAM byte of one pass (no stage multiplier) on the reference
                       64x64 hardware under SCHEME, and M of the stage's largest GEMM (prefill-like vs decode-like)
  tensor_map.csv       every L2 candidate (hierarchy.l2_items) and per-model groups: size (MB) and reads per second
  breakeven.json       when 1 MB of L2 pays: in area (reads/s during the System-1 run) and in power (average reads/s),
                       from configs/p2/energy.json; the largest L2 of the sweep; the ridge of the 64x64 edge NPU;
                       the range of System 1's duty T_S1 / P1 in the least-area designs (needs designs_supported.csv)
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "p3_quant"), str(ROOT / "p2_dse"),
                str(ROOT / "common")]
import cost_model as CM  # noqa: E402
import dse  # noqa: E402
import dse_mem as DM  # noqa: E402
import hierarchy as H  # noqa: E402
import realtime as RT  # noqa: E402
import stages as ST  # noqa: E402

OUT = DM.OUT                             # results/p3_mem, or results/$MEM_OUT (dse_mem)
SCHEME = "W4A16"                                     # the supported scheme the sweep chooses most often
RIDGE_LANES, RIDGE_GBS = 64, 51.2                    # edge 64x64 NPU, 1 GHz, LPDDR5 x4


def kernel_macs(k):
    """MACs of one kernel: gemm / bmm M*N*K (x batch), attention 2*B*H*L*S*E (QK^T and PV), else 0."""
    d = k.dims
    if k.kind == "gemm":
        return d["M"] * d["N"] * d["K"]
    if k.kind == "bmm":
        return d["M"] * d["N"] * d["K"] * d.get("batch", 1)
    if k.kind == "attention":
        return 2 * d["B"] * d["H"] * d["L"] * d["S"] * d["E"]
    return 0


def stage_intensity(key):
    """One row per stage of model `key`: MACs and DRAM bytes of one pass (multiplier not applied)."""
    hw, prm = H._ref_hw(SCHEME), CM.load_params()
    systems = RT.stage_systems(key)
    out = []
    for st, (ks, mult) in ST.stage_kernels_q(key, SCHEME).items():
        macs = sum(kernel_macs(k) for k in ks)
        nbytes = sum(CM.kernel_cost(k, hw, prm)["bytes"] for k in ks)
        mm = [k for k in ks if k.kind in ("gemm", "bmm")]
        m_rows = max(mm, key=kernel_macs).dims["M"] if mm else ""
        out.append({"model": key, "stage": st, "system": systems[st], "decode": "decode" in st, "multiplier": mult,
                    "m_rows": m_rows, "macs": macs, "dram_bytes": round(nbytes),
                    "macs_per_byte": round(macs / nbytes, 3) if nbytes else ""})
    return out


def _kind(name):
    return "weights" if name.split("/", 1)[1].startswith("W") else "S2->S1 data"


def tensor_map(key):
    """Every L2 candidate of model `key` (both systems under SCHEME) and one group row per (system, kind)."""
    out, groups = [], {}
    for it in H.l2_items(key, SCHEME, SCHEME):
        kind = _kind(it["name"])
        out.append({"model": key, "name": it["name"], "system": it["system"], "kind": kind, "group": False,
                    "mb": it["bytes"] / 2**20, "reads_per_s": it["saved_per_s"] / it["bytes"] if it["bytes"] else 0})
        g = groups.setdefault((it["system"], kind), [0.0, 0.0])
        g[0] += it["bytes"]
        g[1] += it["saved_per_s"]
    for (system, kind), (b, s) in sorted(groups.items()):
        out.append({"model": key, "name": f"{system} weights" if kind == "weights" else "S2->S1 data",
                    "system": system, "kind": kind, "group": True, "mb": b / 2**20, "reads_per_s": s / b if b else 0})
    return out


def breakeven():
    en = dse.EN
    mb_gbs = en["sram_mm2_per_mb"] / en["dram_phy_mm2_per_12_8_gbs"] * 12.8
    saved_j_per_byte = (en["dram_pj_per_byte"] - en["l2_pj_per_byte"]) * 1e-12
    mb = 2**20                                       # bytes per MB of L2 (hierarchy.py sizes the L2 in 2**20 B)
    return {"area_mb_equiv_gbs": mb_gbs,
            # reads per second of a pinned MB that move as many bytes as mb_gbs of DRAM bandwidth
            "area_reads_per_s_run": mb_gbs * 1e9 / mb,
            # leakage of 1 MB of L2 over the DRAM energy saved by reading its bytes from it instead
            "power_reads_per_s": en["leakage_w_per_mm2"] * en["sram_mm2_per_mb"] / (mb * saved_j_per_byte),
            "l2_max_mb": max(DM.L2_GRID),
            "ridge_macs_per_byte": RIDGE_LANES * RIDGE_LANES / RIDGE_GBS}


def s1_duty_range(designs="designs_supported.csv"):
    """(min, max) of T_S1 / P1 over the feasible least-area designs at level checked without workload options, each
    row divided by the period of its own operating point (dse_quant.operating_points)."""
    import dse_quant as DQ
    p1 = {(m["name"], point): RT.s1_period(mp) for m in RT.MODELS.values() for point, mp in DQ.operating_points(m)}
    with (OUT / designs).open() as f:
        d = [float(r["s1_ms"]) / 1e3 / p1[(r["model"], r["point"])] for r in csv.DictReader(f)
             if r["feasible"] == "True" and r["level"] == "checked" and not r["options"]]
    return min(d), max(d)


def _write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _write("stage_intensity.csv", [r for key in RT.MODELS for r in stage_intensity(key)])
    rows = [r for key in RT.MODELS for r in tensor_map(key)]
    for r in rows:
        r["mb"], r["reads_per_s"] = round(r["mb"], 6), round(r["reads_per_s"], 4)
    _write("tensor_map.csv", rows)
    lo, hi = s1_duty_range()
    (OUT / "breakeven.json").write_text(json.dumps({**breakeven(), "s1_duty_min": lo, "s1_duty_max": hi}, indent=1)
                                        + "\n")
    for r in _read_back():
        print(r)


def _read_back():
    with (OUT / "stage_intensity.csv").open() as f:
        return [f"{r['model']:12s} {r['stage']:14s} {r['system']} M={r['m_rows']:>5s} MAC/B={r['macs_per_byte']}"
                for r in csv.DictReader(f)]


if __name__ == "__main__":
    main()
