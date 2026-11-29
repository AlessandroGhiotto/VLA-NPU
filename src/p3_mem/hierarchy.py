"""Part 3b stage-level memory-hierarchy terms (host, standard library + the cost model).

Per-kernel rows of one system (kernel_rows) with the terms that depend on neighbouring kernels:
  prefetch    the first W tile of a GEMM / bmm, or the first K and V tiles of a flash kernel, is loaded while the
              previous kernel of the same stage run computes, when that kernel leaves room for it in the scratchpad
              (spad - footprint of the previous kernel >= the bytes of the tile). The tile then leaves fill_bytes.
              Footprints: GEMM = its tile's copies (X, W, Y with their double-buffering), flash = double-buffered
              Q, K, V, O tiles of `lanes` rows plus the lanes x lanes score tile, vector / copy = min(its DRAM
              bytes, spad // 2) (one streaming double buffer). Never for the first kernel of a stage run: System 1
              can preempt System 2 between stages and the run starts with nothing to hide the load behind.
  on-chip     an int8-MAC GEMM without rescale epilogue writes an int32 buffer (fmts "int32"); when only the next
  int32       kernel reads it, that kernel is a vector kernel (the rescale) and the whole buffer fits spad // 2, the
              buffer stays in the scratchpad: its write is dropped from the GEMM and its read from the vector kernel
              (by_buffer, bytes, the GEMM's last-Y-tile fill and the Y part of its single-buffered bytes).
boundary_kernel: the conversion of the S2 -> S1 interface between two schemes' formats.
Both are analytical terms (level "all"), not checked against the simulator.

A row has: compute, by_buffer, bytes (= sum of by_buffer), fill_bytes, nodb_bytes, eta, lat, reps, kind, stage, first,
cls, idx (kernel index within its stage). row_cycles gives its cycles as cost_model.kernel_cost does.
"""
import math
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "p3_quant"), str(ROOT / "p2_dse"),
                str(ROOT / "common")]
import cost_model as CM  # noqa: E402
import kernels as KM  # noqa: E402
import mapping  # noqa: E402
import realtime as RT  # noqa: E402
import stages as ST  # noqa: E402
from formats import FORMAT_BYTES, SCHEMES, interface_format  # noqa: E402


@dataclass(frozen=True)
class Memory:
    fill: bool = False
    db_search: bool = False
    prefetch: bool = False
    onchip_acc: bool = False
    l2_mb: float = 0.0
    shared_dram: bool = False


LEVELS = {"off": Memory(),
          "checked": Memory(fill=True, db_search=True, shared_dram=True),
          "all": Memory(fill=True, db_search=True, shared_dram=True, prefetch=True, onchip_acc=True)}


def _gemm_info(k, hw):
    """(tile, db, xb, wb, accb, yb) of a GEMM / bmm kernel: the tile and double-buffering the cost model uses
    (same arguments as cost_model._gemm_extras) and the bytes per element of X, W, the GEMM's own output and the
    buffer written to DRAM."""
    d, o = k.dims, k.ops[0]
    M, N, K = d["M"], d["N"], d["K"]
    forced = k.kind == "gemm"
    x, w, _ = CM._gemm_roles(o)
    y = (k.ops[-1] if k.ops[-1].epilogue else o).outs[0][0]
    if k.fmts:
        acc = o.outs[0][0]
        xb, wb, yb, ab = CM._fb(k, x), CM._fb(k, w), CM._fb(k, y), CM._fb(k, acc)
        tile, db = CM._tile_db(M, N, K, hw, forced, (xb, wb, ab), yb)
        return tile, db, xb, wb, ab, yb
    eb = hw.elem_bytes
    tile, db = CM._tile_db(M, N, K, hw, forced)
    return tile, db, eb, eb, eb, eb


def footprint(k, hw, row):
    """Scratchpad bytes a kernel holds while it runs (see the module docstring)."""
    spad = hw.lanes * hw.spad_per_lane
    if k.kind in ("gemm", "bmm"):
        d = k.dims
        tile, db, xb, wb, ab, _ = _gemm_info(k, hw)
        tm, tn, tk = min(tile.m, d["M"]), min(tile.n, d["N"]), min(tile.k, d["K"])
        cx, cw, cy = (1 + bool(b) for b in db)
        return tm * tk * xb * cx + tk * tn * wb * cw + tm * tn * ab * cy
    if k.kind == "attention":
        d, ln = k.dims, hw.lanes
        q, kk, v = (b for b, _ in k.ops[0].ins[:3])
        y = k.ops[0].outs[0][0]
        qb, kb, vb, yb = ((CM._fb(k, b) for b in (q, kk, v, y)) if k.fmts else (hw.elem_bytes,) * 4)
        E = d["E"]
        return 2 * (min(ln, d["L"]) * E * (qb + yb) + min(ln, d["S"]) * E * (kb + vb)) + ln * ln * 4
    return min(row["bytes"], spad // 2) + row.get("resident", 0)


def _first_tile_bytes(k, hw):
    """Bytes of the W tile of a GEMM / bmm, or of the first K and V tiles of a flash kernel (0 for the others)."""
    if k.kind in ("gemm", "bmm"):
        d = k.dims
        tile, _, _, wb, _, _ = _gemm_info(k, hw)
        return min(tile.k, d["K"]) * min(tile.n, d["N"]) * wb
    if k.kind == "attention":
        d = k.dims
        kk, v = (b for b, _ in k.ops[0].ins[1:3])
        kb, vb = ((CM._fb(k, kk), CM._fb(k, v)) if k.fmts else (hw.elem_bytes,) * 2)
        return min(hw.lanes, d["S"]) * d["E"] * (kb + vb)
    return 0


def _acc_buffer(k):
    """Name of the int32 output of a GEMM without epilogue (the only candidate for on-chip int32), else None."""
    if k.kind not in ("gemm", "bmm") or not k.fmts or k.ops[-1].epilogue:
        return None
    acc = k.ops[0].outs[0][0]
    return acc if k.fmts.get(acc) == "int32" else None


def onchip_candidates(ks, hw):
    """Indices of the GEMMs of a kernel list whose int32 output stays on chip: it is not a stage output, only the
    next kernel reads it, that kernel is a vector kernel, and M * N * 4 bytes fit spad // 2."""
    spad = hw.lanes * hw.spad_per_lane
    out = []
    for i, k in enumerate(ks[:-1]):
        acc = _acc_buffer(k)
        if acc is None or acc in k.outputs or ks[i + 1].kind != "vector":
            continue
        if acc not in ks[i + 1].reads or any(acc in j.reads for j in ks[i + 2:]):
            continue
        d = k.dims
        if d["M"] * d["N"] * d.get("batch", 1) * FORMAT_BYTES["int32"] > spad // 2:
            continue
        out.append(i)
    return out


def _row(k, hw, prm, stage, idx, reps):
    c = CM.kernel_cost(k, hw, prm)
    return {"compute": c["compute"], "by_buffer": dict(c["by_buffer"]), "bytes": c["bytes"],
            "fill_bytes": c["fill_bytes"], "nodb_bytes": c["nodb_bytes"], "eta": CM.kernel_eta(k, prm),
            "lat": CM.kernel_lat(k, prm), "reps": reps, "kind": k.kind, "cls": k.cls, "stage": stage, "idx": idx,
            "first": idx == 0}


def apply_stage_terms(ks, rows, hw, mem):
    """Prefetch and on-chip int32 on the rows of one stage (in place)."""
    chosen = set(onchip_candidates(ks, hw)) if mem.onchip_acc else set()
    for i in chosen:
        k, nxt = ks[i], ks[i + 1]
        acc = _acc_buffer(k)
        d = k.dims
        tile, db, xb, wb, ab, yb = _gemm_info(k, hw)
        r, rn = rows[i], rows[i + 1]
        r["by_buffer"].pop(acc, None)
        rn["by_buffer"].pop(acc, None)
        r["fill_bytes"] -= min(tile.m, d["M"]) * min(tile.n, d["N"]) * yb
        if not db[2]:
            r["nodb_bytes"] = mapping.nodb_bytes(d["M"], d["N"], d["K"], tile, (db[0], db[1], True),
                                                 (xb, wb, ab), yb) * d.get("batch", 1) if not all(db[:2]) else 0.0
        rn["resident"] = d["M"] * d["N"] * d.get("batch", 1) * FORMAT_BYTES["int32"]    # held while rn runs
        for x in (r, rn):
            x["bytes"] = sum(x["by_buffer"].values())
        r["nodb_bytes"] = min(r["nodb_bytes"], r["bytes"])
    if mem.prefetch:
        spad = hw.lanes * hw.spad_per_lane
        for i in range(1, len(ks)):
            tile_b = _first_tile_bytes(ks[i], hw)
            if tile_b and spad - footprint(ks[i - 1], hw, rows[i - 1]) >= tile_b:
                rows[i]["fill_bytes"] = max(rows[i]["fill_bytes"] - tile_b, 0)


def kernel_rows(key, system, scheme, hw, prm, mem):
    """One row per kernel of the stages of `system` ("S1" or "S2") of model `key` under `scheme`, in stage order."""
    systems = RT.stage_systems(key)
    rows = []
    for st, (ks, mult) in ST.stage_kernels_q(key, scheme).items():
        if systems[st] != system:
            continue
        sr = [_row(k, hw, prm, st, i, mult) for i, k in enumerate(ks)]
        apply_stage_terms(ks, sr, hw, mem)
        rows += sr
    return rows


def row_cycles(r, hw, prm):
    """Cycles of one run of a row (cost_model.kernel_cost's formula on the row's bytes)."""
    bw = r["eta"] * hw.bytes_per_cycle
    compute, nodb = r["compute"], r["nodb_bytes"]
    mem_t = (r["bytes"] - nodb) / bw
    hidden = 0.0 if prm.serial is None else prm.serial * min(compute, mem_t)
    return max(compute, mem_t) + hidden + nodb / bw + (r["fill_bytes"] / bw if prm.fill else 0.0) + r["lat"]


def boundary_kernel(key, s2_scheme, s1_scheme):
    """Vector kernel converting the S2 -> S1 interface (interface_elems elements) from the S2 interface format to
    the S1 one: dequantize (2 lane-ops per element) when the target format is wider, quantize (3) otherwise; None
    when the formats are equal."""
    f2, f1 = interface_format(SCHEMES[s2_scheme]), interface_format(SCHEMES[s1_scheme])
    if f2 == f1:
        return None
    n = RT.MODELS[key]["interface_elems"]
    e = 2 if FORMAT_BYTES[f1] > FORMAT_BYTES[f2] else 3
    op = KM.Op(0, "dequantize.default" if e == 2 else "quantize.default", "elementwise", n,
               [("Ibnd", n * 4)], [("Obnd", n * 4)], {})
    k = KM.Kernel("vector", KM.VECTOR_CLS, [op], elem=e * n, trans=0,
                  reads={"Ibnd": n * 4}, writes={"Obnd": n * 4}, fmts={"Ibnd": f2, "Obnd": f1})
    k.read_bytes, k.write_bytes = n * 4, n * 4
    return k


def boundary_rows(key, s2_scheme, s1_scheme, hw, prm):
    """The boundary conversion as a row list (empty for equal formats), reps 1: charged to every S1 run."""
    k = boundary_kernel(key, s2_scheme, s1_scheme)
    return [] if k is None else [{**_row(k, hw, prm, "boundary", 0, 1), "first": True}]
