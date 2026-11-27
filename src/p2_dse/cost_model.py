"""Analytical NPU cost model of a kernel list (standard library; the DSE engine around SCALE-Sim's array model).

Hardware: one weight-stationary array of lanes x lanes PEs (PyTorchSim: array = vpu_num_lanes), `lanes` vector
lanes, a scratchpad of spad_per_lane bytes per lane, a clock, a DRAM bandwidth and an element size.

Per kernel, compute and DRAM transfers overlap (double buffering), plus a fixed per-kernel latency:
    cycles = max(compute, bytes / (eta * bytes_per_cycle)) + lat
  (eta: achieved fraction of the DRAM bandwidth, one value for GEMM / attention kernels with long streaming DMAs,
  eta_vec for vector and copy kernels)
  GEMM       tile from the shared mapping (src/common/mapping.py, or a forced-tiling JSON); bytes = tiled traffic
             (weight re-reads per M tile, input re-reads per N tile) + bias; compute = WS array cycles of the tiling
             (mapping.ws_cycles, = patched SCALE-Sim; preload_free reproduces PyTorchSim's free weight preload).
  bmm        batch x GEMM, each item tiled on its own.
  attention  PyTorchSim's fused flash template (mlir_sdpa_template.py): query and key/value tiles of `lanes`
             rows; Q and O once, K and V once per query tile. Per (query tile, key tile) pair it runs QK^T on the
             array, a chain of dependent vector ops (scale, max, rescale O, exp, sum), then PV: the array cannot
             pipeline across pairs, so each matmul pays its weight load, fill and drain (serialised WS folds), and
             the vector part costs c_sm0 cycles per pair; consecutive pairs overlap the two units by a fraction
             `overlap` of the shorter one.
  vector     c_vec * (elem + trans) / vec_lanes cycles (lane-ops from kernels.group; a separate transcendental cost
             is not identifiable from the PyTorchSim runs); bytes from kernels.group.
Part 3a: a kernel with `fmts` (src/p3_quant/quantize.py through kernels.group) takes each buffer's bytes per
element from its format instead of hw.elem_bytes (_gemm_parts, _attention_parts, _buffer_bytes); `vec_lanes` sets
the vector-unit width (vector kernels and the flash vector part scale by lanes / vec_lanes).
The free parameters (Params) are calibrated on two PyTorchSim configurations and validated on the others (src/p2_alignment/validate_stages.py).
"""
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p3_quant"))
import mapping  # noqa: E402
from formats import FORMAT_BYTES  # noqa: E402

RECORDED_BYTES = 4      # the op graphs are recorded in fp32; vector-kernel bytes scale to hw.elem_bytes
INT4_GROUP = 128        # part 3a: W4A16 weights carry one bf16 scale per group of 128 K elements (AWQ default)
ATTN_CONV_OPS = 5       # part 3a: lane-ops per score element of an int8 flash tile pair: dequantize 2 + quantize 3


@dataclass
class Hardware:
    lanes: int
    spad_per_lane: int                  # bytes
    bw_gbs: float
    freq_ghz: float = 1.0
    elem_bytes: int = 4
    policy: str = "heuristic"           # heuristic | min_traffic
    tiles: dict = field(default_factory=dict)       # forced tiles "M_N_K" -> {TILE_M, TILE_N, TILE_K} (mm/addmm)
    preload_free: bool = False          # PyTorchSim's assumption (True) or a physical WS array (False)
    dataflow: str = "ws"                # GEMM / bmm array dataflow: ws (double-buffered) | ws_serial | os | is | os_db | is_db
    vec_lanes: int | None = None        # part 3a: vector-unit lanes (None: = lanes, the array width)

    @property
    def bytes_per_cycle(self):
        return self.bw_gbs / self.freq_ghz


@dataclass
class Params:
    eta: float = 1.0                    # achieved fraction of the DRAM bandwidth (GEMM, bmm, attention)
    eta_vec: float = 1.0                # same for vector and copy kernels
    lat: float = 0.0                    # fixed cycles per kernel (first DMA latency, pipeline fill, sync)
    c_vec: float = 1.0                  # cycles per lane-op on the vector unit
    c_sm0: float = 500.0                # vector cycles per flash tile pair
    overlap: float = 0.5                # fraction of the shorter unit hidden across flash tile pairs
    lat_vec: float = None               # fixed cycles per vector / copy / reduction kernel (None: same as lat)
    eta_copy: float = None              # DRAM efficiency of copy kernels (None: same as eta_vec)
    serial: float = None                # fraction of the shorter of compute and DRAM time not overlapped (None: 0)


def _tile(M, N, K, hw, forced=True, op_bytes=None, out_bytes=None):
    key = f"{M}_{N}_{K}"
    if forced and key in hw.tiles:
        t = hw.tiles[key]
        return mapping.Tile(t["TILE_M"], t["TILE_N"], t["TILE_K"])
    if hw.policy == "min_traffic":
        return mapping.min_traffic_tile(M, N, K, hw.lanes, hw.spad_per_lane, hw.elem_bytes, op_bytes=op_bytes,
                                        out_bytes=out_bytes)
    return mapping.heuristic_tile(M, N, K, hw.lanes, hw.spad_per_lane, hw.elem_bytes, op_bytes=op_bytes)


def _array(M, N, K, tile, hw):
    rows = mapping.streamed_rows(M, tile, hw.lanes)
    return mapping.array_cycles(hw.dataflow, rows, N, K, hw.lanes, hw.lanes, hw.preload_free) * math.ceil(M / tile.m)


def gemm_cost(M, N, K, hw, forced=True):
    """(array cycles, DRAM bytes) of one GEMM under the hardware's mapping."""
    tile = _tile(M, N, K, hw, forced)
    return _array(M, N, K, tile, hw), sum(mapping.dram_bytes(M, N, K, tile, hw.elem_bytes).values())


def _vec_lanes(hw):
    return hw.vec_lanes or hw.lanes


def _fb(k, b):
    return FORMAT_BYTES[k.fmts[b]]


def _gemm_roles(o):
    """(X, W, bias or None) buffer names of a GEMM / bmm op, as kernel_breakdown reads them."""
    ins = [b for b, _ in o.ins]
    x, w = (ins[1], ins[2]) if o.base in ("addmm", "baddbmm") else (ins[0], ins[1])
    return x, w, ins[0] if o.base == "addmm" else None


def _gemm_parts(k, hw):
    """Array cycles and DRAM bytes of a GEMM / bmm kernel, split as {"tiled", "once", "bias", "scales",
    "scales_once"} ("once": X, W, Y bytes read or written once).

    With k.fmts (part 3a) each operand has its own bytes per element: X and W from their formats, the output from
    the format written to DRAM (the rescale epilogue's when one is attached, else the GEMM's own: int32 for an
    int8-MAC GEMM without epilogue); the output tile in the scratchpad check takes the GEMM's own output format
    (int32 accumulator for int8 MACs; the uniform schemes keep part 2's rule, output = elem size). Quantized weights
    (int8 / int4 weights of a non-uniform scheme) also read their scales with every weight load (once per M tile):
    4 B (fp32) per output channel for int8, 2 B (bf16) per group of INT4_GROUP K elements for int4."""
    d, o = k.dims, k.ops[0]
    M, N, K = d["M"], d["N"], d["K"]
    batch = d.get("batch", 1) if k.kind == "bmm" else 1
    forced = k.kind == "gemm"
    x, w, bias = _gemm_roles(o)
    if not k.fmts:
        xb = wb = yb = hw.elem_bytes
        cyc, nb = gemm_cost(M, N, K, hw, forced)
        once = {"X": xb * M * K * batch, "W": wb * K * N * batch, "Y": yb * M * N * batch}
        return cyc * batch, {"tiled": nb * batch, "once": once, "bias": N * xb if bias is not None else 0,
                             "scales": 0, "scales_once": 0}
    acc = o.outs[0][0]
    y = (k.ops[-1] if k.ops[-1].epilogue else o).outs[0][0]
    xb, wb, yb = _fb(k, x), _fb(k, w), _fb(k, y)
    tile = _tile(M, N, K, hw, forced, (xb, wb, _fb(k, acc)), yb)
    cyc = _array(M, N, K, tile, hw)
    nb = sum(mapping.dram_bytes(M, N, K, tile, op_bytes=(xb, wb, yb)).values())
    bias_b = N * _fb(k, bias) if bias is not None else 0
    scales_once = 0
    if w.startswith("W") and k.fmts[w] in ("int8", "int4") and k.fmts[acc] != k.fmts[w]:
        scales_once = 4 * N if k.fmts[w] == "int8" else 2 * N * math.ceil(K / INT4_GROUP)
    once = {"X": xb * M * K * batch, "W": wb * K * N * batch, "Y": yb * M * N * batch}
    return cyc * batch, {"tiled": nb * batch, "once": once, "bias": bias_b,
                         "scales": scales_once * math.ceil(M / tile.m), "scales_once": scales_once}


def _attention_parts(k, hw, prm):
    """(array cycles per tile pair, vector cycles per tile pair, DRAM bytes, bytes once) of a fused flash kernel.

    With k.fmts: Q and O once, K and V once per query tile, each in its format. The vector part c_sm0 is per tile
    pair at vector width = array width and scales by array width / vector width; with int8 Q and a non-int8 output
    (part 3a, int8 attention) each pair also dequantizes its int32 scores and quantizes the probabilities
    (ATTN_CONV_OPS lane-ops per lanes x lanes score element)."""
    d = k.dims
    bh, L, S, E, ln = d["B"] * d["H"], d["L"], d["S"], d["E"], hw.lanes
    qt = math.ceil(L / ln)
    # per pair: S^T = K Q^T (streams ln key rows, K-dim E, ln queries) and O^T += V^T P (streams E rows, K-dim ln)
    array = (mapping.ws_cycles(ln, ln, E, ln, ln, double_buffer=False)
             + mapping.ws_cycles(E, ln, ln, ln, ln, double_buffer=False))
    vl = _vec_lanes(hw)
    vector = prm.c_sm0 if vl == ln else prm.c_sm0 * ln / vl
    if not k.fmts:
        eb = hw.elem_bytes
        return array, vector, eb * bh * (2 * L * E + 2 * S * E * qt), eb * bh * (2 * L * E + 2 * S * E)
    q, kk, v = (b for b, _ in k.ops[0].ins[:3])
    y = k.ops[0].outs[0][0]
    if k.fmts[q] == "int8" and k.fmts[y] != "int8":
        vector += ATTN_CONV_OPS * ln * ln / vl
    lo, so = L * E * (_fb(k, q) + _fb(k, y)), S * E * (_fb(k, kk) + _fb(k, v))
    return array, vector, bh * (lo + so * qt), bh * (lo + so)


def _buffer_bytes(k, b, n, hw):
    """DRAM bytes of buffer b recorded with n (fp32) bytes."""
    return n * (_fb(k, b) if k.fmts else hw.elem_bytes) / RECORDED_BYTES


def kernel_cost(k, hw, prm):
    """{'compute', 'bytes', 'cycles'} of one kernels.Kernel."""
    d = k.dims
    if k.kind == "gemm" and not k.fmts:
        compute, nbytes = gemm_cost(d["M"], d["N"], d["K"], hw)
        if k.ops[0].base == "addmm":
            nbytes += d["N"] * hw.elem_bytes
    elif k.kind == "bmm" and not k.fmts:
        c, b = gemm_cost(d["M"], d["N"], d["K"], hw, forced=False)
        compute, nbytes = c * d["batch"], b * d["batch"]
    elif k.kind in ("gemm", "bmm"):
        compute, p = _gemm_parts(k, hw)
        nbytes = p["tiled"] + p["bias"] + p["scales"]
    elif k.kind == "attention":
        array, vector, nbytes, _ = _attention_parts(k, hw, prm)
        n = d["B"] * d["H"] * math.ceil(d["L"] / hw.lanes) * math.ceil(d["S"] / hw.lanes)
        compute = n * (array + vector - prm.overlap * min(array, vector))
    else:
        compute = prm.c_vec * (k.elem + k.trans) / _vec_lanes(hw)
        if k.fmts:
            nbytes = sum(_buffer_bytes(k, b, n, hw) for b, n in list(k.reads.items()) + list(k.writes.items()))
        else:
            nbytes = (k.read_bytes + k.write_bytes) * hw.elem_bytes / RECORDED_BYTES
    eta = kernel_eta(k, prm)
    mem = nbytes / (eta * hw.bytes_per_cycle)
    hidden = 0.0 if prm.serial is None else prm.serial * min(compute, mem)
    return {"compute": compute, "bytes": nbytes, "cycles": max(compute, mem) + hidden + kernel_lat(k, prm)}


def kernel_eta(k, prm):
    """Achieved fraction of the DRAM bandwidth of a kernel: eta (array kernels), eta_vec (vector), eta_copy (copies,
    when set)."""
    if k.kind == "copy" and prm.eta_copy is not None:
        return prm.eta_copy
    return prm.eta_vec if k.kind in ("vector", "copy") else prm.eta


def kernel_lat(k, prm):
    """Fixed cycles of a kernel: lat, or lat_vec for kernels that do not use the array, when it is set."""
    if prm.lat_vec is not None and k.kind not in ("gemm", "bmm", "attention"):
        return prm.lat_vec
    return prm.lat


def _compulsory(b, outputs=()):
    """Weights and stage inputs are compulsory reads, stage outputs compulsory writes; the rest are round trips."""
    return b[0] in "WI" or b in outputs


def kernel_breakdown(k, hw, prm):
    """kernel_cost plus where the cycles and the bytes go, as in part 1's attribution (docs/p1_profiling.md 5.7):
      cycles = array + vector (compute on each unit) + exposed (DRAM time not hidden by compute) + lat
      bytes  = compulsory (weights, stage inputs, stage outputs) + roundtrip (intermediates written by one kernel
               and read by another) + reread (the same data read again because of tiling: weights per M tile,
               activations per N tile, K/V per flash query tile)."""
    c = kernel_cost(k, hw, prm)
    out = {"array": 0.0, "vector": 0.0, "compulsory": 0.0, "roundtrip": 0.0, "reread": 0.0}
    if k.kind in ("gemm", "bmm"):
        _, p = _gemm_parts(k, hw)
        once = p["once"]
        out["array"] = c["compute"]
        first, second, _ = _gemm_roles(k.ops[0])
        out["reread"] = p["tiled"] - sum(once.values()) + p["scales"] - p["scales_once"]
        for name, b in (("X", first), ("W", second)):
            out["compulsory" if _compulsory(b) else "roundtrip"] += once[name]
        ys = [b for o in k.ops for b, _ in o.outs]
        out["compulsory" if any(b in k.outputs for b in ys) else "roundtrip"] += once["Y"]
        out["compulsory"] += p["bias"] + p["scales_once"]
    elif k.kind == "attention":
        d = k.dims
        array, _, _, once = _attention_parts(k, hw, prm)
        out["array"] = d["B"] * d["H"] * math.ceil(d["L"] / hw.lanes) * math.ceil(d["S"] / hw.lanes) * array
        out["vector"] = c["compute"] - out["array"]
        out["reread"] = c["bytes"] - once
        out["roundtrip"] = once
    else:
        out["vector"] = c["compute"]
        for b, n in list(k.reads.items()) + list(k.writes.items()):
            out["compulsory" if _compulsory(b, k.outputs) else "roundtrip"] += _buffer_bytes(k, b, n, hw)
    out["exposed"] = max(c["cycles"] - kernel_lat(k, prm) - c["compute"], 0.0)
    out["lat"] = kernel_lat(k, prm)
    return {**c, **out}


def stage_cost(kernels, hw, prm):
    """Totals and per-class cycles and bytes of a kernel list (one stage instance)."""
    out = {"cycles": 0.0, "bytes": 0.0, "by_class": {}}
    for k in kernels:
        c = kernel_cost(k, hw, prm)
        out["cycles"] += c["cycles"]
        out["bytes"] += c["bytes"]
        cl = out["by_class"].setdefault(k.cls, {"cycles": 0.0, "bytes": 0.0, "kernels": 0})
        cl["cycles"] += c["cycles"]
        cl["bytes"] += c["bytes"]
        cl["kernels"] += 1
    return out


def load_params(path=None):
    """Calibrated Params (configs/p2/cost_params.json, written by src/p2_alignment/validate_stages.py; the environment
    variable COST_PARAMS selects another file, e.g. configs/p2/cost_params_all.json from validate_all.py)."""
    import json
    import os
    path = path or os.environ.get("COST_PARAMS") or Path(__file__).resolve().parents[2] / "configs" / "p2" / "cost_params.json"
    d = json.loads(Path(path).read_text())
    return Params(**{k: d[k] for k in ("eta", "eta_vec", "lat", "c_vec", "c_sm0", "overlap", "lat_vec", "eta_copy",
                                              "serial")
                   if k in d})
