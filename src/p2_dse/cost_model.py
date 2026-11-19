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
  vector     c_vec * (elem + trans) / lanes cycles (lane-ops from kernels.group; a separate transcendental cost
             is not identifiable from the PyTorchSim runs); bytes from kernels.group.
The free parameters (Params) are calibrated on two PyTorchSim configurations and validated on the others (src/p2_alignment/validate_stages.py).
"""
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import mapping  # noqa: E402

RECORDED_BYTES = 4      # the op graphs are recorded in fp32; vector-kernel bytes scale to hw.elem_bytes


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


def gemm_cost(M, N, K, hw, forced=True):
    """(array cycles, DRAM bytes) of one GEMM under the hardware's mapping."""
    key = f"{M}_{N}_{K}"
    if forced and key in hw.tiles:
        t = hw.tiles[key]
        tile = mapping.Tile(t["TILE_M"], t["TILE_N"], t["TILE_K"])
    else:
        pick = mapping.min_traffic_tile if hw.policy == "min_traffic" else mapping.heuristic_tile
        tile = pick(M, N, K, hw.lanes, hw.spad_per_lane, hw.elem_bytes)
    rows = mapping.streamed_rows(M, tile, hw.lanes)
    cyc = mapping.array_cycles(hw.dataflow, rows, N, K, hw.lanes, hw.lanes, hw.preload_free) * math.ceil(M / tile.m)
    return cyc, sum(mapping.dram_bytes(M, N, K, tile, hw.elem_bytes).values())


def kernel_cost(k, hw, prm):
    """{'compute', 'bytes', 'cycles'} of one kernels.Kernel."""
    d = k.dims
    if k.kind == "gemm":
        compute, nbytes = gemm_cost(d["M"], d["N"], d["K"], hw)
        if k.ops[0].base == "addmm":
            nbytes += d["N"] * hw.elem_bytes
    elif k.kind == "bmm":
        c, b = gemm_cost(d["M"], d["N"], d["K"], hw, forced=False)
        compute, nbytes = c * d["batch"], b * d["batch"]
    elif k.kind == "attention":
        bh, L, S, E, ln = d["B"] * d["H"], d["L"], d["S"], d["E"], hw.lanes
        qt, kt = math.ceil(L / ln), math.ceil(S / ln)
        # per pair: S^T = K Q^T (streams ln key rows, K-dim E, ln queries) and O^T += V^T P (streams E rows, K-dim ln)
        array = (mapping.ws_cycles(ln, ln, E, ln, ln, double_buffer=False)
                 + mapping.ws_cycles(E, ln, ln, ln, ln, double_buffer=False))
        vector = prm.c_sm0
        compute = bh * qt * kt * (array + vector - prm.overlap * min(array, vector))
        nbytes = hw.elem_bytes * bh * (2 * L * E + 2 * S * E * qt)
    else:
        compute = prm.c_vec * (k.elem + k.trans) / hw.lanes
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
    d, eb = k.dims, hw.elem_bytes
    out = {"array": 0.0, "vector": 0.0, "compulsory": 0.0, "roundtrip": 0.0, "reread": 0.0}
    if k.kind in ("gemm", "bmm"):
        M, N, K = d["M"], d["N"], d["K"]
        batch = d.get("batch", 1) if k.kind == "bmm" else 1
        out["array"] = c["compute"]
        ins = [b for b, _ in k.ops[0].ins]
        first, second = (ins[1], ins[2]) if k.ops[0].base in ("addmm", "baddbmm") else (ins[0], ins[1])
        tiled = c["bytes"] - (N * eb if k.ops[0].base == "addmm" else 0)
        once = {"X": eb * M * K * batch, "W": eb * K * N * batch, "Y": eb * M * N * batch}
        out["reread"] = tiled - sum(once.values())
        for name, b in (("X", first), ("W", second)):
            out["compulsory" if _compulsory(b) else "roundtrip"] += once[name]
        out["compulsory" if any(b in k.outputs for b, _ in k.ops[0].outs) else "roundtrip"] += once["Y"]
        out["compulsory"] += c["bytes"] - tiled                     # bias
    elif k.kind == "attention":
        bh, L, S, E, ln = d["B"] * d["H"], d["L"], d["S"], d["E"], hw.lanes
        n = bh * math.ceil(L / ln) * math.ceil(S / ln)
        array = (mapping.ws_cycles(ln, ln, E, ln, ln, double_buffer=False)
                 + mapping.ws_cycles(E, ln, ln, ln, ln, double_buffer=False))
        out["array"] = n * array
        out["vector"] = c["compute"] - out["array"]
        once = eb * bh * (2 * L * E + 2 * S * E)
        out["reread"] = c["bytes"] - once
        out["roundtrip"] = once
    else:
        out["vector"] = c["compute"]
        for b, n in list(k.reads.items()) + list(k.writes.items()):
            out["compulsory" if _compulsory(b, k.outputs) else "roundtrip"] += n * hw.elem_bytes / RECORDED_BYTES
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
