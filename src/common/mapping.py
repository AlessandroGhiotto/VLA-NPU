"""GEMM mapping shared by PyTorchSim, SCALE-Sim and the analytical cost model (standard library only).

A mapping of Y(M x N) = X(M x K) . W(K x N) on an NPU with `lanes` vector lanes (= an lanes x lanes weight-stationary
array) and a scratchpad of `spad_per_lane` bytes per lane is a tile (TILE_M, TILE_N, TILE_K) run by PyTorchSim's
GEMM template (PyTorchSimFrontend/mlir/mlir_gemm_template.py):
  - loop nest M -> N -> K over tiles, output-stationary over K (the Y tile stays in the scratchpad while K advances);
  - inside a tile the array takes lanes x lanes weight blocks; each block is preloaded once and streams the
    tile's rows (`streamed_rows`: M if M <= lanes, else the padded TILE_M), the next block's preload overlapping
    the current stream;
  - X, W and Y tiles are double-buffered, so a tile is feasible only if it fits half the scratchpad.
Tiles depend only on the shape, the lane count, the scratchpad size and the element size, never on the simulator.

Policies:
  heuristic_tile    PyTorchSim's choice (mlir_template.py gemm_combination_mapping): the feasible tile that uses
                    the most scratchpad, first in its loop order on ties; ignores DRAM traffic.
  min_traffic_tile  the feasible tile with the least modelled DRAM traffic (part 1 forced tiling, make_mapping.py).

DRAM traffic of a tiling (each operand read from / written to DRAM once per use, nothing kept across kernels):
  W re-read once per M tile, X once per N tile, Y written once:  W*ceil(M/TILE_M) + X*ceil(N/TILE_N) + Y.

SCALE-Sim has no tiling knob: its WS model folds the whole GEMM into ceil(K/R) x ceil(N/C) weight blocks that each
stream all M rows. The same mapping is given to it as one GEMM per M tile (`scalesim_rows`): every weight block then
streams the tile's rows and is reloaded per M tile, as in PyTorchSim. N and K tiling does not change the folds.

Weight preload when a block streams fewer rows than the array has (T < R, e.g. the action expert's M = 50 on 64x64):
a WS array shifts the next weights in over R cycles, so a fold costs max(T, R) even when double-buffered (patched
SCALE-Sim, `ws_cycles`). PyTorchSim hides the preload entirely (TOGSim COMP overlapping_cycle = compute_cycle for
PRELOAD; each MATMUL adds only T), i.e. a fold costs T: optimistic by R/T on thin GEMMs (`preload_free=True`).

Dataflows (`array_cycles`): a GEMM has three dimensions and the array two, so each dataflow puts two of them on the
array and streams the third (SCALE-Sim's convention for a GEMM, checked against its three compute models):
  ws  weights stay: K on the rows, N on the columns, M streamed   folds ceil(K/R) ceil(N/C), 2R + C + M - 2 each
  os  outputs stay: M on the rows, N on the columns, K streamed   folds ceil(M/R) ceil(N/C), K + 2R + C - 2 each
  is  inputs stay:  K on the rows, M on the columns, N streamed   folds ceil(K/R) ceil(M/C), 2R + C + N - 2 each
SCALE-Sim runs the folds of every dataflow in sequence; only ws has the double-buffered variant (our patch).
Double-buffered os / is (`os_db`, `is_db`; closed forms only, SCALE-Sim has no such option): os keeps a second
accumulator per PE, so the finished outputs shift out while the next fold accumulates (a fold every max(K, R)
cycles); is keeps a second input register, the mirror of double-buffered ws (a fold every max(N, R) cycles).
"""
import itertools
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Tile:
    m: int
    n: int
    k: int

    def key(self):
        return {"TILE_M": self.m, "TILE_N": self.n, "TILE_K": self.k}


def pad(x, lanes):
    """PyTorchSim pads a dim to a multiple of the lane count, or of 8 if it is no larger than one lane."""
    f = lanes if x > lanes else 8
    return (x + f - 1) // f * f


def _divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def candidates(M, N, K, lanes, spad_per_lane, elem_bytes=4, n_extra=0, n_prologue=0, op_bytes=None,
               db=(True, True, True)):
    """Feasible tiles in gemm_combination_mapping's loop order (K, M, N), with the scratchpad bytes each uses.

    n_extra: extra output-sized buffers of fused epilogues; n_prologue: extra input-sized buffers of prologues.
    op_bytes: (X, W, output tile) bytes per element instead of elem_bytes for all three (part 3a: int8 X and W with
    an int32 accumulator is (1, 1, 4)).
    db: which of (X, W, Y) are double-buffered; an operand holds (1 + db) copies, and the tile is feasible iff all
    copies fit the scratchpad (the default is the half-scratchpad rule, exactly)."""
    xb, wb, yb = op_bytes or (elem_bytes,) * 3
    cx, cw, cy = (1 + bool(d) for d in db)
    spad, lane_cap = spad_per_lane * lanes, spad_per_lane
    K = max(K, 8)
    Mp, Np, Kp = pad(M, lanes), pad(N, lanes), pad(K, lanes)
    rng = lambda X, Xp: [d * lanes for d in _divisors(Xp // lanes)] if X > lanes else [Xp]
    per_lane = lambda a, b: max(a * ((b + lanes - 1) // lanes), 2)
    out = []
    for tk in rng(K, Kp):
        for tm in rng(M, Mp):
            for tn in rng(N, Np):
                used = tm * tk * (1 + n_prologue) * xb + tk * tn * wb + tm * tn * (1 + n_extra) * yb
                lane = (per_lane(tk, tn) * wb + per_lane(tm * (1 + n_prologue), tk) * xb
                        + per_lane(tm * (1 + n_extra), tn) * yb)
                used_c = (tm * tk * (1 + n_prologue) * xb * cx + tk * tn * wb * cw
                          + tm * tn * (1 + n_extra) * yb * cy)
                lane_c = (per_lane(tk, tn) * wb * cw + per_lane(tm * (1 + n_prologue), tk) * xb * cx
                          + per_lane(tm * (1 + n_extra), tn) * yb * cy)
                if used_c < spad and lane_c < lane_cap:
                    out.append((used, Tile(tm, tn, tk)))
    return out


def heuristic_tile(M, N, K, lanes, spad_per_lane, elem_bytes=4, n_extra=0, n_prologue=0, op_bytes=None):
    """PyTorchSim's heuristic: most scratchpad used (stable sort, so the first tile in loop order wins ties)."""
    c = candidates(M, N, K, lanes, spad_per_lane, elem_bytes, n_extra, n_prologue, op_bytes)
    return max(c, key=lambda t: t[0])[1] if c else Tile(lanes, lanes, lanes)


def dram_bytes(M, N, K, tile, elem_bytes=4, op_bytes=None):
    """Modelled DRAM bytes per operand for one GEMM under `tile`; op_bytes: (X, W, Y written) bytes per element
    instead of elem_bytes for all three."""
    xb, wb, yb = op_bytes or (elem_bytes,) * 3
    return {"W": wb * K * N * math.ceil(M / tile.m),
            "X": xb * M * K * math.ceil(N / tile.n),
            "Y": yb * M * N}


def compulsory_bytes(M, N, K, elem_bytes=4):
    return elem_bytes * (K * N + M * K + M * N)


def min_traffic_tile(M, N, K, lanes, spad_per_lane, elem_bytes=4, n_extra=0, n_prologue=0, op_bytes=None,
                     out_bytes=None):
    """Least modelled DRAM traffic; ties broken by fewer K steps, then by the larger M x N tile.

    op_bytes: (X, W, output tile in the scratchpad) bytes per element for the scratchpad check; out_bytes: bytes per
    element of the output written to DRAM (default: the output tile's)."""
    c = candidates(M, N, K, lanes, spad_per_lane, elem_bytes, n_extra, n_prologue, op_bytes)
    if not c:
        return Tile(lanes, lanes, lanes)
    dram = None
    if op_bytes:
        dram = (op_bytes[0], op_bytes[1], op_bytes[2] if out_bytes is None else out_bytes)
    return min((t for _, t in c),
               key=lambda t: (sum(dram_bytes(M, N, K, t, elem_bytes, dram).values()), -t.k, -t.m * t.n))


def nodb_bytes(M, N, K, tile, db, op_bytes, out_bytes=None):
    """DRAM bytes of the single-buffered operands (X, W, Y with db False): their loads are not overlapped.
    out_bytes: bytes per element of Y written to DRAM (default op_bytes[2], the accumulator width)."""
    d = dram_bytes(M, N, K, tile, op_bytes=(op_bytes[0], op_bytes[1], op_bytes[2] if out_bytes is None else out_bytes))
    return float(sum(d[o] for o, f in zip("XWY", db) if not f))


def min_traffic_any_db(M, N, K, lanes, spad_per_lane, elem_bytes=4, op_bytes=None, out_bytes=None,
                       n_extra=0, n_prologue=0):
    """Least DRAM traffic over all eight double-buffering patterns of (X, W, Y): (Tile, db). Ties prefer more
    double-buffered operands, then min_traffic_tile's order (fewer K steps, larger M x N tile)."""
    dram = None
    if op_bytes:
        dram = (op_bytes[0], op_bytes[1], op_bytes[2] if out_bytes is None else out_bytes)
    best = None
    for db in itertools.product((True, False), repeat=3):
        for _, t in candidates(M, N, K, lanes, spad_per_lane, elem_bytes, n_extra, n_prologue, op_bytes, db):
            key = (sum(dram_bytes(M, N, K, t, elem_bytes, dram).values()), -sum(db), -t.k, -t.m * t.n)
            if best is None or key < best[0]:
                best = (key, t, db)
    return (Tile(lanes, lanes, lanes), (True,) * 3) if best is None else (best[1], best[2])


def streamed_rows(M, tile, lanes):
    """Rows each weight block streams per M tile: PyTorchSim streams the padded tile (TILE_M, a multiple of the lane
    count, TOG latency SUB_TILE_M per lanes-row sub-tile) unless M fits one lane block (latency M, mlir_gemm_template.py
    `TOG_latency`)."""
    return M if M <= lanes else tile.m


def scalesim_rows(M, N, K, tile, lanes):
    """SCALE-Sim GEMMs (M_t, N, K, count) equivalent to `tile`: one per M tile."""
    return [(streamed_rows(M, tile, lanes), N, K, math.ceil(M / tile.m))]


def ws_cycles(M, N, K, rows, cols, double_buffer=True, preload_free=False):
    """Analytical WS array cycles of one GEMM streaming M rows (stall-free), as SCALE-Sim computes them.

    Each of the ceil(K/rows) x ceil(N/cols) folds is weight load (rows) + stream (M) + fill/drain; serialised in
    SCALE-Sim's original model (2*rows + cols + M - 2 per fold), overlapped with double-buffered weights (one fold
    every max(M, rows) cycles after the first; every M cycles with preload_free, PyTorchSim's assumption)."""
    folds = math.ceil(K / rows) * math.ceil(N / cols)
    fold_len = 2 * rows + cols + M - 2
    if not double_buffer:
        return folds * fold_len
    return (folds - 1) * (M if preload_free else max(M, rows)) + fold_len


def os_cycles(M, N, K, rows, cols):
    """Output-stationary array cycles of one GEMM: K operand pairs streamed, then the results shifted out row by row.
    The last PE finishes at rows + cols + K - 2 and its column still needs `rows` cycles to leave the array."""
    return math.ceil(M / rows) * math.ceil(N / cols) * (K + 2 * rows + cols - 2)


def os_cycles_scalesim(M, N, K, rows, cols):
    """SCALE-Sim's output-stationary count: `rows` cycles per fold shorter than os_cycles, because it writes the bottom
    row before that row has read its last input. Used only to check SCALE-Sim's runs."""
    return math.ceil(M / rows) * math.ceil(N / cols) * (K + rows + cols - 2)


def is_cycles(M, N, K, rows, cols):
    """Input-stationary array cycles of one GEMM (SCALE-Sim's model: the mirror of serialised ws, N streamed)."""
    return math.ceil(K / rows) * math.ceil(M / cols) * (2 * rows + cols + N - 2)


def os_db_cycles(M, N, K, rows, cols):
    """Output-stationary with double-buffered accumulators: one fold every max(K, rows) cycles, one fill/drain."""
    folds = math.ceil(M / rows) * math.ceil(N / cols)
    return (folds - 1) * max(K, rows) + K + 2 * rows + cols - 2


def is_db_cycles(M, N, K, rows, cols):
    """Input-stationary with double-buffered inputs: one fold every max(N, rows) cycles, one fill/drain."""
    folds = math.ceil(K / rows) * math.ceil(M / cols)
    return (folds - 1) * max(N, rows) + 2 * rows + cols + N - 2


def array_cycles(dataflow, M, N, K, rows, cols, preload_free=False):
    """Array cycles of one GEMM streaming M rows under a dataflow: ws (double-buffered), ws_serial, os, is,
    os_db, is_db."""
    if dataflow == "os_db":
        return os_db_cycles(M, N, K, rows, cols)
    if dataflow == "is_db":
        return is_db_cycles(M, N, K, rows, cols)
    if dataflow == "ws":
        return ws_cycles(M, N, K, rows, cols, preload_free=preload_free)
    if dataflow == "ws_serial":
        return ws_cycles(M, N, K, rows, cols, double_buffer=False)
    return (os_cycles if dataflow == "os" else is_cycles)(M, N, K, rows, cols)
