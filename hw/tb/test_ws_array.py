"""Testbench of the N x N weight-stationary PE grid (hw/rtl/ws_array.sv), Tasks 4-5.

Module under test: ws_array #(parameter int N = 4, ACC_W = 32)
  clk, rst_n     clock; active-low synchronous reset
  a_in           logic [N-1:0][7:0]        activation of row r (K index r), skewed by the caller (row r r cycles late)
  a_first        logic [N-1:0]             1 with the first activation of a fold in row r (skewed like a_in)
  w_in           logic [N-1:0][7:0]        top of the weight load chain of column c (N index c), skewed (column c
                                           c cycles late)
  w_load         logic [N-1:0]             column c's load chain shifts (skewed like w_in)
  w_commit       logic [N-1:0]             column c copies its chain into the shadow registers (skewed)
  p_out          logic [N-1:0][ACC_W-1:0]  partial sum leaving the bottom of column c

Schedule driven here (and later by ws_core), in drive cycles (inputs sampled by rising edge t + 1):
  fold f starts at T_f = N + f * max(M, N): row r gets X_f[t - T_f - r, r], a_first on its first row;
  fold f's weights load at E_f = 0 for f = 0, T_{f-1} otherwise: column c shifts in drive cycles
  E_f + c ... E_f + c + N - 1, taking W_f[N - 1 - j, c] in shift j, and commits in its last shift cycle.
  After rising edge e, column c shows Y_f[e - T_f - N - c, c] for the fold whose window contains it.
Last psum edge = T_last + M + 2N - 2 = (F - 1) max(M, N) + 3N + M - 2 = mapping.ws_cycles (golden.tile_cycles).
"""
import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge

from conftest import pack, run_sim, unpack
from golden import gemm_i32, tile_cycles

ACC_W = 32
INPUTS = ("a_in", "a_first", "w_in", "w_load", "w_commit")


def dims(dut):
    return len(dut.a_in) // 8


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, 1, unit="ns").start())
    dut.rst_n.value = 0
    dut.en.value = 1
    for s in INPUTS:
        getattr(dut, s).value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1


async def run_folds(dut, folds):
    """folds: list of (W (N x N int8), X (M x N int8)), all with the same M. Drives the schedule above and returns
    (list of Y_f (M x N), last psum edge)."""
    n = dims(dut)
    m_rows = folds[0][1].shape[0]
    period = max(m_rows, n)
    starts = [n + f * period for f in range(len(folds))]
    loads = [0] + starts[:-1]
    ys = [np.zeros((m_rows, n), dtype=np.int64) for _ in folds]
    last_edge = starts[-1] + m_rows + 2 * n - 2
    seen_last = None
    for t in range(last_edge + 2):
        a, af = [0] * n, [0] * n
        for f, (_, x) in enumerate(folds):
            for r in range(n):
                m = t - starts[f] - r
                if 0 <= m < m_rows:
                    a[r], af[r] = int(x[m, r]), int(m == 0)
        w, wl, wc = [0] * n, [0] * n, [0] * n
        for f, (wf, _) in enumerate(folds):
            for c in range(n):
                j = t - loads[f] - c
                if 0 <= j < n:
                    w[c], wl[c], wc[c] = int(wf[n - 1 - j, c]), 1, int(j == n - 1)
        dut.a_in.value = pack(a, 8)
        dut.a_first.value = pack(af, 1)
        dut.w_in.value = pack(w, 8)
        dut.w_load.value = pack(wl, 1)
        dut.w_commit.value = pack(wc, 1)
        await RisingEdge(dut.clk)
        await ReadOnly()
        e = t + 1
        out = unpack(dut.p_out.value.to_unsigned(), n, ACC_W)
        for f in range(len(folds)):
            for c in range(n):
                m = e - starts[f] - n - c
                if 0 <= m < m_rows:
                    ys[f][m, c] = out[c]
                    if f == len(folds) - 1 and m == m_rows - 1 and c == n - 1:
                        seen_last = e
        await FallingEdge(dut.clk)
    for s in INPUTS:
        getattr(dut, s).value = 0
    return ys, seen_last


@cocotb.test()
async def test_array_2x2(dut):
    """N = 2, W = [[1, 2], [3, 4]], X = [[5, 6], [7, 8]] -> Y = X @ W = [[23, 34], [31, 46]]."""
    await reset(dut)
    w = np.array([[1, 2], [3, 4]], dtype=np.int8)
    x = np.array([[5, 6], [7, 8]], dtype=np.int8)
    (y,), _ = await run_folds(dut, [(w, x)])
    assert y.tolist() == [[23, 34], [31, 46]], f"Y = {y.tolist()}"


@cocotb.test()
async def test_array_random(dut):
    """Random int8 X (M = 3N) and W (N x N) -> Y equals golden.gemm_i32."""
    n = dims(dut)
    rng = np.random.default_rng(n)
    await reset(dut)
    w = rng.integers(-128, 128, size=(n, n), dtype=np.int8)
    x = rng.integers(-128, 128, size=(3 * n, n), dtype=np.int8)
    (y,), _ = await run_folds(dut, [(w, x)])
    exp = gemm_i32(x, w)
    assert np.array_equal(y, exp), f"mismatch at {np.argwhere(y != exp)[:5].tolist()}"


@cocotb.test()
async def test_array_latency(dut):
    """M = 1, one fold: the result of column N-1 appears 2N - 1 rising edges after the edge that samples X[0, 0]
    (fill + drain of one row: rows + cols - 1); with the N weight-load cycles first, the last psum edge is
    3N + M - 2 = tile_cycles(1, N, N, N)."""
    n = dims(dut)
    await reset(dut)
    w = np.ones((n, n), dtype=np.int8)
    x = np.full((1, n), 3, dtype=np.int8)
    (y,), last = await run_folds(dut, [(w, x)])
    assert y[0, n - 1] == 3 * n
    assert last - n == 2 * n - 1, f"column N-1 at edge {last - n} after X[0, 0], expected {2 * n - 1}"
    assert last == tile_cycles(1, n, n, n)


@cocotb.test()
async def test_array_two_folds_overlapped(dut):
    """Two weight blocks W0, W1 with M = 2N rows each; W1 is loaded while the W0 stream runs. Both folds equal
    gemm_i32."""
    n = dims(dut)
    rng = np.random.default_rng(100 + n)
    await reset(dut)
    folds = [(rng.integers(-128, 128, size=(n, n), dtype=np.int8),
              rng.integers(-128, 128, size=(2 * n, n), dtype=np.int8)) for _ in range(2)]
    ys, _ = await run_folds(dut, folds)
    for f, (w, x) in enumerate(folds):
        assert np.array_equal(ys[f], gemm_i32(x, w)), f"fold {f} wrong"


@cocotb.test()
async def test_array_fold_period(dut):
    """N = 8, 4 folds of M = 8 rows (the folds of a 16 x 16 weight with K = N_out = 16): a new fold every
    max(M, N) = 8 cycles; every fold exact; the last psum leaves at golden.tile_cycles(8, 16, 16, 8) = 54 edges
    after the first weight-load cycle."""
    n = dims(dut)
    rng = np.random.default_rng(7)
    await reset(dut)
    folds = [(rng.integers(-128, 128, size=(n, n), dtype=np.int8),
              rng.integers(-128, 128, size=(8, n), dtype=np.int8)) for _ in range(4)]
    ys, last = await run_folds(dut, folds)
    for f, (w, x) in enumerate(folds):
        assert np.array_equal(ys[f], gemm_i32(x, w)), f"fold {f} wrong"
    assert last == tile_cycles(8, 2 * n, 2 * n, n) == 54, f"last psum at edge {last}"


@cocotb.test()
async def test_array_thin_folds(dut):
    """M = 1 < N: folds every N cycles (max(M, N)); 3 folds exact."""
    n = dims(dut)
    rng = np.random.default_rng(200 + n)
    await reset(dut)
    folds = [(rng.integers(-128, 128, size=(n, n), dtype=np.int8),
              rng.integers(-128, 128, size=(1, n), dtype=np.int8)) for _ in range(3)]
    ys, last = await run_folds(dut, folds)
    for f, (w, x) in enumerate(folds):
        assert np.array_equal(ys[f], gemm_i32(x, w)), f"fold {f} wrong"
    assert last == tile_cycles(1, 3 * n, n, n)


def test_ws_array_runner():
    srcs = ["pe.sv", "ws_array.sv"]
    run_sim("ws_array", srcs, "test_ws_array", parameters={"N": 2, "ACC_W": ACC_W},
            testcase=["test_array_2x2", "test_array_random", "test_array_two_folds_overlapped",
                      "test_array_thin_folds"])
    run_sim("ws_array", srcs, "test_ws_array", parameters={"N": 4, "ACC_W": ACC_W},
            testcase=["test_array_random", "test_array_latency", "test_array_two_folds_overlapped",
                      "test_array_thin_folds"])
    run_sim("ws_array", srcs, "test_ws_array", parameters={"N": 8, "ACC_W": ACC_W},
            testcase=["test_array_random", "test_array_latency", "test_array_fold_period",
                      "test_array_thin_folds"])
