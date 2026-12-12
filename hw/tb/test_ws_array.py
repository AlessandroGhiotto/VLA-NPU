"""Testbench of the N x N weight-stationary PE grid (hw/rtl/ws_array.sv), Task 4.

Module under test: ws_array #(parameter int N = 4, ACC_W = 32)
  clk, rst_n     clock; active-low synchronous reset
  a_in           logic [N-1:0][7:0]        activation of row r (K index r), already skewed by the caller
  w_in           logic [N-1:0][7:0]        top of the weight chain of column c (N index c)
  w_load         1: every PE shifts its weight down the column (top row takes w_in)
  p_out          logic [N-1:0][ACC_W-1:0]  partial sum leaving the bottom of column c
Weight loading: with w_load high for N cycles, the row presented on w_in in cycle t ends in array row N-1-t,
so the caller presents W[N-1-t, :] in cycle t.
Timing (derived in the plan): drive cycle t = the inputs sampled by rising edge t+1. Row r gets X[t-r, r] in drive
cycle t. After rising edge e, column c shows Y[e - N - c, c].
"""
import random

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge

from conftest import pack, run_sim, unpack
from golden import gemm_i32

ACC_W = 32


def dims(dut):
    return len(dut.a_in) // 8


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, 1, unit="ns").start())
    dut.rst_n.value = 0
    dut.a_in.value = 0
    dut.w_in.value = 0
    dut.w_load.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1


async def load_weights(dut, w):
    """w: (N, N) int8, W[k, n]. N cycles of w_load; returns at a falling edge with w_load low."""
    n = w.shape[0]
    for t in range(n):
        dut.w_in.value = pack(w[n - 1 - t, :], 8)
        dut.w_load.value = 1
        await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
    dut.w_load.value = 0
    dut.w_in.value = 0


async def stream(dut, x):
    """x: (M, N) int8. Drives the skewed rows and collects Y (M, N) from p_out. Returns (Y, {(m, c): edge})."""
    n = dims(dut)
    m_rows = x.shape[0]
    y = np.zeros((m_rows, n), dtype=np.int64)
    when = {}
    last_edge = m_rows + 2 * n + 1
    for t in range(last_edge):
        row = [int(x[t - r, r]) if 0 <= t - r < m_rows else 0 for r in range(n)]
        dut.a_in.value = pack(row, 8)
        await RisingEdge(dut.clk)
        await ReadOnly()
        e = t + 1
        out = unpack(dut.p_out.value.to_unsigned(), n, ACC_W)
        for c in range(n):
            m = e - n - c
            if 0 <= m < m_rows:
                y[m, c] = out[c]
                when[(m, c)] = e
        await FallingEdge(dut.clk)
    dut.a_in.value = 0
    return y, when


@cocotb.test()
async def test_array_2x2(dut):
    """N = 2, W = [[1, 2], [3, 4]], X = [[5, 6], [7, 8]] -> Y = X @ W = [[23, 34], [31, 46]]."""
    await reset(dut)
    w = np.array([[1, 2], [3, 4]], dtype=np.int8)
    x = np.array([[5, 6], [7, 8]], dtype=np.int8)
    await load_weights(dut, w)
    y, _ = await stream(dut, x)
    assert y.tolist() == [[23, 34], [31, 46]], f"Y = {y.tolist()}"


@cocotb.test()
async def test_array_random(dut):
    """Random int8 X (M = 3N) and W (N x N) -> Y equals golden.gemm_i32."""
    n = dims(dut)
    rng = np.random.default_rng(n)
    await reset(dut)
    w = rng.integers(-128, 128, size=(n, n), dtype=np.int8)
    x = rng.integers(-128, 128, size=(3 * n, n), dtype=np.int8)
    await load_weights(dut, w)
    y, _ = await stream(dut, x)
    exp = gemm_i32(x, w)
    assert np.array_equal(y, exp), f"mismatch at {np.argwhere(y != exp)[:5].tolist()}"


@cocotb.test()
async def test_array_latency(dut):
    """N = 4, M = 1: the result of column N-1 appears exactly 2N - 1 rising edges after the edge that samples
    X[0, 0] (fill + drain of one row: rows + cols - 1)."""
    n = dims(dut)
    await reset(dut)
    w = np.ones((n, n), dtype=np.int8)
    x = np.full((1, n), 3, dtype=np.int8)
    await load_weights(dut, w)
    y, when = await stream(dut, x)
    assert y[0, n - 1] == 3 * n
    assert when[(0, n - 1)] == 2 * n - 1, f"column N-1 at edge {when[(0, n - 1)]}, expected {2 * n - 1}"


def test_ws_array_runner():
    srcs = ["pe.sv", "ws_array.sv"]
    run_sim("ws_array", srcs, "test_ws_array", parameters={"N": 2, "ACC_W": ACC_W},
            testcase=["test_array_2x2", "test_array_random"])
    for n in (4, 8):
        run_sim("ws_array", srcs, "test_ws_array", parameters={"N": n, "ACC_W": ACC_W},
                testcase=["test_array_random", "test_array_latency"])
