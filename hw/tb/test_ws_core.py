"""Testbench of the array core with K-fold accumulation (hw/rtl/ws_core.sv + acc_buf.sv), Task 6.

Module under test: ws_core #(parameter int N = 4, M_MAX = 64, ACC_W = 32)
  start, cfg_m, cfg_kb, cfg_nb   one GEMM: cfg_m rows (1..M_MAX), cfg_kb K blocks, cfg_nb N blocks (K and N padded
                                 to multiples of N by the caller); sampled when start = 1 and the core is idle
  w_valid / w_ready / w_data     one weight row per accepted cycle (packed [N-1:0][7:0], lane c = column c); folds in
                                 order nb outer, kb inner (K-first); inside a fold the N rows of the block are sent
                                 LAST ROW FIRST (row N-1, N-2, ..., 0), the order the load chain needs
  x_valid / x_ready / x_data     row m of K block kb: X[m, kb*N : kb*N + N] (lane r = K index r); m = 0..cfg_m-1 for
                                 every fold (the activation block is sent again for every N block)
  s_valid / s_ready / s_data     one result row (int32, packed) per accepted cycle: Y[m, nb*N : nb*N + N] in order nb,
                                 m; s_last_row marks m = cfg_m - 1
  done                           one-cycle pulse after the last result row
  busy_cycles                    advancing cycles from the first weight-row cycle to the cycle the last partial sum
                                 leaves the array (compared with golden.tile_cycles)
The testbench keeps every stream valid (and s_ready high), so the core never stalls here.
"""
import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, Timer

from conftest import BUILD, log_cycles, pack, run_sim, unpack
from golden import gemm_i32, tile_cycles, tile_cycles_split

ACC_W = 32


def dims(dut):
    return len(dut.x_data) // 8


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, 1, unit="ns").start())
    dut.rst_n.value = 0
    for s in ("start", "cfg_m", "cfg_kb", "cfg_nb", "w_valid", "w_data", "x_valid", "x_data"):
        getattr(dut, s).value = 0
    dut.s_ready.value = 1
    for _ in range(2):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1


def streams(x, w, n):
    """Weight rows and activation rows in the core's stream order for X (M x K) and W (K x Nout)."""
    kb, nb = x.shape[1] // n, w.shape[1] // n
    wr, xr = [], []
    for b in range(nb):
        for k in range(kb):
            for j in range(n):
                wr.append(w[k * n + (n - 1 - j), b * n:(b + 1) * n])
            for m in range(x.shape[0]):
                xr.append(x[m, k * n:(k + 1) * n])
    return wr, xr


async def run_gemm(dut, x, w, max_cycles=10 ** 7, rng=None, p_bubble=0.0, p_stall=0.0):
    """One GEMM through the core (by default with always-valid streams; with rng, an input stream is not valid with
    probability p_bubble and s_ready is low with probability p_stall). Returns (Y (M x Nout), busy_cycles, last_row
    flags)."""
    n = dims(dut)
    m_rows, k = x.shape
    nout = w.shape[1]
    wr, xr = streams(x, w, n)
    dut.cfg_m.value = m_rows
    dut.cfg_kb.value = k // n
    dut.cfg_nb.value = nout // n
    dut.start.value = 1
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.start.value = 0
    iw = ix = 0
    rows, lasts = [], []
    for _ in range(max_cycles):
        bw = rng is not None and rng.random() < p_bubble
        bx = rng is not None and rng.random() < p_bubble
        sr = not (rng is not None and rng.random() < p_stall)
        dut.w_valid.value = int(iw < len(wr) and not bw)
        dut.w_data.value = pack(wr[iw], 8) if iw < len(wr) else 0
        dut.x_valid.value = int(ix < len(xr) and not bx)
        dut.x_data.value = pack(xr[ix], 8) if ix < len(xr) else 0
        dut.s_ready.value = int(sr)
        await Timer(1, unit="ps")
        w_acc = iw < len(wr) and not bw and int(dut.w_ready.value)
        x_acc = ix < len(xr) and not bx and int(dut.x_ready.value)
        if int(dut.s_valid.value) and sr:
            rows.append(unpack(dut.s_data.value.to_unsigned(), n, ACC_W))
            lasts.append(int(dut.s_last_row.value))
        done = int(dut.done.value)
        await RisingEdge(dut.clk)
        iw += int(bool(w_acc))
        ix += int(bool(x_acc))
        if done:
            break
        await FallingEdge(dut.clk)
    else:
        raise AssertionError("core never signalled done")
    await FallingEdge(dut.clk)
    dut.s_ready.value = 1
    assert iw == len(wr) and ix == len(xr), f"streams not fully consumed: w {iw}/{len(wr)}, x {ix}/{len(xr)}"
    y = np.zeros((m_rows, nout), dtype=np.int64)
    nb = nout // n
    assert len(rows) == nb * m_rows, f"{len(rows)} result rows, expected {nb * m_rows}"
    for i, r in enumerate(rows):
        b, m = divmod(i, m_rows)
        y[m, b * n:(b + 1) * n] = r
    return y, int(dut.busy_cycles.value), lasts


def rand(rng, shape):
    return rng.integers(-128, 128, size=shape, dtype=np.int8)


async def check(dut, m, k, nout, seed, m_max):
    n = dims(dut)
    rng = np.random.default_rng(seed)
    x, w = rand(rng, (m, k)), rand(rng, (k, nout))
    y, busy, lasts = await run_gemm(dut, x, w)
    exp = gemm_i32(x, w)
    assert np.array_equal(y, exp), f"(M, K, Nout) = {(m, k, nout)}: mismatch at {np.argwhere(y != exp)[:5].tolist()}"
    model = tile_cycles(m, nout, k, n)
    log_cycles(test="core", N=n, M=m, K=k, Nout=nout, M_MAX=m_max, busy_cycles=busy, model_cycles=model)
    assert busy == model, f"(M, K, Nout) = {(m, k, nout)}: busy_cycles {busy}, model {model}"
    assert sum(lasts) == nout // n and all(lasts[i] == int((i + 1) % m == 0) for i in range(len(lasts)))


@cocotb.test()
async def test_core_single_fold(dut):
    """N = M = K = Nout = 4: one fold, outputs equal gemm_i32, cycles equal the model."""
    await reset(dut)
    await check(dut, 4, 4, 4, seed=1, m_max=64)


@cocotb.test()
async def test_core_random_n4(dut):
    """N = 4: (M, K, Nout) in (1, 8, 8), (3, 16, 4); outputs exact, busy_cycles == tile_cycles."""
    await reset(dut)
    for i, (m, k, nout) in enumerate([(1, 8, 8), (3, 16, 4)]):
        await check(dut, m, k, nout, seed=10 + i, m_max=64)


@cocotb.test()
async def test_core_random_n8(dut):
    """N = 8: (M, K, Nout) in (64, 32, 16), (50, 64, 24); outputs exact, busy_cycles == tile_cycles."""
    await reset(dut)
    for i, (m, k, nout) in enumerate([(64, 32, 16), (50, 64, 24)]):
        await check(dut, m, k, nout, seed=20 + i, m_max=64)


@cocotb.test()
async def test_core_extremes(dut):
    """Review Focus 1: N = M = 8, K = 16384 (the largest K of the five workloads), X = W = -128: every output is
    16384 * 16384 = 2^28, exact (no overflow in int32)."""
    n = dims(dut)
    await reset(dut)
    k = 16384
    x = np.full((8, k), -128, dtype=np.int8)
    w = np.full((k, n), -128, dtype=np.int8)
    y, busy, _ = await run_gemm(dut, x, w)
    assert (y == 2 ** 28).all(), f"values {np.unique(y)[:5]}"
    assert busy == tile_cycles(8, n, k, n)


@cocotb.test()
async def test_core_thin(dut):
    """Review Focus 2: M = 1, N = 8, K = Nout = 64: exact, busy_cycles == tile_cycles(1, 64, 64, 8)."""
    await reset(dut)
    await check(dut, 1, 64, 64, seed=30, m_max=64)


@cocotb.test()
async def test_core_split(dut):
    """Review Focus 5: M = 150 with M_MAX = 64, sent as three calls of 64 + 64 + 22 rows: the joined output is exact
    and the summed busy_cycles equal golden.tile_cycles_split(150, 16, 32, 8, 64)."""
    n = dims(dut)
    await reset(dut)
    rng = np.random.default_rng(40)
    x, w = rand(rng, (150, 32)), rand(rng, (32, 16))
    ys, total = [], 0
    for lo in range(0, 150, 64):
        y, busy, _ = await run_gemm(dut, x[lo:lo + 64], w)
        ys.append(y)
        total += busy
    assert np.array_equal(np.vstack(ys), gemm_i32(x, w))
    model = tile_cycles_split(150, 16, 32, n, 64)
    log_cycles(test="core split", N=n, M=150, K=32, Nout=16, M_MAX=64, busy_cycles=total, model_cycles=model)
    assert total == model, f"busy {total}, model {model}"


@cocotb.test()
async def test_core_stalls(dut):
    """Input streams not valid on 25 % of cycles and s_ready low on 30 %: every result row is sent exactly once and
    exact, and busy_cycles (advancing cycles) still equal the model."""
    n = dims(dut)
    await reset(dut)
    rng = np.random.default_rng(50)
    for m, k, nout in [(20, 24, 16), (3, 16, 8)]:
        x, w = rand(rng, (m, k)), rand(rng, (k, nout))
        y, busy, _ = await run_gemm(dut, x, w, rng=rng, p_bubble=0.25, p_stall=0.3)
        assert np.array_equal(y, gemm_i32(x, w))
        assert busy == tile_cycles(m, nout, k, n), (busy, tile_cycles(m, nout, k, n))


def test_ws_core_runner():
    srcs = ["pe.sv", "skew.sv", "ws_array.sv", "acc_buf.sv", "ws_core.sv"]
    (BUILD / "cycles_check.csv").unlink(missing_ok=True)
    run_sim("ws_core", srcs, "test_ws_core", parameters={"N": 4, "M_MAX": 64, "ACC_W": ACC_W},
            testcase=["test_core_single_fold", "test_core_random_n4"])
    run_sim("ws_core", srcs, "test_ws_core", parameters={"N": 8, "M_MAX": 64, "ACC_W": ACC_W},
            testcase=["test_core_random_n8", "test_core_extremes", "test_core_thin", "test_core_split",
                      "test_core_stalls"])
