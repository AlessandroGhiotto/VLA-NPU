"""Testbench of the full tile (hw/rtl/ws_tile.sv), Task 8: ws_core + one rescale lane per column + scale registers.

Module under test: ws_tile #(parameter int N = 4, M_MAX = 64, ACC_W = 32, NOUT_MAX = 64)
  start, cfg_m, cfg_kb, cfg_nb       as ws_core (hw/tb/test_ws_core.py has the stream formats)
  cfg_out_bf16, cfg_zp               output format of this GEMM (sampled with start)
  cfg_row_scale                      1: multiply row m by its per-row scale (dynamic per-token quantization,
                                     bf16 output); 0: row scale 1.0
  rs_valid, rs_idx, rs_scale_bf16    per-row scales (bf16), written one row per cycle before start
  sc_valid, sc_idx, sc_m0, sc_shift, sc_scale_bf16
                                     per-output-column scales, written one column per cycle before start
  w_*, x_*                           weight and activation streams of ws_core
  y_valid / y_ready / y_data_i8 / y_data_bf / y_last_row
                                     one rescaled row per accepted cycle, rows in order m within N block nb;
                                     y_ready low stalls the whole tile (rescale lanes and ws_core)
  done                               one-cycle pulse when the last row is accepted; busy_cycles as ws_core
"""
import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, Timer

from conftest import log_cycles, pack, run_sim, unpack
from golden import gemm_i32, quant_scale, requant_bf16, requant_bf16_rows, requant_i8, rne_bf16, tile_cycles


def dims(dut):
    return len(dut.x_data) // 8


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, 1, unit="ns").start())
    dut.rst_n.value = 0
    for s in ("start", "cfg_m", "cfg_kb", "cfg_nb", "cfg_out_bf16", "cfg_zp", "cfg_row_scale", "sc_valid", "sc_idx",
              "sc_m0", "sc_shift", "sc_scale_bf16", "rs_valid", "rs_idx", "rs_scale_bf16", "w_valid", "w_data",
              "x_valid", "x_data"):
        getattr(dut, s).value = 0
    dut.y_ready.value = 1
    for _ in range(2):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1


def make_scales(rng, nout, same=False):
    real = np.full(nout, 2.0 ** rng.uniform(-16, -10)) if same else 2.0 ** rng.uniform(-16, -10, nout)
    ms = [quant_scale(float(s)) for s in real]
    return (np.array([m for m, _ in ms]), np.array([s for _, s in ms]), rne_bf16(real.astype(np.float32)))


async def load_scales(dut, scales):
    m0, sh, bf = scales
    for i in range(len(m0)):
        dut.sc_valid.value = 1
        dut.sc_idx.value = i
        dut.sc_m0.value = int(m0[i])
        dut.sc_shift.value = int(sh[i])
        dut.sc_scale_bf16.value = int(bf[i])
        await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
    dut.sc_valid.value = 0


def streams(x, w, n):
    kb, nb = x.shape[1] // n, w.shape[1] // n
    wr, xr = [], []
    for b in range(nb):
        for k in range(kb):
            for j in range(n):
                wr.append(w[k * n + (n - 1 - j), b * n:(b + 1) * n])
            for m in range(x.shape[0]):
                xr.append(x[m, k * n:(k + 1) * n])
    return wr, xr


async def load_row_scales(dut, rows):
    for i, v in enumerate(rows):
        dut.rs_valid.value = 1
        dut.rs_idx.value = i
        dut.rs_scale_bf16.value = int(v)
        await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
    dut.rs_valid.value = 0


async def run_gemm(dut, x, w, bf, zp=0, rng=None, p_bubble=0.0, p_stall=0.0, on_cycle=None, s_rows=None,
                   max_cycles=10 ** 6, row_scale=False):
    """One GEMM through the tile. p_bubble: chance that an input stream is not valid in a cycle; p_stall: chance
    that y_ready is low. on_cycle(t): called every cycle (t = cycles since start). s_rows: list collecting the int32
    rows of ws_core inside the tile. Returns (Y as int8 or bf16 bits, busy_cycles, total cycles start -> done)."""
    n = dims(dut)
    m_rows, nout = x.shape[0], w.shape[1]
    wr, xr = streams(x, w, n)
    dut.cfg_m.value = m_rows
    dut.cfg_kb.value = x.shape[1] // n
    dut.cfg_nb.value = nout // n
    dut.cfg_out_bf16.value = int(bf)
    dut.cfg_zp.value = int(zp)
    dut.cfg_row_scale.value = int(row_scale)
    dut.start.value = 1
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.start.value = 0
    iw = ix = 0
    rows, lasts = [], []
    for t in range(1, max_cycles):
        if on_cycle is not None:
            on_cycle(t)
        bw = rng is not None and rng.random() < p_bubble
        bx = rng is not None and rng.random() < p_bubble
        dut.w_valid.value = int(iw < len(wr) and not bw)
        dut.w_data.value = pack(wr[iw], 8) if iw < len(wr) else 0
        dut.x_valid.value = int(ix < len(xr) and not bx)
        dut.x_data.value = pack(xr[ix], 8) if ix < len(xr) else 0
        yr = not (rng is not None and rng.random() < p_stall)
        dut.y_ready.value = int(yr)
        await Timer(1, unit="ps")
        w_acc = iw < len(wr) and not bw and int(dut.w_ready.value)
        x_acc = ix < len(xr) and not bx and int(dut.x_ready.value)
        if int(dut.y_valid.value) and yr:
            v = dut.y_data_bf.value.to_unsigned() if bf else dut.y_data_i8.value.to_unsigned()
            rows.append(unpack(v, n, 16, signed=False) if bf else unpack(v, n, 8))
            lasts.append(int(dut.y_last_row.value))
        if s_rows is not None and int(dut.u_core.s_valid.value) and int(dut.u_core.s_ready.value):
            s_rows.append(unpack(dut.u_core.s_data.value.to_unsigned(), n, 32))
        done = int(dut.done.value)
        await RisingEdge(dut.clk)
        iw += int(bool(w_acc))
        ix += int(bool(x_acc))
        if done:
            break
        await FallingEdge(dut.clk)
    else:
        raise AssertionError("tile never signalled done")
    await FallingEdge(dut.clk)
    dut.y_ready.value = 1
    assert iw == len(wr) and ix == len(xr)
    assert len(rows) == (nout // n) * m_rows, f"{len(rows)} rows"
    assert all(lasts[i] == int((i + 1) % m_rows == 0) for i in range(len(lasts)))
    y = np.zeros((m_rows, nout), dtype=np.int64)
    for i, r in enumerate(rows):
        b, m = divmod(i, m_rows)
        y[m, b * n:(b + 1) * n] = r
    return y, int(dut.busy_cycles.value), t


def expected(x, w, scales, bf, zp):
    acc = gemm_i32(x, w)
    m0, sh, sbf = scales
    if bf:
        return requant_bf16(acc, sbf[None, :]).astype(np.int64)
    return requant_i8(acc, m0[None, :], sh[None, :], zp).astype(np.int64)


async def check(dut, rng, m, k, nout, bf, test, same=False, **kw):
    n = dims(dut)
    x = rng.integers(-128, 128, (m, k), dtype=np.int8)
    w = rng.integers(-128, 128, (k, nout), dtype=np.int8)
    scales = make_scales(rng, nout, same)
    zp = int(rng.integers(-20, 21))
    await load_scales(dut, scales)
    y, busy, total = await run_gemm(dut, x, w, bf, zp, rng=rng, **kw)
    exp = expected(x, w, scales, bf, zp)
    assert np.array_equal(y, exp), f"{test} (M, K, Nout) = {(m, k, nout)}: mismatch at {np.argwhere(y != exp)[:4].tolist()}"
    model = tile_cycles(m, nout, k, n)
    assert busy == model, f"busy_cycles {busy}, model {model}"
    log_cycles(test=test, N=n, M=m, K=k, Nout=nout, M_MAX=64, busy_cycles=busy, model_cycles=model,
               total_cycles=total, extra_cycles=total - busy)
    return total - busy


@cocotb.test()
async def test_tile_i8(dut):
    """int8 output, N = 8, M in {1, 20, 64}, K = Nout = 16: bit-exact; extra cycles (start -> done minus busy)
    logged."""
    await reset(dut)
    rng = np.random.default_rng(1)
    extras = [await check(dut, rng, m, 16, 16, False, "tile i8") for m in (1, 20, 64)]
    assert len(set(extras)) == 1, f"extra cycles depend on M: {extras}"


@cocotb.test()
async def test_tile_bf16(dut):
    """bf16 output, N = 8, M in {1, 20, 64}, K = Nout = 16: bit-exact."""
    await reset(dut)
    rng = np.random.default_rng(2)
    for m in (1, 20, 64):
        await check(dut, rng, m, 16, 16, True, "tile bf16")


@cocotb.test()
async def test_tile_back_to_back(dut):
    """Three GEMMs with different shapes and formats, each started right after the previous done."""
    await reset(dut)
    rng = np.random.default_rng(3)
    for m, k, nout, bf in [(5, 8, 16, False), (64, 24, 8, True), (1, 8, 8, False)]:
        await check(dut, rng, m, k, nout, bf, "tile back-to-back")


@cocotb.test()
async def test_tile_backpressure(dut):
    """y_ready low on 30 % of cycles and the input streams not valid on 20 % of cycles: outputs still exact and in
    order, and busy_cycles (advancing cycles only) still equal the model."""
    await reset(dut)
    rng = np.random.default_rng(4)
    for m, bf in ((20, False), (3, True)):
        await check(dut, rng, m, 24, 16, bf, "tile backpressure", p_bubble=0.2, p_stall=0.3)


@cocotb.test()
async def test_tile_per_tensor(dut):
    """One scale for every column (per-tensor quantization): exact on both paths."""
    await reset(dut)
    rng = np.random.default_rng(5)
    for bf in (False, True):
        await check(dut, rng, 16, 16, 16, bf, "tile per-tensor", same=True)


@cocotb.test()
async def test_tile_fault_hook(dut):
    """Spec A7: N = 4. In the middle of a run, p_reg of the PE at row 1, column 2 is overwritten for one cycle with
    p_reg ^ 2^20: exactly one int32 result of column 2 differs from the golden GEMM, by +-2^20; the next GEMM is
    exact."""
    n = dims(dut)
    await reset(dut)
    rng = np.random.default_rng(6)
    m, k, nout = 8, 8, 8
    x = rng.integers(-128, 128, (m, k), dtype=np.int8)
    w = rng.integers(-128, 128, (k, nout), dtype=np.int8)
    scales = make_scales(rng, nout)
    await load_scales(dut, scales)
    pe = dut.u_core.u_array.g_r[1].g_c[2].u_pe
    hit = []

    def inject(t):                     # fold 0 streams rows 0..7 from t = N; PE (1, 2) sees them from t = N + 3
        if t == n + 6:
            v = pe.p_reg.value.to_signed()
            pe.p_reg.value = v ^ (1 << 20)
            hit.append(v)

    s_rows = []
    await run_gemm(dut, x, w, False, 0, on_cycle=inject, s_rows=s_rows)
    assert hit, "fault was not injected"
    acc = np.array(s_rows, dtype=np.int64)
    gold = gemm_i32(x, w).astype(np.int64)
    got = np.zeros_like(gold)
    for i, r in enumerate(acc):
        b, mm = divmod(i, m)
        got[mm, b * n:(b + 1) * n] = r
    diff = np.argwhere(got != gold)
    assert len(diff) == 1, f"{len(diff)} elements differ: {diff.tolist()}"
    (mm, col), = diff.tolist()
    assert col % n == 2, f"column {col}"
    assert abs(int(got[mm, col] - gold[mm, col])) == 1 << 20
    s_rows.clear()
    await check(dut, rng, 8, 8, 8, False, "tile after fault")


@cocotb.test()
async def test_tile_rows(dut):
    """Dynamic per-token quantization: per-row bf16 scales times per-column scales, bf16 output, N = 8, M in {20, 64},
    with stalls: bit-exact with golden.requant_bf16_rows; then a static GEMM (cfg_row_scale = 0) is exact again."""
    n = dims(dut)
    await reset(dut)
    rng = np.random.default_rng(7)
    for m, kw in ((20, {}), (64, {"p_bubble": 0.2, "p_stall": 0.3})):
        x = rng.integers(-128, 128, (m, 24), dtype=np.int8)
        w = rng.integers(-128, 128, (24, 16), dtype=np.int8)
        scales = make_scales(rng, 16)
        rows = rne_bf16(2.0 ** rng.uniform(-8, 0, m).astype(np.float32))
        await load_scales(dut, scales)
        await load_row_scales(dut, rows)
        y, busy, total = await run_gemm(dut, x, w, True, rng=rng, row_scale=True, **kw)
        exp = requant_bf16_rows(gemm_i32(x, w), scales[2][None, :], rows[:, None]).astype(np.int64)
        assert np.array_equal(y, exp), f"M = {m}: mismatch at {np.argwhere(y != exp)[:4].tolist()}"
        assert busy == tile_cycles(m, 16, 24, n)
    await check(dut, rng, 16, 16, 16, True, "tile after rows")


@cocotb.test()
async def test_tile_real_smolvla(dut):
    """Task 9: the first tile (at most 64 rows, full K, first 2N output columns) of four real SmolVLA layers
    (hw/stim/smolvla_*.npz from src/p4_rtl/dump_tiles.py), dynamic per-row scales, bf16 output: bit-exact. Skipped
    when the stimulus files are missing (they are not committed)."""
    import stimulus as S
    from conftest import REPO
    n = dims(dut)
    files = sorted((REPO / "hw" / "stim").glob("smolvla_*.npz"))
    if not files:
        return
    await reset(dut)
    for f in files:
        t = S.tiles(S.quantize_layer(f), n, 64)[0]
        x, w = t["x_i8"], t["w_i8"][:, :2 * n]
        m0, sh, sbf = t["m0"][:2 * n], t["shift"][:2 * n], t["scale_bf16"][:2 * n]
        await load_scales(dut, (m0, sh, sbf))
        await load_row_scales(dut, t["row_scale_bf16"])
        y, busy, total = await run_gemm(dut, x, w, True, row_scale=True)
        exp = requant_bf16_rows(gemm_i32(x, w), sbf[None, :], t["row_scale_bf16"][:, None]).astype(np.int64)
        assert np.array_equal(y, exp), f"{f.stem}: mismatch at {np.argwhere(y != exp)[:4].tolist()}"
        log_cycles(test=f"tile real {f.stem}", N=n, M=x.shape[0], K=x.shape[1], Nout=2 * n, M_MAX=64,
                   busy_cycles=busy, model_cycles=tile_cycles(x.shape[0], 2 * n, x.shape[1], n),
                   total_cycles=total, extra_cycles=total - busy)
        assert busy == tile_cycles(x.shape[0], 2 * n, x.shape[1], n)


def test_ws_tile_runner():
    srcs = ["pe.sv", "skew.sv", "ws_array.sv", "acc_buf.sv", "ws_core.sv", "rescale.sv", "ws_tile.sv"]
    run_sim("ws_tile", srcs, "test_ws_tile", parameters={"N": 8, "M_MAX": 64, "NOUT_MAX": 64},
            testcase=["test_tile_i8", "test_tile_bf16", "test_tile_back_to_back", "test_tile_backpressure",
                      "test_tile_per_tensor", "test_tile_rows", "test_tile_real_smolvla"])
    run_sim("ws_tile", srcs, "test_ws_tile", parameters={"N": 4, "M_MAX": 64, "NOUT_MAX": 64},
            testcase=["test_tile_fault_hook"])
