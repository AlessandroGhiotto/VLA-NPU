"""Testbench of the rescale lane (hw/rtl/rescale.sv), Task 7: bit-exact with golden.requant_i8 / requant_bf16.

Module under test: rescale #(parameter int ACC_W = 32)
  in_valid, acc (signed ACC_W)   one accumulator per cycle
  m0 (31 bit), shift (6 bit), zp (signed 8)   int8 path: sat8(((acc * m0) + 2^(shift-1)) >>> shift + zp)
  scale_bf16 (16)                bf16 path: bf16(bf16(acc) * scale * scale_row), each rounding to nearest even
  scale_row_bf16 (16)            per-row (per-token) scale of dynamic quantization; 1.0 (0x3F80) for static scales
  out_bf16                       1: bf16 path, 0: int8 path (only that path's registers load)
  en                             0 holds the pipeline (the tile's stall)
  out_valid, out_i8, out_bf      RESCALE_LAT cycles after the input
"""
import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, Timer

from conftest import run_sim
from golden import quant_scale, requant_bf16, requant_bf16_rows, requant_i8, rne_bf16

LAT = 5          # RESCALE_LAT


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, 1, unit="ns").start())
    dut.rst_n.value = 0
    dut.en.value = 1
    for s in ("in_valid", "acc", "m0", "shift", "zp", "scale_bf16", "out_bf16"):
        getattr(dut, s).value = 0
    dut.scale_row_bf16.value = 0x3F80
    for _ in range(2):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1


async def stream(dut, cases, bf):
    """Drive one case per cycle; return the outputs seen with out_valid, in order. cases: (acc, m0, shift, zp, scale)
    or (acc, m0, shift, zp, scale, scale_row)."""
    outs = []
    dut.out_bf16.value = int(bf)
    for i in range(len(cases) + LAT + 2):
        if i < len(cases):
            acc, m0, sh, zp, sc = cases[i][:5]
            dut.scale_row_bf16.value = int(cases[i][5]) if len(cases[i]) > 5 else 0x3F80
            dut.in_valid.value = 1
            dut.acc.value = int(acc)
            dut.m0.value = int(m0)
            dut.shift.value = int(sh)
            dut.zp.value = int(zp)
            dut.scale_bf16.value = int(sc)
        else:
            dut.in_valid.value = 0
        await Timer(1, unit="ps")
        if int(dut.out_valid.value):
            outs.append(int(dut.out_bf.value) if bf else dut.out_i8.value.to_signed())
        await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
    return outs


def i8_cases(rng, n):
    out = []
    for _ in range(n):
        s = 2.0 ** rng.uniform(-24, -2)
        m0, sh = quant_scale(s)
        lim = min(2 ** 31 - 1, int(300 / s))
        acc = int(rng.integers(-lim, lim + 1)) if rng.random() < 0.9 else int(rng.integers(-2 ** 31, 2 ** 31))
        out.append((acc, m0, sh, int(rng.integers(-128, 128)), 0))
    return out


def bf_cases(rng, n):
    out = []
    for _ in range(n):
        s = 2.0 ** rng.uniform(-30, 0)
        acc = int(rng.integers(-2 ** 31, 2 ** 31)) if rng.random() < 0.5 else int(rng.integers(-2 ** 12, 2 ** 12))
        out.append((acc, 0, 1, 0, int(rne_bf16(np.array([s], np.float32))[0])))
    return out


def exp_i8(c):
    return int(requant_i8(np.array([c[0]], np.int32), np.array([c[1]]), np.array([c[2]]), c[3])[0])


def exp_bf(c):
    return int(requant_bf16(np.array([c[0]], np.int32), np.array([c[4]], np.uint16))[0])


@cocotb.test()
async def test_rescale_i8_random(dut):
    """10,000 random int8 rescales equal golden.requant_i8."""
    await reset(dut)
    cases = i8_cases(np.random.default_rng(1), 10000)
    got = await stream(dut, cases, bf=False)
    assert len(got) == len(cases)
    bad = [(c, g, exp_i8(c)) for c, g in zip(cases, got) if g != exp_i8(c)]
    assert not bad, f"{len(bad)} mismatches, first {bad[:3]}"


@cocotb.test()
async def test_rescale_ties_and_saturation(dut):
    """The tie, saturation and zero-point cases of tests/test_p4_golden.py::test_requant_i8_tie_and_saturation."""
    await reset(dut)
    m0, sh = 2 ** 30, 31
    cases = [(3, m0, sh, 0, 0), (-3, m0, sh, 0, 0), (10 ** 9, m0, 1, 0, 0), (-10 ** 9, m0, 1, 0, 0),
             (3, m0, sh, 5, 0), (250, m0, sh, 5, 0)]
    assert await stream(dut, cases, bf=False) == [2, -1, 127, -128, 7, 127]


@cocotb.test()
async def test_rescale_bf16_random(dut):
    """10,000 random bf16 rescales (full int32 range and small values) equal golden.requant_bf16."""
    await reset(dut)
    cases = bf_cases(np.random.default_rng(2), 10000)
    got = await stream(dut, cases, bf=True)
    assert len(got) == len(cases)
    bad = [(c, hex(g), hex(exp_bf(c))) for c, g in zip(cases, got) if g != exp_bf(c)]
    assert not bad, f"{len(bad)} mismatches, first {bad[:3]}"


@cocotb.test()
async def test_rescale_bf16_rows_random(dut):
    """10,000 random dequantizations with a per-row scale (dynamic quantization) equal golden.requant_bf16_rows."""
    await reset(dut)
    rng = np.random.default_rng(7)
    cases = [c + (int(rne_bf16(np.array([2.0 ** rng.uniform(-12, 2)], np.float32))[0]),)
             for c in bf_cases(rng, 10000)]
    got = await stream(dut, cases, bf=True)

    def exp(c):
        return int(requant_bf16_rows(np.array([c[0]], np.int32), np.array([c[4]], np.uint16),
                                     np.array([c[5]], np.uint16))[0])
    bad = [(c, hex(g), hex(exp(c))) for c, g in zip(cases, got) if g != exp(c)]
    assert len(got) == len(cases) and not bad, f"{len(bad)} mismatches, first {bad[:3]}"


@cocotb.test()
async def test_rescale_bf16_carry(dut):
    """acc = 511, scale 1.0 -> 0x4400 (rounding carries into the exponent); acc = 255 -> 0x437F; 0 -> 0;
    2^24 + 2^17 + 2^16 - 1 -> 0x4B81 (one rounding, not two)."""
    await reset(dut)
    one = 0x3F80
    cases = [(511, 0, 1, 0, one), (255, 0, 1, 0, one), (0, 0, 1, 0, one), (16973823, 0, 1, 0, one),
             (-2 ** 31, 0, 1, 0, one)]
    assert await stream(dut, cases, bf=True) == [0x4400, 0x437F, 0x0000, 0x4B81, 0xCF00]


@cocotb.test()
async def test_rescale_latency(dut):
    """out_valid rises exactly RESCALE_LAT cycles after in_valid, and en = 0 holds the pipeline."""
    await reset(dut)
    dut.out_bf16.value = 0
    dut.acc.value, dut.m0.value, dut.shift.value, dut.zp.value = 100, 2 ** 30, 31, 0
    dut.in_valid.value = 1
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.in_valid.value = 0
    seen = None
    for cyc in range(1, 10):
        await Timer(1, unit="ps")
        if int(dut.out_valid.value):
            seen = cyc
            break
        await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
    assert seen == LAT, f"out_valid after {seen} cycles"
    assert dut.out_i8.value.to_signed() == 50
    # stall: a new input, en = 0 for 5 cycles in the middle, the output comes LAT + 5 cycles later
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.acc.value = -100
    dut.in_valid.value = 1
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.in_valid.value = 0
    dut.en.value = 0
    for _ in range(5):
        await Timer(1, unit="ps")
        assert not int(dut.out_valid.value)
        await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
    dut.en.value = 1
    for cyc in range(1, 10):
        await Timer(1, unit="ps")
        if int(dut.out_valid.value):
            break
        await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
    assert cyc == LAT and dut.out_i8.value.to_signed() == -50


def test_rescale_runner():
    run_sim("rescale", ["rescale.sv"], "test_rescale", parameters={"ACC_W": 32})
