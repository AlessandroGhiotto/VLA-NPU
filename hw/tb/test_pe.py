"""Testbench of one processing element (hw/rtl/pe.sv), Task 3.

Module under test: pe #(parameter int ACC_W = 32)  (Task 5: three weight registers, see hw/rtl/pe.sv)
  clk, rst_n         clock; active-low synchronous reset
  a_in  / a_out      signed [7:0]        activation from the left / a_in registered (to the PE on the right)
  a_first / a_first_out                  1: this activation is the first of a new fold: the MAC uses w_shadow and
                                         w_reg <= w_shadow; a_first_out = a_first registered
  p_in  / p_out      signed [ACC_W-1:0]  partial sum from above / registered p_in + a_in * w (to the PE below)
  w_in, w_load       signed [7:0], 1 bit when w_load = 1, w_pipe <= w_in (the load chain shifts)
  w_commit           1 bit               when 1, w_shadow <= the value w_pipe takes at this edge
  w_out              signed [7:0]        = w_pipe (feeds the load chain of the PE below)
  en                 1 bit               0: every register holds its value (the core's stall); 1: normal

How the tests drive the PE (the same pattern is used in every later testbench):
  - inputs change on the falling clock edge, so they are stable when the rising edge samples them;
  - outputs are read after the rising edge, in the ReadOnly phase, when every register has updated.
So "one cycle later" means: drive at a falling edge, then read after the next rising edge.
"""
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge

from conftest import run_sim

ACC_W = 32


def wrap(v, bits=ACC_W):
    """Two's-complement wrap of a Python int to `bits` bits (what an int32 adder does on overflow)."""
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


async def reset(dut):
    """Start the clock, hold reset for two cycles, leave every input at 0, return at a falling edge."""
    cocotb.start_soon(Clock(dut.clk, 1, unit="ns").start())
    dut.rst_n.value = 0
    dut.en.value = 1
    for sig in (dut.a_in, dut.p_in, dut.w_in, dut.w_load, dut.w_commit, dut.a_first):
        sig.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1


async def next_cycle(dut):
    """Let one rising edge happen and wait until the registers have settled; then outputs can be read."""
    await RisingEdge(dut.clk)
    await ReadOnly()


async def load_weight(dut, w):
    """One cycle with w_load = w_commit = 1 and w_in = w (w_pipe and w_shadow take w); returns at the next falling
    edge with both back to 0. The next MAC with a_first = 1 uses w and makes it the active weight."""
    dut.w_in.value = w
    dut.w_load.value = 1
    dut.w_commit.value = 1
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.w_load.value = 0
    dut.w_commit.value = 0


@cocotb.test()
async def test_pe_mac(dut):
    """Load w = -7, then (a, p) = (5, 100): one cycle later p_out = 100 + 5 * (-7) = 65 and a_out = 5."""
    await reset(dut)
    await load_weight(dut, -7)
    dut.a_in.value = 5
    dut.p_in.value = 100
    dut.a_first.value = 1
    await next_cycle(dut)
    assert dut.p_out.value.to_signed() == 65, f"p_out = {dut.p_out.value.to_signed()}, expected 65"
    assert dut.a_out.value.to_signed() == 5, f"a_out = {dut.a_out.value.to_signed()}, expected 5"


@cocotb.test()
async def test_pe_extremes(dut):
    """w = -128, a = -128, p = 0 -> p_out = 16384: the product must be signed and wider than 8 bits."""
    await reset(dut)
    await load_weight(dut, -128)
    dut.a_in.value = -128
    dut.p_in.value = 0
    dut.a_first.value = 1
    await next_cycle(dut)
    assert dut.p_out.value.to_signed() == 16384, f"p_out = {dut.p_out.value.to_signed()}, expected 16384"


@cocotb.test()
async def test_pe_weight_chain(dut):
    """w_load = 1 for one cycle with w_in = 42 -> w_out = 42 after that edge, and it stays 42 with w_load = 0
    even when w_in changes."""
    await reset(dut)
    dut.w_in.value = 42
    dut.w_load.value = 1
    await next_cycle(dut)
    assert dut.w_out.value.to_signed() == 42, f"w_out = {dut.w_out.value.to_signed()}, expected 42"
    await FallingEdge(dut.clk)
    dut.w_load.value = 0
    for v in (-1, 17, -128):
        dut.w_in.value = v
        await next_cycle(dut)
        assert dut.w_out.value.to_signed() == 42, f"w_out changed to {dut.w_out.value.to_signed()} with w_load = 0"
        await FallingEdge(dut.clk)


@cocotb.test()
async def test_pe_random(dut):
    """10 weights x 100 cycles of random (a, p) over the full int8 / int32 ranges: p_out = wrap32(p + a * w)
    one cycle later. Large p values make the int32 sum overflow, which must wrap (no saturation in the array)."""
    await reset(dut)
    rng = random.Random(1234)
    for _ in range(10):
        w = rng.randint(-128, 127)
        await load_weight(dut, w)
        for i in range(100):
            a = rng.randint(-128, 127)
            p = rng.randint(-2**31, 2**31 - 1)
            dut.a_in.value = a
            dut.p_in.value = p
            dut.a_first.value = int(i == 0)
            await next_cycle(dut)
            exp = wrap(p + a * w)
            got = dut.p_out.value.to_signed()
            assert got == exp, f"w={w} a={a} p={p}: p_out = {got}, expected {exp}"
            assert dut.a_out.value.to_signed() == a
            await FallingEdge(dut.clk)


async def mac(dut, a, p=0, first=0, load=None, commit=0):
    """Drive one cycle (a, p, a_first, optional w_load / w_commit with w_in = load) and return p_out after it."""
    dut.a_in.value = a
    dut.p_in.value = p
    dut.a_first.value = first
    dut.w_load.value = int(load is not None)
    dut.w_in.value = load if load is not None else 0
    dut.w_commit.value = commit
    await next_cycle(dut)
    out = dut.p_out.value.to_signed()
    await FallingEdge(dut.clk)
    for sig in (dut.a_first, dut.w_load, dut.w_commit):
        sig.value = 0
    return out


@cocotb.test()
async def test_pe_swap(dut):
    """Active weight 2; while it streams, 3 is loaded and committed into the shadow register. The MAC with
    a_first uses 3, and so does the next one (3 became the active weight)."""
    await reset(dut)
    await load_weight(dut, 2)
    assert await mac(dut, 10, first=1) == 20
    assert await mac(dut, 10, load=3, commit=1) == 20          # still the active 2 while 3 goes to the shadow
    assert await mac(dut, 10) == 20
    assert await mac(dut, 10, first=1) == 30                   # swap: uses the shadow 3
    assert await mac(dut, 10) == 30                            # 3 is now active


@cocotb.test()
async def test_pe_commit_during_swap(dut):
    """a_first and w_commit in the same cycle: the MAC uses the old shadow value, and the shadow takes the new one
    (the schedule commits the next fold at the edge where the last PE of the column swaps)."""
    await reset(dut)
    await load_weight(dut, 4)
    assert await mac(dut, 1, first=1) == 4
    await mac(dut, 0, load=5, commit=1)                        # shadow 5
    assert await mac(dut, 1, first=1, load=6, commit=1) == 5   # uses 5, shadow becomes 6
    assert await mac(dut, 1) == 5
    assert await mac(dut, 1, first=1) == 6


@cocotb.test()
async def test_pe_first_flag_passes_right(dut):
    """a_first_out is a_first one cycle later (it travels right with the activation)."""
    await reset(dut)
    dut.a_first.value = 1
    await next_cycle(dut)
    assert int(dut.a_first_out.value) == 1
    await FallingEdge(dut.clk)
    dut.a_first.value = 0
    await next_cycle(dut)
    assert int(dut.a_first_out.value) == 0


@cocotb.test()
async def test_pe_enable_holds(dut):
    """en = 0: no register changes, whatever the inputs; en = 1 again: the PE continues where it stopped."""
    await reset(dut)
    await load_weight(dut, 3)
    assert await mac(dut, 2, p=1, first=1) == 7
    dut.en.value = 0
    assert await mac(dut, 5, p=100, first=1, load=9, commit=1) == 7      # p_out held
    assert dut.a_out.value.to_signed() == 2
    dut.en.value = 1
    assert await mac(dut, 1) == 3                                         # still weight 3: the commit of 9 was ignored


def test_pe_runner():
    run_sim("pe", ["pe.sv"], "test_pe", parameters={"ACC_W": ACC_W})
