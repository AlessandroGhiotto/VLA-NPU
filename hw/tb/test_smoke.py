"""Toolchain smoke test: an 8-bit register with enable (hw/rtl/smoke.sv)."""
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, RisingEdge, ReadOnly

from conftest import run_sim


@cocotb.test()
async def output_follows_input_one_cycle_after_enable(dut):
    cocotb.start_soon(Clock(dut.clk, 1, unit="ns").start())
    dut.rst_n.value = 0
    dut.en.value = 0
    dut.d.value = 0
    await ClockCycles(dut.clk, 2)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)
    await ReadOnly()
    assert dut.q.value == 0, "q must be 0 after reset"
    prev = 0
    for _ in range(50):
        await RisingEdge(dut.clk)
        en = random.randint(0, 1)
        d = random.randint(0, 255)
        dut.en.value = en
        dut.d.value = d
        await RisingEdge(dut.clk)
        await ReadOnly()
        expected = d if en else prev
        assert int(dut.q.value) == expected, f"en={en} d={d}: q={int(dut.q.value)}, expected {expected}"
        prev = expected


def test_smoke_runner():
    run_sim("smoke", ["smoke.sv"], "test_smoke")
