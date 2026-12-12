"""Testbench of the per-lane delay lines (hw/rtl/skew.sv), Task 4.

Module under test: skew #(parameter int N = 4, W = 8, bit REVERSE = 0)
  clk, rst_n     clock; active-low synchronous reset
  din            logic [N-1:0][W-1:0]   lane i in bits [i*W +: W]
  dout           logic [N-1:0][W-1:0]   lane i delayed by i cycles (REVERSE = 0) or N-1-i cycles (REVERSE = 1);
                                        a lane with delay 0 is a wire
Ports are packed arrays (cocotb reaches packed ports of a Verilator top as one integer; see conftest.pack).
"""
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge, Timer

from conftest import pack, run_sim, unpack

W = 8


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, 1, unit="ns").start())
    dut.rst_n.value = 0
    dut.en.value = 1
    dut.din.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1


@cocotb.test()
async def test_skew_delays(dut):
    """An impulse on every lane at once: lane i shows it i cycles later (REVERSE = 0) or N-1-i cycles later
    (REVERSE = 1). Delay 0 shows it in the same cycle (combinational)."""
    n = len(dut.din) // W
    reverse = int(dut.REVERSE.value)
    await reset(dut)
    vals = [i + 1 for i in range(n)]
    dut.din.value = pack(vals, W)
    await Timer(1, unit="ps")
    seen = {}
    for cyc in range(2 * n):
        out = unpack(dut.dout.value.to_unsigned(), n, W)
        for i in range(n):
            if out[i] == vals[i] and i not in seen:
                seen[i] = cyc
        await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
        dut.din.value = 0
        await Timer(1, unit="ps")
    exp = {i: (n - 1 - i if reverse else i) for i in range(n)}
    assert seen == exp, f"first cycle each lane shows its value: {seen}, expected {exp}"


def test_skew_runner():
    for rev in (0, 1):
        run_sim("skew", ["skew.sv"], "test_skew", parameters={"N": 4, "W": W, "REVERSE": rev})
