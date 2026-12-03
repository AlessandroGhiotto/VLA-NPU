"""Common helpers for the cocotb testbenches.

Every testbench file ends with a pytest function `test_<module>_runner()` that calls `run_sim`.
The golden models in src/p4_rtl and the shared helpers in src/common are put on sys.path here,
so the cocotb test modules can import them.
"""
import os
import sys
from pathlib import Path

from cocotb_tools.runner import get_runner

HW = Path(__file__).resolve().parents[1]
REPO = HW.parent
RTL = HW / "rtl"
TB = HW / "tb"
BUILD = HW / "build"

for p in (TB, REPO / "src" / "p4_rtl", REPO / "src" / "common"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _tag(parameters: dict) -> str:
    """Build-directory suffix: one directory per parameter set, so different N do not share a build."""
    return "_".join(f"{k}{v}" for k, v in sorted(parameters.items())) or "default"


def run_sim(top: str, sources: list[str], test_module: str, parameters: dict = {}, waves: bool = False):
    """Build `sources` (file names in hw/rtl) with Verilator, top module `top`, and run the cocotb
    module `test_module` (a file in hw/tb). Fails the pytest test if any cocotb test fails."""
    build_dir = BUILD / f"{top}_{_tag(parameters)}"
    # The cocotb runner sets PYTHONPATH to this interpreter's paths. Verilator's makefile calls `python3`
    # for helper scripts; with OSS CAD Suite on PATH that is a different Python, which then loads this
    # interpreter's standard library and fails (the generated Vtop__ALL.cpp comes out empty). Put this
    # interpreter's bin directory first so `python3` matches PYTHONPATH.
    bindir = str(Path(sys.executable).parent)
    if not os.environ["PATH"].startswith(bindir + os.pathsep):
        os.environ["PATH"] = bindir + os.pathsep + os.environ["PATH"]
    runner = get_runner("verilator")
    runner.build(
        sources=[RTL / s for s in sources],
        hdl_toplevel=top,
        parameters=parameters,
        build_dir=build_dir,
        build_args=["-Wall", "-Wno-DECLFILENAME", "-Wno-UNUSEDPARAM"],
        timescale=("1ns", "1ps"),
        waves=waves,
        always=True,
    )
    env = {"PYTHONPATH": os.pathsep.join(sys.path)}
    runner.test(
        test_module=test_module,
        hdl_toplevel=top,
        build_dir=build_dir,
        test_dir=build_dir,
        waves=waves,
        extra_env=env,
    )
