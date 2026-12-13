"""Gate-level check of the placed ASAP7 netlists used by the power runs (Task 12; src/p4_rtl/power.py).

Marked `power` (deselected by default; run with `pytest hw/tb -m power`): replays one GEMM through the routed
ws_core N = 4 netlist and 200 rescales through the routed rescale lane, with the functional ASAP7 cell models, and
checks every output and the cycle count. Needs the Task 11 runs in hw/syn/runs/ and the ORFS image.
"""
import pytest

import power as P  # src/p4_rtl is on sys.path through conftest.py

pytestmark = pytest.mark.power


def _ws_cycles(m, n, folds):
    return (folds - 1) * max(m, n) + 3 * n + m - 2


def test_core_n4_netlist_uniform():
    files = P.design_files("ws_core", 4)
    if not files["v"].exists():
        pytest.skip("no routed ws_core N = 4 run (src/p4_rtl/syn_run.py)")
    d = P.PWR / "check_ws_core_n4"
    x, w = P.core_case("uniform", 4)
    plus = P.write_core_stim(d, x, w, 4)
    r = P.run_sim(P.compile_sim("ws_core", 4, files), d, plus)
    assert r["errors"] == 0 and r["rows"] == plus["NB"] * plus["M"]
    assert r["busy"] == _ws_cycles(plus["M"], 4, plus["KB"] * plus["NB"])


def test_lane_netlist_int8():
    files = P.design_files("rescale_lane", 1)
    if not files["v"].exists():
        pytest.skip("no routed rescale lane run (src/p4_rtl/syn_run.py)")
    d = P.PWR / "check_rescale_lane"
    plus = P.write_lane_stim(d, P.lane_case("int8_real", 200))
    r = P.run_sim(P.compile_sim("rescale_lane", 1, files), d, plus)
    assert r["errors"] == 0 and r["rows"] == 200
