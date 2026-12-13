"""Part 4 Track A Task 14: energy parameter loader (src/common/energy.py) and the synthesized parameter file
(src/p4_rtl/make_energy.py)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "common"))
sys.path.insert(0, str(ROOT / "src" / "p4_rtl"))

import energy as E  # noqa: E402
import make_energy as ME  # noqa: E402

P2 = ROOT / "configs" / "p2" / "energy.json"


class TestEnergy(unittest.TestCase):
    def test_default_is_p2_file(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ENERGY_PARAMS", None)
            self.assertEqual(E.load_energy(), json.loads(P2.read_text()))

    def test_env_selects_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"mac_pj": {"int8": 9.0}}, f)
        try:
            with mock.patch.dict(os.environ, {"ENERGY_PARAMS": f.name}):
                self.assertEqual(E.load_energy()["mac_pj"]["int8"], 9.0)
        finally:
            os.unlink(f.name)

    def test_leakage_default_equals_old_rule(self):
        en = {"leakage_w_per_mm2": 0.01}
        self.assertAlmostEqual(E.leakage_w(en, 2.0, 0.5), 2.0 * 0.01)

    def test_leakage_split(self):
        en = {"leakage_w_per_mm2": 0.01, "logic_leakage_w_per_mm2": 0.002}
        self.assertAlmostEqual(E.leakage_w(en, 2.0, 0.5), 0.5 * 0.002 + 1.5 * 0.01)

    def test_leakage_split_invalid_engine(self):
        """An engine with no PE for the schemes has inf area and inf logic: its leakage is inf (as under the old
        rule), not NaN, also inside NumPy arrays and without a warning."""
        import warnings
        import numpy as np
        en = {"leakage_w_per_mm2": 0.01, "logic_leakage_w_per_mm2": 0.002}
        self.assertEqual(E.leakage_w(en, float("inf"), float("inf")), float("inf"))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = E.leakage_w(en, np.array([2.0, np.inf]), np.array([0.5, np.inf]))
        self.assertAlmostEqual(float(out[0]), 0.5 * 0.002 + 1.5 * 0.01)
        self.assertEqual(float(out[1]), float("inf"))

    def test_make_energy_keys(self):
        base = json.loads(P2.read_text())
        synth = [{"design": "ws_core", "n": "8", "stage": "synth", "area_um2_array": "7600.0"},
                 {"design": "rescale_lane", "n": "1", "stage": "final", "area_um2_total": "1180.0"}]
        power = [{"design": "ws_core", "n": "4", "case": "smolvla_a", "pj_per_mac": "9.9", "pj_per_mac_core": "9.9",
                  "p_leak_mw": "0", "p_total_mw": "1", "p_clock_mw": "0"},
                 {"design": "ws_core", "n": "8", "case": "smolvla_a", "pj_per_mac": "0.2", "pj_per_mac_core": "0.4",
                  "p_leak_mw": "0.01", "p_total_mw": "10", "p_clock_mw": "2"},
                 {"design": "ws_core", "n": "8", "case": "smolvla_b", "pj_per_mac": "0.3", "pj_per_mac_core": "0.6",
                  "p_leak_mw": "0.03", "p_total_mw": "12", "p_clock_mw": "2"},
                 {"design": "ws_core", "n": "8", "case": "uniform", "pj_per_mac": "5.0", "pj_per_mac_core": "9.0",
                  "p_leak_mw": "1", "p_total_mw": "50", "p_clock_mw": "2"},
                 {"design": "rescale_lane", "n": "1", "case": "bf16_real", "pj_per_rescale_op": "2.0",
                  "p_rescale_mw": "2.0", "p_clock_mw": "0.5", "cycles": "1000"}]
        synth_core_total = {"design": "ws_core", "n": "8", "stage": "synth", "area_um2_array": "7600.0",
                            "area_um2_total": "9000.0"}
        synth[0] = synth_core_total
        out = ME.build(base, synth, power)
        v = (0.733 / 0.7) ** 2
        self.assertAlmostEqual(out["pe_mm2"]["int8"], 7600.0 / 64 * 1e-6)
        self.assertAlmostEqual(out["pe_mm2"]["int8+bf16"], out["pe_mm2"]["int8"] + base["pe_mm2"]["bf16"])  # 3a rule
        # mean over the SmolVLA cases at N = 8 of the whole core's standard-cell energy per MAC
        self.assertAlmostEqual(out["mac_pj"]["int8"], 0.5 * v)
        self.assertAlmostEqual(out["rescale_lane_mm2"], 1180.0 * 1e-6)
        self.assertAlmostEqual(out["int_lane_op_pj"], 2.0 * v)                   # the lane with its clock tree
        self.assertAlmostEqual(out["logic_leakage_w_per_mm2"], (0.02 * 1e-3) / (9000.0 * 1e-6) * v ** 0.5)
        for k in ("_doc", "_literature"):
            self.assertIn(k, out)
        self.assertEqual(out["_literature"]["mac_pj"]["int8"], base["mac_pj"]["int8"])
        self.assertEqual(out["mac_pj"]["bf16"], base["mac_pj"]["bf16"])          # keys without data stay


if __name__ == "__main__":
    unittest.main()
