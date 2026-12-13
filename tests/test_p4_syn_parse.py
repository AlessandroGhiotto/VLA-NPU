"""Part 4 Track A Task 11: parsers of the ORFS ASAP7 reports (src/p4_rtl/syn_parse.py)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "p4_rtl"))

import syn_parse as P  # noqa: E402

DATA = ROOT / "tests" / "data" / "p4_syn"
PE = [118.9728] * 13 + [118.78326, 117.1503, 117.1503]


class TestSynParse(unittest.TestCase):
    def test_parse_report(self):
        s = P.parse_synth_stat(DATA / "ws_core_n4_synth_stat.txt", top="ws_core")
        self.assertAlmostEqual(s["area_um2_macros"], 458.648, places=3)
        self.assertAlmostEqual(s["area_um2_total"], 3079.59254 - 458.648, places=2)   # logic, without the macros
        self.assertAlmostEqual(s["area_um2_array"], 1899.774, places=2)
        self.assertAlmostEqual(s["area_um2_control"], 3079.59254 - 458.648 - 1899.774, places=2)
        self.assertEqual(s["area_um2_rescale"], 0.0)
        self.assertEqual(s["n_pe"], 16)
        self.assertAlmostEqual(s["area_um2_pe"], sum(PE) / 16, places=3)
        self.assertEqual(s["cells"], 23812 - 2)                                       # standard cells only

        f = P.parse_final_report(DATA / "ws_core_n4_6_report.json")
        self.assertAlmostEqual(f["wns_ps"], 57.8558, places=3)
        self.assertAlmostEqual(f["fmax_ghz"], 1.0 / (1000 - 57.8558) * 1000, places=4)
        self.assertAlmostEqual(f["area_um2_total"], 2680.69, places=2)
        self.assertAlmostEqual(f["area_um2_macros"], 468.16, places=2)

    def test_parse_grt_report(self):
        import json
        import tempfile
        d = {"globalroute__timing__setup__ws": 21.5459, "globalroute__design__instance__area__stdcell": 9332.82,
             "globalroute__design__instance__area__macros": 936.32,
             "globalroute__design__instance__count__stdcell": 86586, "globalroute__power__total": 0.0427986}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(d, f)
        g = P.parse_final_report(f.name, prefix="globalroute")
        self.assertAlmostEqual(g["fmax_ghz"], 1000 / (1000 - 21.5459), places=4)
        self.assertAlmostEqual(g["area_um2_total"], 9332.82)
        self.assertAlmostEqual(g["power_mw_vectorless"], 42.7986, places=3)

    def test_flat_design_cells(self):
        text = ("=== rescale_lane ===\n\n    11128 1.16E+03    11128 1.16E+03 cells\n"
                "   Chip area for module '\\rescale_lane': 1164.985740\n")
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(text)
        s = P.parse_synth_stat(f.name, top="rescale_lane")
        self.assertEqual(s["cells"], 11128)
        self.assertAlmostEqual(s["area_um2_rescale"], 1164.98574)

    def test_rescale_lane_is_all_rescale(self):
        s = P.split_areas({"rescale_lane": (11128, 1164.99)}, macros=0.0, top="rescale_lane", cells=11128)
        self.assertAlmostEqual(s["area_um2_rescale"], 1164.99)
        self.assertEqual(s["area_um2_array"], 0.0)
        self.assertEqual(s["area_um2_control"], 0.0)


if __name__ == "__main__":
    unittest.main()
