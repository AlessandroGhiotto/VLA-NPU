"""Part 4 Track A Task 13: CACTI parser and node scaling (src/p4_rtl/sram.py)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "p4_rtl"))

import sram as S  # noqa: E402

DATA = ROOT / "tests" / "data" / "p4_sram"


class TestSram(unittest.TestCase):
    def test_parse_cacti(self):
        r = S.parse_cacti(DATA / "cacti_n8_22nm.out")
        self.assertEqual(r["bytes"], 2048)
        self.assertEqual(r["node_nm"], 22)
        self.assertAlmostEqual(r["read_pj"], 3.17674, places=4)
        self.assertAlmostEqual(r["write_pj"], 4.30586, places=4)
        self.assertAlmostEqual(r["leak_mw"], 1.00342, places=4)
        self.assertAlmostEqual(r["area_mm2"], 0.00950422, places=7)
        self.assertAlmostEqual(r["cycle_ns"], 0.109924, places=5)

    def test_scale_to_7nm(self):
        r = S.scale({"area_mm2": 1.0, "read_pj": 1.0, "write_pj": 2.0, "leak_mw": 1.0}, node_nm=22)
        self.assertAlmostEqual(r["area_mm2_7nm"], 0.027 / 0.092)
        self.assertAlmostEqual(r["read_pj_7nm"], (7 / 22) * (0.7 / 0.8) ** 2)
        self.assertAlmostEqual(r["write_pj_7nm"], 2 * (7 / 22) * (0.7 / 0.8) ** 2)

    def test_banked_row(self):
        bank = {"n": 8, "words": 64, "bits": 256, "node_nm": 22, "area_mm2": 0.01, "read_pj": 3.0, "write_pj": 4.0,
                "leak_mw": 1.0, "cycle_ns": 0.11}
        r = S.banked(bank, n=32)
        self.assertEqual(r["banks"], 4)
        self.assertEqual(r["bits"], 1024)
        self.assertAlmostEqual(r["read_pj"], 12.0)
        self.assertAlmostEqual(r["area_mm2"], 0.04)
        self.assertAlmostEqual(r["leak_mw"], 4.0)
        self.assertAlmostEqual(r["cycle_ns"], 0.11)

    def test_config_text(self):
        t = S.config_text(S.ROOT / "external" / "cacti" / "cache.cfg", n=16, words=64, node_nm=22) \
            if (S.ROOT / "external" / "cacti" / "cache.cfg").exists() else None
        if t is None:
            self.skipTest("CACTI not built")
        self.assertIn("-size (bytes) 4096", t)
        self.assertIn("-block size (bytes) 64", t)
        self.assertIn('-cache type "ram"', t)
        self.assertIn("-exclusive read port 1", t)
        self.assertIn("-exclusive write port 1", t)
        self.assertIn("-read-write port 0", t)
        self.assertIn("-technology (u) 0.022", t)


if __name__ == "__main__":
    unittest.main()
