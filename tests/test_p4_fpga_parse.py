"""Part 4 Track A Task 10: parsers of the open FPGA flow's reports (src/p4_rtl/fpga_parse.py)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "p4_rtl"))

import fpga_parse as F  # noqa: E402

DATA = ROOT / "tests" / "data" / "p4_fpga"


class TestFpgaParse(unittest.TestCase):
    def test_parse_nextpnr_report(self):
        r = F.parse_nextpnr_report(DATA / "ecp5_ws_core_n4_report.json")
        self.assertEqual(r["luts"], 1846)
        self.assertEqual(r["ffs"], 2100)
        self.assertEqual(r["dsps"], 16)
        self.assertEqual(r["brams"], 4)
        self.assertAlmostEqual(r["fmax_mhz"], 73.16, places=2)

    def test_parse_yosys_stat(self):
        r = F.parse_yosys_stat(DATA / "xilinx_ws_core_n4_stat.txt")
        self.assertEqual(r["dsps"], 16)
        self.assertEqual(r["ffs"], 2078)
        self.assertEqual(r["luts_logic"], 604 + 420 + 46 + 52 + 153)
        self.assertEqual(r["lutram"], 19 * 8)                 # RAM64M8 = 8 LUTs of a SLICEM
        self.assertEqual(r["luts"], 604 + 420 + 46 + 52 + 153 + 19 * 8)
        self.assertEqual(r["brams"], 0)

    def test_row_fits(self):
        row = F.xilinx_row("ws_core", 4, F.parse_yosys_stat(DATA / "xilinx_ws_core_n4_stat.txt"))
        self.assertTrue(row["fits"])
        self.assertEqual(row["device"], F.XILINX_REF["device"])
        big = {"luts": 10 ** 6, "ffs": 0, "dsps": 0, "brams": 0, "lutram": 0, "luts_logic": 10 ** 6}
        self.assertFalse(F.xilinx_row("ws_tile", 64, big)["fits"])


if __name__ == "__main__":
    unittest.main()
