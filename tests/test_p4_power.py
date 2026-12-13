"""Part 4 Track A Task 12: power from switching activity (src/p4_rtl/power.py)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "p4_rtl"))

import power as P  # noqa: E402


class TestPower(unittest.TestCase):
    def test_pj_per_mac(self):
        self.assertAlmostEqual(P.pj_per_op(10.0, 1.0, 64), 0.15625)

    def test_parse_sta_sample(self):
        t = (ROOT / "tests" / "data" / "p4_power" / "sta_lane_sample.log").read_text()
        self.assertAlmostEqual(P.parse_annotation(t), 35203 / 35205)
        g = P.parse_power_groups(t)
        self.assertEqual(g["Clock"], (3.72e-04, 2.66e-04, 5.75e-08, 6.37e-04))
        self.assertAlmostEqual(g["Total"][3], 2.00e-03)
        rows = P.parse_instance_power(t.split("=== INSTANCES")[1])
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows[0], ("clkbuf_2_0__f_clk", 7.13e-06, 1.45e-05, 1.02e-09, 2.16e-05))

    def test_split_by_prefix(self):
        rows = [("u_array/a", 0, 0, 0, 1.0), ("u_array/b", 0, 0, 0, 2.0), ("u_acc/x", 0, 0, 0, 4.0), ("_1_", 0, 0, 0, 8.0)]
        self.assertEqual(P.split_by_prefix(rows, {"array": "u_array/", "acc": "u_acc/"}),
                         {"array": 3.0, "acc": 4.0, "rest": 8.0})

    def test_core_stim_order(self):
        """Weight rows last row first per fold, folds N block outer and K block inner; y rows in order N block, row."""
        import tempfile
        import numpy as np
        n = 2
        x = np.arange(3 * 4, dtype=np.int8).reshape(3, 4)            # M = 3, K = 4 (KB = 2)
        w = np.arange(4 * 4, dtype=np.int8).reshape(4, 4) - 8        # Nout = 4 (NB = 2)
        with tempfile.TemporaryDirectory() as d:
            plus = P.write_core_stim(Path(d), x, w, n)
            wl = (Path(d) / "w.hex").read_text().split()
            xl = (Path(d) / "x.hex").read_text().split()
            yl = (Path(d) / "y.hex").read_text().split()
        self.assertEqual(plus, {"M": 3, "KB": 2, "NB": 2, "macs": 48})
        self.assertEqual(len(wl), 2 * 2 * 2)
        self.assertEqual(wl[0], P._hex(P._pack(w[1, 0:2], 8), 16))           # fold (nb 0, kb 0), row 1 first
        self.assertEqual(wl[3], P._hex(P._pack(w[2, 0:2], 8), 16))           # fold (nb 0, kb 1), row 2 last
        self.assertEqual(xl[3], P._hex(P._pack(x[0, 2:4], 8), 16))           # kb 1, row 0
        y = x.astype(np.int64) @ w.astype(np.int64)
        self.assertEqual(yl[4], P._hex(P._pack(y[1, 2:4], 32), 64))          # nb 1, row 1


if __name__ == "__main__":
    unittest.main()
