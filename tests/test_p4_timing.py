"""Register-path timing split (src/p4_rtl/timing_paths.py): parsing of OpenSTA `report_checks -format end`."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "p4_rtl"))


class TestTimingPaths(unittest.TestCase):
    LOG = """=== GROUP r2r
Endpoint                               Delay   Delay   Slack
------------------------------------------------------------
u_array/g_r[14].g_c[9].u_pe/p_out[18]$_SDFFE_PN0P_/D (DFFHQNx1_ASAP7_75t_R) 1421.82 1761.47 -339.65 (VIOLATED)

=== GROUP pe
Endpoint                               Delay   Delay   Slack
------------------------------------------------------------
u_array/g_r[13].g_c[3].u_pe/p_out[28]$_SDFFE_PN0P_/D (DFFHQNx1_ASAP7_75t_R) 1430.52 1651.20 -220.68 (VIOLATED)

=== GROUP out
Endpoint                               Delay   Delay   Slack
------------------------------------------------------------
x_ready (output) 800.00 645.10 154.90 (MET)

=== END
"""

    def test_parse_groups(self):
        import timing_paths as T
        g = T.parse_groups(self.LOG)
        self.assertEqual(set(g), {"r2r", "pe", "out"})
        self.assertAlmostEqual(g["r2r"]["slack_ps"], -339.65)
        self.assertTrue(g["pe"]["endpoint"].startswith("u_array/g_r[13].g_c[3].u_pe/p_out[28]"))
        self.assertAlmostEqual(g["out"]["slack_ps"], 154.90)

    def test_fmax(self):
        import timing_paths as T
        self.assertAlmostEqual(T.fmax_ghz(-250.0, 1000.0), 0.8)
        self.assertAlmostEqual(T.fmax_ghz(0.0, 1000.0), 1.0)
