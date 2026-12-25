"""Part 3b deck: operations per byte per stage, L2 tensor map and break-even rates (src/p3_mem/insights.py)."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src" / "p3_mem"), str(REPO / "src" / "p3_quant"), str(REPO / "src" / "p2_dse"),
                str(REPO / "src" / "common")]
import dse  # noqa: E402
import insights as IN  # noqa: E402
import stages as ST  # noqa: E402

_CACHE = {}


def rows(key):
    if key not in _CACHE:
        _CACHE[key] = {r["stage"]: r for r in IN.stage_intensity(key)}
    return _CACHE[key]


class Breakeven(unittest.TestCase):
    def test_breakeven_values(self):
        b = IN.breakeven()
        self.assertAlmostEqual(b["area_mb_equiv_gbs"], 9.6, places=6)
        # L2 sizes are in 2**20 bytes per MB (hierarchy.py): 9.6e9 / 2**20 and 4.5 mW / (2**20 B x 29 pJ)
        self.assertAlmostEqual(b["area_reads_per_s_run"], 9.6e9 / 2**20, places=3)
        self.assertLess(abs(b["power_reads_per_s"] - 147.98), 0.1)
        self.assertEqual(b["ridge_macs_per_byte"], 80.0)
        self.assertEqual(b["l2_max_mb"], 8)

    def test_breakeven_follows_energy_json(self):
        old = dse.EN["leakage_w_per_mm2"]
        try:
            base = IN.breakeven()["power_reads_per_s"]
            dse.EN["leakage_w_per_mm2"] = old / 2
            self.assertAlmostEqual(IN.breakeven()["power_reads_per_s"], base / 2, places=6)
        finally:
            dse.EN["leakage_w_per_mm2"] = old


class Duty(unittest.TestCase):
    def test_s1_duty_uses_each_points_period(self):
        lo, hi = IN.s1_duty_range()
        self.assertGreater(lo, 0.2)      # with the default P1 for every point the minimum was a wrong 0.07
        self.assertLessEqual(hi, 1.0 + 1e-9)


class Intensity(unittest.TestCase):
    def test_systems_from_realtime(self):
        r = rows("smolvla")
        self.assertEqual(r["prefix"]["system"], "S2")
        self.assertEqual(r["denoise"]["system"], "S1")

    def test_prefill_vs_decode(self):
        r = rows("ticvla")
        self.assertGreater(r["prefix"]["macs_per_byte"], 10 * r["decode"]["macs_per_byte"])
        self.assertTrue(r["decode"]["decode"])
        self.assertFalse(r["prefix"]["decode"])
        self.assertEqual(r["decode"]["m_rows"], 1)
        self.assertTrue(16 <= rows("pi05")["denoise"]["m_rows"] <= 64)

    def test_multiplier_not_in_intensity(self):
        ks, mult = ST.stage_kernels_q("ticvla", IN.SCHEME)["decode"]
        self.assertGreater(mult, 1)
        self.assertEqual(rows("ticvla")["decode"]["macs"], sum(IN.kernel_macs(k) for k in ks))


class TensorMap(unittest.TestCase):
    def test_tensor_map_groups(self):
        t = IN.tensor_map("pi05")
        g = [r for r in t if r["group"] and r["name"] == "S1 weights"]
        self.assertEqual(len(g), 1)
        self.assertTrue(200 <= g[0]["mb"] <= 225)               # the expert in W4A16: 0.516 bytes per weight
        self.assertGreater(g[0]["reads_per_s"], 0)
        items = sum(r["mb"] for r in t if not r["group"] and r["system"] == "S1" and r["kind"] == "weights")
        self.assertAlmostEqual(items, g[0]["mb"], places=3)
        self.assertTrue(any(r["group"] and r["kind"] == "S2->S1 data" for r in t))


if __name__ == "__main__":
    unittest.main()
