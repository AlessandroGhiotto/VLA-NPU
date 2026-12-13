"""Part 4a Task 16: comparison of DSE reruns (src/p4_rtl/compare.py)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "p4_rtl"))


def _row(model, k, s2, area):
    return {"model": model, "point": "p", "k": str(k), "design": "one NPU, S2 every k", "s2_engine": s2,
            "s1_engine": "same", "s2_clock_ghz": "1.0", "s1_clock_ghz": "1.0", "area_mm2": str(area),
            "power_w": "0.5", "feasible": "True"}


class TestCompare(unittest.TestCase):
    def test_changed_flag(self):
        import compare as C
        old = [_row("A", 1, "64x64 x", 3.0), _row("A", 2, "64x64 x", 2.0)]
        new = [_row("A", 1, "64x64 x", 2.8), _row("A", 2, "32x32 y", 1.5)]
        out = C.compare(old, new, part="p2_dse")
        by_k = {r["k"]: r for r in out}
        self.assertFalse(by_k["1"]["changed"])
        self.assertTrue(by_k["2"]["changed"])
        self.assertEqual(by_k["2"]["old_design"], "64x64 x | same @ 1.0/1.0 GHz")
        self.assertEqual(by_k["2"]["new_area_mm2"], 1.5)
        self.assertEqual(by_k["1"]["part"], "p2_dse")

    def test_clock_only_change(self):
        import compare as C
        o, n = _row("A", 1, "64x64 x", 3.0), _row("A", 1, "64x64 x", 3.0)
        n["s2_clock_ghz"] = "1.5"
        r = C.compare([o], [n], part="p3_mem")[0]
        self.assertTrue(r["changed"])
        self.assertFalse(r["engines_changed"])

    def test_missing_row_is_changed(self):
        import compare as C
        out = C.compare([_row("A", 1, "x", 1.0)], [], part="p3_mem")
        self.assertTrue(out[0]["changed"])
        self.assertEqual(out[0]["new_design"], "")


if __name__ == "__main__":
    unittest.main()
