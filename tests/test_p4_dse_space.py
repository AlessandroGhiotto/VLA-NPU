"""Part 4a Task 15: DSE clock list, clock cap and search-space size (src/common/dse_space.py)."""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "common"))

DEFAULT = [0.5, 0.75, 1.0, 1.5]


def _env(**kw):
    clean = {k: v for k, v in os.environ.items() if k not in ("DSE_CLOCKS", "DSE_CLOCK_CAP_GHZ")}
    clean.update(kw)
    return mock.patch.dict(os.environ, clean, clear=True)


class TestDseSpace(unittest.TestCase):
    def test_clocks_default(self):
        import dse_space
        with _env():
            self.assertEqual(dse_space.clocks(DEFAULT), DEFAULT)

    def test_clocks_env(self):
        import dse_space
        with _env(DSE_CLOCKS="0.5,1.0,1.5"):
            self.assertEqual(dse_space.clocks(DEFAULT), [0.5, 1.0, 1.5])

    def test_clock_cap(self):
        import dse_space
        with _env(DSE_CLOCKS="0.5,1.0,1.5", DSE_CLOCK_CAP_GHZ="1.2"):
            self.assertEqual(dse_space.clocks(DEFAULT), [0.5, 1.0, 1.2])
        with _env(DSE_CLOCKS="0.5,1.0,1.5", DSE_CLOCK_CAP_GHZ="2.0"):
            self.assertEqual(dse_space.clocks(DEFAULT), [0.5, 1.0, 1.5])

    def test_count_total(self):
        import dse_space
        c = dse_space.count({"array": 5, "clock": 3, "bw": 4})
        self.assertEqual(c["total"], 60)
        self.assertEqual(c["clock"], 3)

    def test_size_rows(self):
        import dse_space
        rows = dse_space.size_rows("dse.py", "SmolVLA", "s = 15", "S2", {"array": 5, "clock": 3})
        self.assertEqual([r["dimension"] for r in rows], ["array", "clock", "total"])
        self.assertEqual(rows[-1]["count"], 15)
        self.assertEqual(set(rows[0]), {"script", "model", "point", "system", "dimension", "count"})


if __name__ == "__main__":
    unittest.main()
