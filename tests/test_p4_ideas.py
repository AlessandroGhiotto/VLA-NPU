"""Part 4 Track B (feasibility tests for ideas 4 and 5): unit tests of the NumPy-only functions in src/p4_ideas.
They run under the host python3 without torch. Tests that need torch / lerobot: tests/test_p4_ideas_torch.py."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src" / "p4_ideas", ROOT / "src" / "common", ROOT / "src" / "p4_rtl"):
    sys.path.insert(0, str(p))

import harness as H  # noqa: E402


class TestHarnessNumpy(unittest.TestCase):
    def test_action_distance(self):
        a = np.random.default_rng(0).normal(size=(15, 6))
        self.assertEqual(H.action_distance(a, a), 0.0)
        self.assertAlmostEqual(H.action_distance(a, a + 0.1), 0.1, places=12)

    def test_executed_rows(self):
        chunk = np.arange(50 * 6, dtype=float).reshape(50, 6)
        ex = H.executed(chunk)
        self.assertEqual(ex.shape, (15, 6))
        self.assertTrue(np.array_equal(ex, chunk[:15]))


if __name__ == "__main__":
    unittest.main()
