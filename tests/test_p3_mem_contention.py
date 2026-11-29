import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "p3_mem"))

import contention as C  # noqa: E402


class ContentionTest(unittest.TestCase):
    def test_no_s2_traffic_no_slowdown(self):
        # the static split charges S1 even without S2 traffic, by design; only "fair" is traffic-driven
        self.assertAlmostEqual(C.s1_time_shared(0.02, 0.01, 0.0, 0.0, 4, 0.05, "fair"), 0.02)
        self.assertAlmostEqual(C.s1_time_shared(0.02, 0.01, 1.0, 0.0, 4, 0.05, "fair"), 0.02)

    def test_fair_bounds(self):
        for t2 in (0.01, 0.1, 1.0, 10.0):
            for m2 in (0.0, 0.005, 0.5 * t2, t2):
                r = C.s1_time_shared(0.02, 0.01, t2, m2, 4, 0.05, "fair")
                self.assertGreaterEqual(r, 0.02 - 1e-12)
                self.assertLessEqual(r, 0.03 + 1e-12)

    def test_fair_full_overlap_adds_m1(self):
        # S2 always streaming (u2 = 1, rho2 = 1): S1 DRAM time doubles
        self.assertAlmostEqual(C.s1_time_shared(0.02, 0.01, 10.0, 10.0, 1, 0.05, "fair"), 0.03)

    def test_split_half_doubles_dram_time(self):
        self.assertAlmostEqual(C.s1_time_shared(0.02, 0.01, 1.0, 0.5, 4, 0.05, "split", 0.5), 0.03)
        self.assertAlmostEqual(C.s2_time_split(1.0, 0.5, 0.5), 1.5)

    def test_numpy_broadcast(self):
        t1 = np.array([0.02, 0.03])
        m1 = np.array([0.01, 0.02])
        t2 = np.array([0.0, 1.0])
        m2 = np.array([0.0, 0.5])
        for rule in C.RULES:
            r = C.s1_time_shared(t1, m1, t2, m2, 4, 0.05, rule)
            self.assertEqual(r.shape, (2,))
            for i in range(2):
                self.assertAlmostEqual(
                    r[i], C.s1_time_shared(t1[i], m1[i], t2[i], m2[i], 4, 0.05, rule))
        self.assertEqual(C.s2_time_split(t2, m2, 0.5).shape, (2,))


if __name__ == "__main__":
    unittest.main()
