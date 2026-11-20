import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "p2_dse"))
import realtime as RT  # noqa: E402

M = RT.MODELS["pi05"]


class RealtimeTest(unittest.TestCase):
    def test_k_sweep(self):
        self.assertEqual(RT.K_SWEEP, [1, 2, 4, 8, 16, 24, 32])

    def test_pi05_period_deadline(self):
        self.assertEqual(RT.s1_period(M), 0.5)
        self.assertEqual(RT.s1_deadline(M), 0.5)

    def test_s_override_recomputes(self):
        g = dict(RT.MODELS["groot"], s=4)
        self.assertAlmostEqual(RT.s1_period(g), 4 * g["dt"])
        self.assertAlmostEqual(RT.s1_deadline(g), RT.budget(g))

    def test_one_npu_k1_is_sequential(self):
        self.assertTrue(RT.one_npu_ok(M, 0.3, 0.19, 1))
        self.assertFalse(RT.one_npu_ok(M, 0.3, 0.21, 1))

    def test_one_npu_k8_load(self):
        self.assertTrue(RT.one_npu_ok(M, 3.0, 0.1, 8))
        self.assertFalse(RT.one_npu_ok(M, 3.5, 0.1, 8))
        self.assertFalse(RT.one_npu_ok(M, 0.1, 0.6, 8))

    def test_two_npu_never_k1(self):
        self.assertFalse(RT.two_npu_ok(M, 0.0, 0.0, 1))

    def test_two_npu_k(self):
        self.assertTrue(RT.two_npu_ok(M, 3.9, 0.4, 8))
        self.assertFalse(RT.two_npu_ok(M, 4.1, 0.4, 8))

    def test_link(self):
        self.assertAlmostEqual(RT.link_mb_s(M, 8, 2), 8921088 * 2 / 4 / 1e6, places=2)

    def test_reuse_labels(self):
        r = {k: v["reuse"] for k, v in RT.MODELS.items()}
        self.assertEqual(r["pi05"], "what-if, state stale")
        self.assertEqual(r["groot"], "what-if, state fresh")
        self.assertEqual(r["smolvla"], "what-if, state fresh")

    def test_no_pipeline(self):
        self.assertFalse(hasattr(RT, "pipeline_ok"))


if __name__ == "__main__":
    unittest.main()
