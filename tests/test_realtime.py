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

    def test_robodual_ticvla_points(self):
        r, t = RT.MODELS["robodual"], RT.MODELS["ticvla"]
        self.assertEqual((r["P1"], r["D1"], r["k_trained"], r["reuse"]), (1 / 15, 1 / 15, 8, "trained"))
        self.assertEqual((t["P1"], t["D1"], t["k_trained"], t["reuse"]), (0.1, 0.1, 20, "trained"))
        self.assertEqual(RT.s1_period(r), 1 / 15)          # 15 Hz: the paper's real robot
        self.assertEqual(RT.s1_deadline(t), 0.1)
        self.assertEqual(RT.budget(t), 0.1)

    def test_system_split_robodual(self):
        s = RT.stage_systems("robodual")
        self.assertEqual({k for k, v in s.items() if v == "S2"}, {"gen_vision", "gen_prefix", "gen_decode"})
        self.assertEqual({k for k, v in s.items() if v == "S1"}, {"spec_encode", "spec_denoise"})
        self.assertEqual(set(RT.stage_kernels("robodual")), set(s))

    def test_system_split_smolvla_fallback(self):
        self.assertEqual(RT.stage_systems("smolvla")["denoise"], "S1")
        self.assertEqual(RT.stage_systems("smolvla")["connector"], "S2")

    def test_k_values_include_trained(self):
        self.assertIn(20, RT.k_values(RT.MODELS["ticvla"]))
        self.assertEqual(RT.k_values(RT.MODELS["smolvla"]), RT.K_SWEEP)
        self.assertEqual(RT.k_values(RT.MODELS["robodual"]), RT.K_SWEEP)

    def test_steps_match_multiplier(self):
        for key in ("smolvla", "groot", "pi05"):
            self.assertEqual(RT.stage_kernels(key)["denoise"][1], RT.MODELS[key]["steps"])

    def test_steps_from_the_papers(self):
        """π0.5: 5 steps, as in the RTC experiment that gives dt and s. RoboDual: 5 DDIM steps x 2 guidance passes."""
        self.assertEqual(RT.stage_kernels("pi05")["denoise"][1], 5)
        self.assertEqual(RT.stage_kernels("robodual")["spec_denoise"][1], 10)

    def test_interface_elems_from_workloads(self):
        """The link size in realtime.MODELS must equal what the recorder wrote in stages.json."""
        import json
        for key in ("robodual", "ticvla", "ticvla_lean"):
            meta = json.load(open(RT.WORK / RT.MODELS[key]["work"] / "stages.json"))
            self.assertEqual(RT.MODELS[key]["interface_elems"], meta["_model"]["interface_elems"], key)


if __name__ == "__main__":
    unittest.main()
