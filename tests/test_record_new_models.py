"""Checks on the recorded stages of the models added in part 2b (reads the produced stages.json; no torch)."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "p2_workloads"


def stages(model):
    return json.loads((ROOT / model / "stages.json").read_text())


class RoboDual(unittest.TestCase):
    def test_robodual_stages(self):
        s = stages("robodual")
        names = {k for k in s if not k.startswith("_")}
        self.assertEqual(names, {"gen_vision", "gen_prefix", "gen_decode", "spec_encode", "spec_denoise"})
        self.assertEqual(s["gen_decode"]["multiplier"], 7)
        self.assertEqual(s["spec_denoise"]["multiplier"], 10)       # 5 DDIM steps x 2 passes
        for k in ("gen_vision", "gen_prefix", "gen_decode"):
            self.assertEqual(s[k]["system"], "S2")
        for k in ("spec_encode", "spec_denoise"):
            self.assertEqual(s[k]["system"], "S1")
        self.assertTrue(6.5e9 < s["gen_vision"]["params"] + s["gen_prefix"]["params"] < 8.0e9)
        self.assertLess(s["spec_denoise"]["params"], 30e6)
        self.assertEqual(s["_model"]["k_trained"], 8)
        self.assertEqual(s["_model"]["generated_tokens"], 8)
        self.assertEqual(s["_model"]["interface_elems"], (24 + 1 + 7) * 4096)


class TicVla(unittest.TestCase):
    def test_ticvla_stages(self):
        s = stages("ticvla")
        names = {k for k in s if not k.startswith("_")}
        self.assertEqual(names, {"vision", "prefix", "decode", "kv_forward", "policy_encode", "policy"})
        for k in ("vision", "prefix", "decode", "kv_forward"):
            self.assertEqual(s[k]["system"], "S2")
        self.assertEqual(s["kv_forward"]["multiplier"], 1)
        for k in ("policy_encode", "policy"):
            self.assertEqual(s[k]["system"], "S1")
        self.assertEqual(s["vision"]["multiplier"], 4)
        self.assertEqual(s["prefix"]["multiplier"], 1)
        self.assertEqual(s["decode"]["multiplier"], 199)
        self.assertEqual(s["policy_encode"]["multiplier"], 1)
        self.assertEqual(s["policy"]["multiplier"], 1)
        self.assertTrue(0.6e9 < s["vision"]["params"] + s["prefix"]["params"] < 1.2e9)
        self.assertLess(s["policy"]["params"], 30e6)
        self.assertEqual(s["_model"]["name"], "TIC-VLA")
        self.assertEqual(s["_model"]["k_trained"], 20)
        self.assertEqual(s["_model"]["interface_elems"], (4 * 256 + 397 + 200) * 128)

    def test_ticvla_lean_stages(self):
        s = stages("ticvla_lean")
        names = {k for k in s if not k.startswith("_")}
        self.assertEqual(names, {"vision", "prefix", "decode", "policy_encode", "policy"})
        self.assertNotIn("kv_forward", s)
        self.assertEqual(s["decode"]["multiplier"], 129)
        self.assertEqual(s["_model"]["generated_tokens"], 130)
        self.assertEqual(s["_model"]["interface_elems"], (4 * 256 + 397 + 130) * 128)


if __name__ == "__main__":
    unittest.main()
