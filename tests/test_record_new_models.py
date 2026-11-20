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
        self.assertEqual(s["gen_decode"]["multiplier"], 63)
        self.assertEqual(s["spec_denoise"]["multiplier"], 20)
        for k in ("gen_vision", "gen_prefix", "gen_decode"):
            self.assertEqual(s[k]["system"], "S2")
        for k in ("spec_encode", "spec_denoise"):
            self.assertEqual(s[k]["system"], "S1")
        self.assertTrue(6.5e9 < s["gen_vision"]["params"] + s["gen_prefix"]["params"] < 8.0e9)
        self.assertLess(s["spec_denoise"]["params"], 30e6)
        self.assertEqual(s["_model"]["k_trained"], 8)
        self.assertEqual(s["_model"]["generated_tokens"], 64)
        self.assertEqual(s["_model"]["interface_elems"], (24 + 1 + 63) * 4096)


if __name__ == "__main__":
    unittest.main()
