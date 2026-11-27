"""Part 3a: conversion share of time and the per-stage account (src/p3_quant/account.py)."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src" / "p3_quant"), str(REPO / "src" / "p2_dse"), str(REPO / "src" / "common")]
import account as A  # noqa: E402
import cost_model as CM  # noqa: E402
import realtime as R  # noqa: E402
import stages as ST  # noqa: E402

PRM = CM.load_params(REPO / "configs" / "p2" / "cost_params.json")
W8 = "W8A8 static attn-int8 rescale-vector"
W8A = "W8A8 static attn-int8 rescale-array"


class Account(unittest.TestCase):
    def test_shares_sum_to_stage_cost(self):
        for scheme in (W8, W8A, "W4A16", "bf16"):
            hw = A.part1_hw(scheme)
            for system in ("S2", "S1"):
                t = A.split_q("pi05", system, hw, scheme)
                ref = sum(m * CM.stage_cost(ks, hw, PRM)["cycles"] for st, (ks, m) in
                          ST.stage_kernels_q("pi05", scheme).items() if R.stage_systems("pi05")[st] == system)
                with self.subTest(scheme=scheme, system=system):
                    self.assertAlmostEqual(sum(t.values()), ref / (hw.freq_ghz * 1e6), delta=1e-9 * ref)

    def test_conversion_share(self):
        for s in ("fp32", "bf16", "int8 (part 2)"):
            self.assertEqual(A.split_q("pi05", "S1", A.part1_hw(s), s)["conversion"], 0.0)
        for s in A.SCHEMES:
            if s.startswith("W8A8"):
                self.assertGreater(A.split_q("pi05", "S1", A.part1_hw(s), s)["conversion"], 0.0, s)
        a = A.split_q("pi05", "S1", A.part1_hw(W8A), W8A)["conversion"]
        v = A.split_q("pi05", "S1", A.part1_hw(W8), W8)["conversion"]
        self.assertLess(a, v)

    def test_account_bytes(self):
        hw = A.part1_hw(W8)
        for stage in ("prefix", "denoise"):
            ks, _ = ST.stage_kernels_q("pi05", W8)[stage]
            rows = A.stage_account("pi05", stage, W8, hw)
            self.assertEqual([r["category"] for r in rows], A.CATS)
            self.assertAlmostEqual(sum(r["dram_bytes"] for r in rows), CM.stage_cost(ks, hw, PRM)["bytes"], delta=1)


if __name__ == "__main__":
    unittest.main()
