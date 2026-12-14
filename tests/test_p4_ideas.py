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
import static_patches as SP  # noqa: E402
import quant as Q  # noqa: E402
import faults as F  # noqa: E402
from golden import gemm_i32  # noqa: E402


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

    def test_floor_median(self):
        """Three chunks whose executed parts differ by constant offsets: pairwise distances 1, 2, 3 -> floor 2."""
        base = np.zeros((50, 6))
        chunks = [base, base + 1.0, base + 3.0]
        self.assertAlmostEqual(H.floor_from_runs(chunks), 2.0, places=12)

    def test_chunk_distance_executed_only(self):
        """Final review #3: the reuse distance compares the executed actions only, as the floor does."""
        full = np.zeros((50, 6))
        late = full.copy()
        late[15:] = 5.0
        self.assertEqual(H.chunk_distance(late, full), 0.0)
        early = full.copy()
        early[0] = 1.0
        self.assertAlmostEqual(H.chunk_distance(early, full), H.action_distance(early[:15], full[:15]), places=12)

    def test_pair_max_rel(self):
        """Seed spread: per seed pair, the largest |a - b| / range over the executed actions only."""
        ranges = np.array([2.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        a = np.zeros((50, 6))
        b = a.copy()
        b[3, 0] = 0.1           # 0.1 / 2 = 0.05
        b[20, 1] = 9.0          # not executed
        c = a.copy()
        c[0, 2] = 0.3
        self.assertEqual(len(H.pair_max_rel([a, b, c], ranges)), 3)
        np.testing.assert_allclose(sorted(H.pair_max_rel([a, b, c], ranges)), [0.05, 0.3, 0.3])

    def test_tiny_floor_flag(self):
        """Identical chunks: floor 0 and the tiny-floor flag set (Review Focus 4)."""
        chunks = [np.ones((50, 6))] * 4
        self.assertEqual(H.floor_from_runs(chunks), 0.0)
        self.assertTrue(H.tiny_floor(0.0))
        self.assertFalse(H.tiny_floor(0.05))


class TestStaticPatches(unittest.TestCase):
    T = SP.Layout("test", image_px=64, patch_px=8, group=4, fit="stretch")

    def _texture(self, seed=0):
        return np.random.default_rng(seed).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)

    def test_static_video(self):
        f = self._texture()
        frames = np.stack([f] * 6)
        r = SP.static_fraction(frames, fps=30, gap_s=0.1, layout=self.T, thresholds=[2])[0]
        self.assertEqual(r["frac_patches"], 1.0)
        self.assertEqual(r["frac_tokens"], 1.0)

    def test_shifted_video(self):
        f = self._texture()
        g = np.roll(f, 8, axis=1)
        m = SP.static_mask(f, g, self.T, thr=2)
        self.assertLess(m.patch_static[m.patch_valid].mean(), 0.05)

    def test_group_rule(self):
        """One changed patch inside a 4 x 4 group: that token is not static; the other 63 patches stay static."""
        f = self._texture()
        g = f.copy()
        g[0:8, 0:8] = 255 - g[0:8, 0:8]
        m = SP.static_mask(f, g, self.T, thr=2)
        self.assertEqual(int(m.patch_static.sum()), 63)
        self.assertFalse(m.token_static[0, 0])
        self.assertEqual(int(m.token_static.sum()), 3)

    def test_padding_excluded(self):
        """Half the patch grid marked invalid (padding): fractions count valid patches only; padded share 0.5
        (Review Focus 2)."""
        f = self._texture()
        g = f.copy()
        g[:32] = 255 - g[:32]                       # the top half changes...
        valid = np.zeros((8, 8), dtype=bool)
        valid[4:] = True                            # ...but only the bottom half is real image
        frames = np.stack([f, g])
        r = SP.static_fraction(frames, fps=10, gap_s=0.1, layout=self.T, thresholds=[2], valid=valid)[0]
        self.assertEqual(r["frac_patches"], 1.0)
        self.assertEqual(r["padded_share"], 0.5)

    def test_gap_rounding(self):
        """fps 30, gap 0.27 s -> 8 frames, actual 0.2667 s; a gap below one frame uses one frame
        (Review Focus 3)."""
        self.assertEqual(SP.gap_frames(30, 0.27), (8, 8 / 30))
        self.assertEqual(SP.gap_frames(10, 0.033), (1, 0.1))

    def test_pad_layout_valid_grid(self):
        """640 x 480 into SmolVLA's 512 pad layout with 16 px patches: a 512 x 384 image plus 128 rows of padding;
        lerobot's resize_with_pad pads at the top and left, so the top 8 patch rows are padding."""
        lay = SP.LAYOUTS["smolvla"]
        _, valid = SP.prepare(np.zeros((480, 640, 3), dtype=np.uint8), lay)
        self.assertEqual(valid.shape, (32, 32))
        self.assertEqual(int(valid.sum()), 24 * 32)
        self.assertFalse(valid[:8].any())
        self.assertTrue(valid[8:].all())


class TestQuantNumpy(unittest.TestCase):
    def test_int8_gemm_matches_golden(self):
        rng = np.random.default_rng(1)
        for m, k, n in [(5, 7, 3), (16, 2560, 8), (1, 4096, 4)]:
            x = rng.integers(-128, 128, size=(m, k), dtype=np.int8)
            w = rng.integers(-128, 128, size=(n, k), dtype=np.int8)       # nn.Linear layout: (out, in)
            self.assertTrue(np.array_equal(Q.int8_gemm_wrap(x, w), gemm_i32(x, w.T)), (m, k, n))

    def test_wrap(self):
        self.assertEqual(int(Q.wrap32(np.array([2 ** 31]))[0]), -2 ** 31)
        self.assertEqual(int(Q.wrap32(np.array([-2 ** 31 - 1]))[0]), 2 ** 31 - 1)
        self.assertEqual(int(Q.wrap32(np.array([12345]))[0]), 12345)


class TestFaults(unittest.TestCase):
    def test_flip_int8(self):
        self.assertEqual(F.flip_bit_int8(0, 7), -128)
        self.assertEqual(F.flip_bit_int8(-1, 0), -2)
        self.assertEqual(F.flip_bit_int8(5, 1), 7)
        self.assertEqual(F.flip_bit_int8(-128, 7), 0)

    def test_flip_int32(self):
        self.assertEqual(F.flip_bit_int32(0, 31), -2 ** 31)
        self.assertEqual(F.flip_bit_int32(-1, 0), -2)
        self.assertEqual(F.flip_bit_int32(100, 20), 100 + 2 ** 20)

    def test_flip_bf16(self):
        self.assertEqual(F.flip_bit_bf16(0x3F80, 15), 0xBF80)          # 1.0 -> -1.0
        self.assertEqual(F.flip_bit_bf16(0x3F80, 0), 0x3F81)

    def test_sample_uniform(self):
        """Two layers with 3:1 weight counts: about 75 % / 25 % of 4,000 samples; bits uniform over 0..7."""
        rng = np.random.default_rng(0)
        shapes = {"a": [(3, 100)], "b": [(1, 100)]}
        specs = [F.sample_fault("prefix", "weight", "transient", rng, shapes) for _ in range(4000)]
        share_a = sum(s.layer == "a" for s in specs) / 4000
        self.assertAlmostEqual(share_a, 0.75, delta=0.03)
        self.assertEqual({s.bit for s in specs}, set(range(8)))
        self.assertTrue(all(0 <= s.index[0] < (3 if s.layer == "a" else 1) and 0 <= s.index[1] < 100 for s in specs))
        self.assertTrue(all(s.step is None for s in specs))

    def test_sample_acc_calls_and_steps(self):
        """acc: calls weighted by their output size; expert_j stages carry step j; 32 bits."""
        rng = np.random.default_rng(1)
        shapes = {"x": [(10, 10), (30, 10)]}
        specs = [F.sample_fault("expert_4", "acc", "transient", rng, shapes) for _ in range(4000)]
        self.assertAlmostEqual(sum(s.call == 1 for s in specs) / 4000, 0.75, delta=0.03)
        self.assertEqual(max(s.bit for s in specs), 31)
        self.assertTrue(all(s.step == 4 for s in specs))

    def test_stage_of(self):
        self.assertEqual(F.stage_of("vlm_with_expert.vlm.model.vision_model.encoder.layers.0.mlp.fc1"), "vision")
        self.assertEqual(F.stage_of("vlm_with_expert.vlm.model.connector.modality_projection.proj"), "vision")
        self.assertEqual(F.stage_of("vlm_with_expert.vlm.model.text_model.layers.3.mlp.up_proj"), "prefix")
        self.assertEqual(F.stage_of("state_proj"), "prefix")
        self.assertEqual(F.stage_of("attn.prefix.3.qk"), "prefix")
        self.assertEqual(F.stage_of("vlm_with_expert.lm_expert.layers.3.mlp.up_proj"), "expert")
        self.assertEqual(F.stage_of("action_time_mlp_in"), "expert")
        self.assertEqual(F.stage_of("attn.expert.0.pv1"), "expert")

    def test_wilson(self):
        lo, hi = F.wilson(10, 100)
        self.assertAlmostEqual(lo, 0.055, delta=0.001)
        self.assertAlmostEqual(hi, 0.174, delta=0.001)
        self.assertEqual(F.wilson(0, 0), (0.0, 1.0))

    def test_classify(self):
        self.assertEqual(F.classify(0.001, 1.0, False, 0.0), ("masked", False))
        self.assertEqual(F.classify(0.5, 1.0, False, 0.06), ("tolerable", True))
        self.assertEqual(F.classify(1.5, 1.0, False, 0.01), ("critical", False))
        self.assertEqual(F.classify(float("nan"), 1.0, True, float("nan")), ("critical", True))

    def test_classify_tiny_floor(self):
        """Final review #5 (Review Focus 4): a tiny floor gives no floor class; the fixed threshold still applies,
        and a non-finite output is still critical."""
        self.assertEqual(F.classify(0.0, 0.0, False, 0.0), ("excluded", False))
        self.assertEqual(F.classify(0.5, 0.0, False, 0.06), ("excluded", True))
        self.assertEqual(F.classify(float("nan"), 0.0, True, float("nan")), ("critical", True))

    def test_cell_row_skips_excluded(self):
        """The floor rate of a cell is counted over the records that have a floor class."""
        rs = [{"cls": "masked", "crit_fixed": False, "nonfinite": False, "dist": 0.0},
              {"cls": "critical", "crit_fixed": True, "nonfinite": False, "dist": 2.0},
              {"cls": "excluded", "crit_fixed": True, "nonfinite": False, "dist": 0.5}]
        row = F.cell_row(("acc", "expert_1", "transient"), rs)
        self.assertEqual((row["n"], row["excluded"], row["critical"], row["crit_fixed"]), (3, 1, 1, 2))
        self.assertEqual(row["rate"], 0.5)
        self.assertEqual((row["ci_lo"], row["ci_hi"]), tuple(round(x, 5) for x in F.wilson(1, 2)))
        self.assertAlmostEqual(row["rate_fixed"], round(2 / 3, 5))

    def test_bit_table(self):
        """Per (site, mode, bit) counts over all stages; sites in the order weight, acc, kv; bits ascending."""
        def rec(site, bit, cls, cf, nf=False, mode="transient", stage="expert_1"):
            return {"site": site, "stage": stage, "mode": mode, "bit": bit, "cls": cls, "crit_fixed": cf,
                    "nonfinite": nf}
        recs = [rec("kv", 14, "critical", True, True), rec("kv", 14, "masked", False, stage="expert_2"),
                rec("kv", 3, "tolerable", False), rec("weight", 7, "tolerable", True, stage="vision"),
                rec("kv", 14, "critical", True, True, mode="persistent")]
        rows = F.bit_table(recs)
        self.assertEqual([(r["site"], r["mode"], r["bit"]) for r in rows],
                         [("weight", "transient", 7), ("kv", "transient", 3), ("kv", "transient", 14),
                          ("kv", "persistent", 14)])
        kv14 = rows[2]
        self.assertEqual((kv14["n"], kv14["critical"], kv14["crit_fixed"], kv14["nonfinite"]), (2, 1, 1, 1))
        self.assertEqual((kv14["rate"], kv14["rate_fixed"]), (0.5, 0.5))
        self.assertEqual(rows[0]["rate_fixed"], 1.0)


if __name__ == "__main__":
    unittest.main()


class TestReuseCost(unittest.TestCase):
    """B2 steps 3-4 (src/p4_ideas/reuse_cost.py)."""

    @classmethod
    def setUpClass(cls):
        import reuse_cost as RC
        cls.RC = RC
        cls.ks = RC.stage_kernels("smolvla", "vision", RC.SCHEME_DEFAULT)

    def _first(self, kind):
        return next(k for k in self.ks if k.kind == kind)

    def test_accepted_thresholds_fixed(self):
        """Final review #2: the accepted threshold per gap under the noise floor and under the fixed threshold."""
        import tempfile
        RC = self.RC
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.csv"
            p.write_text("gap_s,threshold,below_floor,crit_fixed\n0.5,2,True,False\n0.5,16,True,True\n"
                         "0.5,2,True,False\n0.5,16,True,False\n")
            self.assertEqual(RC.accepted_thresholds(p), {0.5: 16})
            self.assertEqual(RC.accepted_thresholds(p, threshold="fixed"), {0.5: 2})

    def test_engine_label(self):
        """Final review #6 (Review Focus 5): engine labels go through designs.parse_engine; a label that does not
        parse, or one with a vector width or L2 this cost path does not model, is a clear error naming it."""
        RC = self.RC
        self.assertEqual(RC._engine("64x64 W8A8 static attn-int8 rescale-array vec x1 2 MB 25.6 GB/s min_traffic"),
                         (64, 2048, 25.6, "min_traffic"))
        for bad in ("garbage", "64x64 W8A8 static attn-int8 rescale-array vec x2 2 MB 25.6 GB/s min_traffic"):
            with self.assertRaises(ValueError) as cm:
                RC._engine(bad)
            self.assertIn(bad, str(cm.exception))

    def test_scale_r1_identity(self):
        RC = self.RC
        hw, prm = RC.hardware(64, 2048, 25.6, 1.0, RC.SCHEME_DEFAULT, "min_traffic_any_db"), RC.params()
        a = [RC.CM.kernel_cost(k, hw, prm)["cycles"] for k in self.ks]
        b = [RC.CM.kernel_cost(k, hw, prm)["cycles"] for k in RC.scale_kernels(self.ks, 1.0, 1024)]
        self.assertEqual(a, b)

    def test_scale_halves_gemm_compute(self):
        g = next(k for k in self.ks if k.kind == "gemm" and k.dims["M"] == 1024)
        s = self.RC.scale_kernels([g], 0.5, 1024)[0]
        self.assertEqual(s.dims["M"], 512)
        self.assertEqual((s.dims["N"], s.dims["K"]), (g.dims["N"], g.dims["K"]))
        self.assertEqual(g.dims["M"], 1024)                         # the input is not modified

    def test_attention_keys_unchanged(self):
        a = self._first("attention")
        s = self.RC.scale_kernels([a], 0.25, 1024)[0]
        self.assertEqual((s.dims["L"], s.dims["S"]), (256, 1024))

    def test_vector_scaled(self):
        v = self._first("vector")
        s = self.RC.scale_kernels([v], 0.5, 1024)[0]
        self.assertEqual(s.elem, -(-v.elem // 2))
        self.assertEqual(s.ops[0].numel, -(-v.ops[0].numel // 2))

    def test_fresher_monotone(self):
        """Static fraction falling with the gap: some k' < k fits the full System 2's budget; a flat zero curve gives
        k' = k (no incremental run is cheaper than a full one)."""
        RC = self.RC
        t_full = 1.0
        t_inc = lambda f: 0.05 + (1 - f) * t_full                     # noqa: E731  overhead + recomputed share
        curve = lambda g: max(0.0, 0.95 - 0.4 * g)                     # noqa: E731
        k_p = RC.fresher_k(16, 0.1, t_full, t_inc, curve)
        self.assertLess(k_p, 16)
        self.assertLessEqual(t_inc(curve(k_p * 0.1)) / k_p, t_full / 16)
        self.assertGreater(t_inc(curve((k_p - 1) * 0.1)) / (k_p - 1), t_full / 16)
        self.assertEqual(RC.fresher_k(16, 0.1, t_full, t_inc, lambda g: 0.0), 16)

    def test_no_reuse_matches_dse(self):
        """frac_static = 0 and no overhead: System-2 time and energy of SmolVLA's chosen design equal part 3b's."""
        RC = self.RC
        row = RC.chosen_designs()["smolvla"]
        s = RC.saving("smolvla", row, 0.0, overhead=False)
        self.assertAlmostEqual(s["t_before_ms"], float(row["s2_ms"]), places=2)
        self.assertAlmostEqual(s["e_before_mj"], float(row["s2_mj"]), places=3)
        self.assertAlmostEqual(s["t_after_ms"], s["t_before_ms"], places=9)

    def test_frames_curve(self):
        """The verdict's static fraction comes from reuse_layout_fractions.csv (the action test's frames)."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "f.csv"
            path.write_text("gap_s,layout,threshold,frac_tokens,n_pairs\n0.1,pi05,16,0.9,6\n0.5,pi05,16,0.6,6\n"
                            "0.1,pi05,8,0.5,6\n0.1,groot,16,0.1,6\n")
            c = self.RC.frames_curve("pi05", 16, path)
            self.assertAlmostEqual(c(0.1), 0.9)
            self.assertAlmostEqual(c(0.5), 0.6)

    def test_curve_interpolates(self):
        c = self.RC.make_curve([(0.1, 0.8), (0.5, 0.4)])
        self.assertAlmostEqual(c(0.1), 0.8)
        self.assertAlmostEqual(c(0.05), 0.8)                           # clamped below the grid
        self.assertAlmostEqual(c(9.0), 0.4)                            # clamped above
        self.assertTrue(0.4 < c(0.3) < 0.8)


class TestLifetime(unittest.TestCase):
    """B1 lifetime model (src/p4_ideas/designs.py, lifetime.py)."""

    def test_parse_engine(self):
        import designs as D
        s = D.parse_engine("64x64 W8A8 static attn-int8 rescale-array vec x1 2 MB 25.6 GB/s min_traffic")
        self.assertEqual((s.n, s.spad_mb, s.bw_gbs, s.tiling, s.vec_mult, s.l2_mb), (64, 2.0, 25.6, "min_traffic", 1, 0.0))
        self.assertEqual(s.scheme, "W8A8 static attn-int8 rescale-array")
        s = D.parse_engine("32x32 W8A8 static attn-int8 rescale-vector vec x1 1 MB 25.6 GB/s min_traffic")
        self.assertEqual((s.n, s.spad_mb, s.scheme), (32, 1.0, "W8A8 static attn-int8 rescale-vector"))
        s = D.parse_engine("64x64 W4A16 / W8A8 static attn-int8 rescale-array vec x1 2 MB 102.4 GB/s min_traffic L2 1 MB")
        self.assertEqual((s.scheme, s.l2_mb), ("W4A16 / W8A8 static attn-int8 rescale-array", 1.0))

    def test_parse_engine_rejects(self):
        import designs as D
        with self.assertRaises(ValueError) as cm:
            D.parse_engine("foo")
        self.assertIn("foo", str(cm.exception))

    def _bits(self, s2_bits, s1_bits):
        return [{"system": "S2", "stage": "prefix", "seconds": 1.0, "mult": 1, "weight_bits": s2_bits,
                 "acc_bits": 0, "act_bits": 0, "kv_bits": 0, "kv_dram_bits": 0},
                {"system": "S1", "stage": "expert_1", "seconds": 1.0, "mult": 1, "weight_bits": s1_bits,
                 "acc_bits": 0, "act_bits": 0, "kv_bits": 0, "kv_dram_bits": 0}]

    def test_vulnerability_toy(self):
        import lifetime as L
        rates = [{"site": "weight", "stage": "prefix", "mode": "transient", "rate": "0.1", "rate_fixed": "0.1"},
                 {"site": "weight", "stage": "expert_1", "mode": "transient", "rate": "0.05", "rate_fixed": "0.05"}]
        v = L.vulnerability(rates, self._bits(10, 10), k=1, domain="onchip")
        self.assertAlmostEqual(v["S2"]["V"], 1.0)
        self.assertAlmostEqual(v["S1"]["V"], 0.5)
        self.assertAlmostEqual(v["S2"]["V_per_bit_s"] / v["S1"]["V_per_bit_s"], 2.0)

    def test_reach_k(self):
        import lifetime as L
        rates = [{"site": "kv", "stage": "expert", "mode": "persistent", "rate": "0.2", "rate_fixed": "0.3"}]
        bits = [{"system": "S1", "stage": "expert_1", "seconds": 1.0, "mult": 1, "weight_bits": 0, "acc_bits": 0,
                 "act_bits": 0, "kv_bits": 0, "kv_dram_bits": 100}]
        v1 = L.vulnerability(rates, bits, k=1, domain="dram", period_s=0.5)
        v4 = L.vulnerability(rates, bits, k=4, domain="dram", period_s=0.5)
        self.assertAlmostEqual(v4["KV"]["V"], 2.5 * v1["KV"]["V"])      # an upset reaches (k + 1) / 2 chunks on average
        self.assertAlmostEqual(v1["KV"]["bit_s"], 100 * 0.5)
        self.assertAlmostEqual(v1["KV"]["V"], 0.2 * 50)
        self.assertAlmostEqual(L.vulnerability(rates, bits, k=1, domain="dram", period_s=0.5,
                                               threshold="fixed")["KV"]["V"], 0.3 * 50)

    def test_s2_reach_k(self):
        """S2 runs once per k periods (bit_s / k per period) and its output reaches k chunks."""
        import lifetime as L
        rates = [{"site": "weight", "stage": "prefix", "mode": "transient", "rate": "0.1", "rate_fixed": "0.1"},
                 {"site": "weight", "stage": "expert_1", "mode": "transient", "rate": "0.05", "rate_fixed": "0.05"}]
        v = L.vulnerability(rates, self._bits(10, 10), k=4, domain="onchip")
        self.assertAlmostEqual(v["S2"]["bit_s"], 2.5)
        self.assertAlmostEqual(v["S2"]["V"], 1.0)
        self.assertAlmostEqual(v["S2"]["V_per_bit_s"], 0.4)
        self.assertAlmostEqual(v["S1"]["V"], 0.5)

    def test_missing_rate_raises(self):
        import lifetime as L
        with self.assertRaises(KeyError) as cm:
            L.vulnerability([], self._bits(10, 0), k=1, domain="onchip")
        self.assertIn("prefix", str(cm.exception))

    def test_denoise_split_over_steps(self):
        """A cost-model 'denoise' row (mult = steps) is spread over expert_1..expert_10 with each step's rate."""
        import lifetime as L
        rates = [{"site": "acc", "stage": f"expert_{j}", "mode": "transient", "rate": str(0.1 * (j == 1)),
                  "rate_fixed": "0"} for j in range(1, 11)]
        bits = [{"system": "S1", "stage": "denoise", "seconds": 1.0, "mult": 10, "weight_bits": 0, "acc_bits": 5,
                 "act_bits": 0, "kv_bits": 0, "kv_dram_bits": 0}]
        v = L.vulnerability(rates, bits, k=1, domain="onchip")
        self.assertAlmostEqual(v["S1"]["bit_s"], 50.0)
        self.assertAlmostEqual(v["S1"]["V"], 0.1 * 5.0)

    def test_verdict_zero_s1_rate(self):
        """No critical S1 flip at all: the ratio is infinite, its lower bound comes from the S1 interval, no crash."""
        import lifetime as L
        def g(system, thr, V, lo, hi):
            return {"k": 1, "domain": "onchip", "threshold": thr, "design": "one NPU, k = 1", "system": system,
                    "bit_s": 10.0, "V": V, "V_lo": lo, "V_hi": hi, "V_per_bit_s": V / 10.0}
        vuln = [g("S2", t, 1.0, 0.5, 2.0) for t in ("floor", "fixed")] + [g("S1", t, 0.0, 0.0, 0.1)
                                                                          for t in ("floor", "fixed")]
        rates = [{"mode": "transient", "stage": "expert_1", "n": "10", "masked": "9", "tolerable": "1",
                  "crit_fixed": "0"}]
        rows = L.verdict_rows(vuln, rates)
        self.assertTrue(rows[0]["passes"])
        self.assertIn("inf", rows[0]["value"])
        self.assertIn("5-inf", rows[0]["value"])            # interval: (0.05) / (0.01) = 5 to infinity
        self.assertEqual(rows[-1]["value"], "go")

    def test_masked_share_skips_excluded(self):
        """Records without a floor class (tiny floor) are left out of the floor share."""
        import lifetime as L
        rates = [{"mode": "transient", "stage": "expert_1", "n": "10", "masked": "4", "tolerable": "4",
                  "critical": "0", "excluded": "2", "crit_fixed": "1"}]
        self.assertEqual(L.masked_share(rates), 1.0)
        self.assertAlmostEqual(L.masked_share(rates, threshold="fixed"), 0.9)

    def test_verdict_interval_label(self):
        """Final review #4: the factor's range comes from per-cell 95 % intervals combined at their extremes, so it
        is labelled as bounds, not as a 95 % interval."""
        import lifetime as L
        def g(system, thr, V, lo, hi):
            return {"k": 1, "domain": "onchip", "threshold": thr, "design": "one NPU, k = 1", "system": system,
                    "bit_s": 10.0, "V": V, "V_lo": lo, "V_hi": hi, "V_per_bit_s": V / 10.0}
        vuln = [g("S2", t, 4.0, 2.0, 8.0) for t in ("floor", "fixed")] + [g("S1", t, 1.0, 0.5, 2.0)
                                                                          for t in ("floor", "fixed")]
        rates = [{"mode": "transient", "stage": "expert_1", "n": "10", "masked": "9", "tolerable": "1",
                  "crit_fixed": "0"}]
        v = L.verdict_rows(vuln, rates)[0]["value"]
        self.assertIn("bounds from per-cell 95% intervals 1-16", v)
        self.assertNotIn("95% interval ", v)

    def test_campaign_scheme(self):
        """The gate's scheme (accuracy_gate.csv) with the design's rescale variant; vector when it has none."""
        import lifetime as L
        self.assertEqual(L.campaign_scheme("W8A8 static attn-int8 rescale-array", gate="W8A8 dynamic attn-bf16"),
                         "W8A8 dynamic attn-bf16 rescale-array")
        self.assertEqual(L.campaign_scheme("W4A16", gate="W8A8 dynamic attn-bf16"),
                         "W8A8 dynamic attn-bf16 rescale-vector")

    def test_live_bits_campaign_scheme(self):
        """Under attn-bf16 the cache holds bf16 values and attention keeps no int32 accumulator."""
        import designs as D
        import lifetime as L
        row = next(r for r in D.chosen("SmolVLA") if r["k"] == "1" and r["design"] == "one NPU, k = 1"
                   and r["point"] == "s = 15")
        s1 = L.live_bits("smolvla", "S1", row, scheme="W8A8 dynamic attn-bf16 rescale-vector")
        self.assertAlmostEqual(sum(r["kv_dram_bits"] for r in s1), 2467840 * 16, delta=0.06 * 2467840 * 16)
        att = [r for r in s1 if r["kind"] in ("attention", "bmm")]      # attention matmuls (bmm) or fused attention
        self.assertTrue(att)
        self.assertTrue(all(r["acc_bits"] == 0 for r in att))

    def test_live_bits_smolvla(self):
        """Every SmolVLA kernel of the chosen design gets a row; GEMMs hold weight and accumulator bits; the
        expert's reads of the prefix KV give kv bits; the seconds add up to the system's time in part 3b."""
        import designs as D
        import lifetime as L
        row = next(r for r in D.chosen("SmolVLA") if r["k"] == "1" and r["design"] == "one NPU, k = 1"
                   and r["point"] == "s = 15")
        s1 = L.live_bits("smolvla", "S1", row)
        self.assertTrue(all(r["weight_bits"] > 0 and r["acc_bits"] > 0 for r in s1 if r["kind"] == "gemm"))
        self.assertGreater(sum(r["kv_bits"] for r in s1), 0)
        # the cache: interface_elems int8 values (the recorded sizes are fp32 bytes)
        self.assertAlmostEqual(sum(r["kv_dram_bits"] for r in s1), 2467840 * 8, delta=0.06 * 2467840 * 8)
        t = sum(r["seconds"] * r["mult"] for r in s1)
        self.assertAlmostEqual(t * 1e3, float(row["s1_ms"]), delta=0.02 * float(row["s1_ms"]))
