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
