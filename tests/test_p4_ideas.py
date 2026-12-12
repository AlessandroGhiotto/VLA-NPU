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


if __name__ == "__main__":
    unittest.main()
