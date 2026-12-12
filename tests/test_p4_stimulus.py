"""Part 4 Track A Task 9: stimulus for the tile from real SmolVLA layers (src/p4_rtl/stimulus.py). NumPy only."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src" / "p4_rtl", ROOT / "src" / "common"):
    sys.path.insert(0, str(p))

import golden as G  # noqa: E402
import stimulus as S  # noqa: E402


def synthetic_npz(path, m=64, k=128, nout=32, seed=0):
    rng = np.random.default_rng(seed)
    np.savez(path, x=rng.normal(0, 1.5, (m, k)).astype(np.float32), w=rng.normal(0, 0.05, (k, nout)).astype(np.float32))


class TestStimulus(unittest.TestCase):
    def test_quantize_roundtrip(self):
        """The dequantized int8 GEMM is within 2 % relative RMS of the fp32 GEMM (dynamic and static scales), and
        the bf16 output of the tile's golden model is too."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "l.npz"
            synthetic_npz(p)
            raw = np.load(p)
            ref = raw["x"].astype(np.float64) @ raw["w"].astype(np.float64)
            for mode in ("dynamic", "static"):
                q = S.quantize_layer(p, mode=mode)
                self.assertEqual(q["x_i8"].dtype, np.int8)
                self.assertEqual(q["w_i8"].dtype, np.int8)
                acc = G.gemm_i32(q["x_i8"], q["w_i8"]).astype(np.float64)
                deq = acc * q["s_x"][:, None] * q["s_w"][None, :]
                rel = np.sqrt(np.mean((deq - ref) ** 2) / np.mean(ref ** 2))
                self.assertLess(rel, 0.02, mode)
                bf = G.bf16_to_f32(G.requant_bf16_rows(G.gemm_i32(q["x_i8"], q["w_i8"]), q["scale_bf16"][None, :],
                                                       q["row_scale_bf16"][:, None])).astype(np.float64)
                self.assertLess(np.sqrt(np.mean((bf - ref) ** 2) / np.mean(ref ** 2)), 0.02, mode)
            qs = S.quantize_layer(p, mode="static")
            self.assertEqual(len(np.unique(qs["s_x"])), 1)
            y8 = G.requant_i8(G.gemm_i32(qs["x_i8"], qs["w_i8"]), qs["m0"][None, :], qs["shift"][None, :], qs["zp"])
            self.assertLessEqual(int(np.abs(y8.astype(np.int64)).max()), 127)

    def test_tiles_cover_gemm(self):
        """M = 150 in pieces of 64, 64, 22 rows; K and Nout padded with zeros to multiples of N; the pieces' GEMMs
        joined equal the full GEMM."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "l.npz"
            synthetic_npz(p, m=150, k=100, nout=20)
            q = S.quantize_layer(p)
            ts = S.tiles(q, 8, 64)
            self.assertEqual([t["x_i8"].shape[0] for t in ts], [64, 64, 22])
            self.assertTrue(all(t["x_i8"].shape[1] == 104 and t["w_i8"].shape == (104, 24) for t in ts))
            joined = np.vstack([G.gemm_i32(t["x_i8"], t["w_i8"])[:, :20] for t in ts])
            np.testing.assert_array_equal(joined, G.gemm_i32(q["x_i8"], q["w_i8"]))
            self.assertEqual(ts[2]["row_scale_bf16"].shape, (22,))
            self.assertEqual(ts[0]["scale_bf16"].shape, (24,))

    def test_random_like_std(self):
        r = S.random_like(256, 512, 64, std_x=2.0, std_w=0.03, seed=1)
        self.assertAlmostEqual(float(r["x"].std()), 2.0, delta=0.1)
        self.assertAlmostEqual(float(r["w"].std()), 0.03, delta=0.0015)
        self.assertEqual(r["x"].shape, (256, 512))
        self.assertEqual(r["w"].shape, (512, 64))


if __name__ == "__main__":
    unittest.main()
