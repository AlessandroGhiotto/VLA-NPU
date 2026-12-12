"""Golden models of the part-4a RTL tile (src/p4_rtl/golden.py)."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "src"
for d in ("p4_rtl", "p2_dse", "common"):
    sys.path.insert(0, str(ROOT / d))
import golden as G  # noqa: E402
import cost_model  # noqa: E402
from mapping import Tile  # noqa: E402


def f32_from_bits(bits):
    return np.array([bits], dtype=np.uint32).view(np.float32)


class GoldenTest(unittest.TestCase):
    def test_gemm_extremes(self):
        K = 4096
        x = np.full((3, K), -128, dtype=np.int8)
        w = np.full((K, 5), -128, dtype=np.int8)
        y = G.gemm_i32(x, w)
        self.assertEqual(y.dtype, np.int32)
        self.assertTrue((y == K * 16384).all())

    def test_gemm_random_matches_int64(self):
        rng = np.random.default_rng(0)
        x = rng.integers(-128, 128, (7, 33), dtype=np.int8)
        w = rng.integers(-128, 128, (33, 9), dtype=np.int8)
        np.testing.assert_array_equal(G.gemm_i32(x, w), x.astype(np.int64) @ w.astype(np.int64))

    def test_requant_i8_tie_and_saturation(self):
        m0, sh = np.array([2**30]), np.array([31])
        self.assertEqual(int(G.requant_i8(np.array([3], np.int32), m0, sh, 0)[0]), 2)
        self.assertEqual(int(G.requant_i8(np.array([-3], np.int32), m0, sh, 0)[0]), -1)
        self.assertEqual(int(G.requant_i8(np.array([10**9], np.int32), m0, np.array([1]), 0)[0]), 127)
        self.assertEqual(int(G.requant_i8(np.array([-10**9], np.int32), m0, np.array([1]), 0)[0]), -128)
        self.assertEqual(int(G.requant_i8(np.array([3], np.int32), m0, sh, 5)[0]), 7)
        self.assertEqual(int(G.requant_i8(np.array([250], np.int32), m0, sh, 5)[0]), 127)  # 125 + 5 saturates
        self.assertEqual(G.requant_i8(np.array([3], np.int32), m0, sh, 0).dtype, np.int8)

    def test_requant_i8_per_column(self):
        acc = np.array([[100, 100], [-100, -100]], np.int32)
        out = G.requant_i8(acc, np.array([2**30, 2**30]), np.array([31, 32]), 0)
        np.testing.assert_array_equal(out, [[50, 25], [-50, -25]])

    def test_rne_bf16(self):
        self.assertEqual(int(G.rne_bf16(np.array([1.0], np.float32))[0]), 0x3F80)
        self.assertEqual(int(G.rne_bf16(f32_from_bits(0x3F808000))[0]), 0x3F80)  # tie, even stays
        self.assertEqual(int(G.rne_bf16(f32_from_bits(0x3F818000))[0]), 0x3F82)  # tie, odd rounds up
        self.assertEqual(int(G.rne_bf16(f32_from_bits(0x3FFF8000))[0]), 0x4000)  # carry into the exponent
        self.assertEqual(int(G.rne_bf16(f32_from_bits(0x3F808001))[0]), 0x3F81)  # above the tie
        self.assertEqual(G.rne_bf16(np.array([1.0], np.float32)).dtype, np.uint16)

    def test_requant_bf16_matches_float(self):
        rng = np.random.default_rng(1)
        acc = rng.integers(-2**20, 2**20, (64, 8), dtype=np.int32)
        scale = G.rne_bf16(np.full(8, 2.0**-10, np.float32))
        out = G.bf16_to_f32(G.requant_bf16(acc, scale)).astype(np.float64)
        ref = acc.astype(np.float64) * 2.0**-10
        nz = ref != 0
        self.assertLessEqual(np.max(np.abs(out[nz] - ref[nz]) / np.abs(ref[nz])), 2.0**-8)

    def test_requant_bf16_carry(self):
        # acc = 255 -> bf16(255.0) = 0x437F exactly; times 1.0 stays 0x437F. acc = 511 rounds to 512 = 0x4400.
        one = G.rne_bf16(np.array([1.0], np.float32))
        self.assertEqual(int(G.requant_bf16(np.array([255], np.int32), one)[0]), 0x437F)
        self.assertEqual(int(G.requant_bf16(np.array([511], np.int32), one)[0]), 0x4400)

    def test_int_to_bf16_single_rounding(self):
        """int32 -> bf16 rounds once (RNE on the integer). 2^24 + 2^17 + 2^16 - 1 is below the tie, so it rounds down
        to 2^24 + 2^17 = 0x4B81; rounding through float32 first would make it a tie and round up to 0x4B82."""
        self.assertEqual(int(G.int_to_bf16(np.array([16973823]))[0]), 0x4B81)
        self.assertEqual(int(G.int_to_bf16(np.array([-16973823]))[0]), 0xCB81)
        one = G.rne_bf16(np.array([1.0], np.float32))
        self.assertEqual(int(G.requant_bf16(np.array([16973823], np.int32), one)[0]), 0x4B81)
        self.assertEqual(int(G.int_to_bf16(np.array([0]))[0]), 0)
        self.assertEqual(int(G.int_to_bf16(np.array([-2**31]))[0]), 0xCF00)
        rng = np.random.default_rng(3)                      # below 2^24 float32 is exact: one rounding either way
        a = rng.integers(-2**24, 2**24, 20000)
        np.testing.assert_array_equal(G.int_to_bf16(a), G.rne_bf16(a.astype(np.float32)))

    def test_requant_bf16_rows(self):
        """Dynamic (per-token) scales: out = bf16(bf16(acc) * s_col * s_row). The three 8-bit significands give a
        24-bit product, exact in float32, so there is one final rounding; s_row = 1.0 gives requant_bf16."""
        rng = np.random.default_rng(4)
        acc = rng.integers(-2**31, 2**31, (64, 8), dtype=np.int64).astype(np.int32)
        s_col = G.rne_bf16(2.0 ** rng.uniform(-20, -5, 8).astype(np.float32))
        s_row = G.rne_bf16(2.0 ** rng.uniform(-10, 0, 64).astype(np.float32))
        one = np.full(64, 0x3F80, np.uint16)
        np.testing.assert_array_equal(G.requant_bf16_rows(acc, s_col[None, :], one[:, None]),
                                      G.requant_bf16(acc, s_col[None, :]))
        out = G.bf16_to_f32(G.requant_bf16_rows(acc, s_col[None, :], s_row[:, None])).astype(np.float64)
        exact = (G.bf16_to_f32(G.int_to_bf16(acc)).astype(np.float64) * G.bf16_to_f32(s_col)[None, :]
                 * G.bf16_to_f32(s_row)[:, None])
        self.assertLessEqual(np.max(np.abs(out - exact) / np.abs(exact)), 2.0 ** -8)

    def test_quant_scale(self):
        for s in (0.37, 1e-3, 2.5e-6):
            m0, shift = G.quant_scale(s)
            self.assertTrue(2**30 <= m0 < 2**31, (s, m0))
            self.assertTrue(1 <= shift <= 62, (s, shift))
            self.assertLess(abs(m0 / 2**shift - s) / s, 2.0**-30)

    def test_tile_cycles_matches_cost_model(self):
        for M, N, K, lanes in [(1, 64, 64, 16), (50, 960, 960, 16), (64, 64, 64, 8)]:
            hw = cost_model.Hardware(lanes=lanes, spad_per_lane=1 << 20, bw_gbs=51.2, dataflow="ws",
                                     preload_free=False)
            self.assertEqual(G.tile_cycles(M, N, K, lanes), cost_model._array(M, N, K, Tile(M, N, K), hw),
                             (M, N, K, lanes))

    def test_tile_cycles_formula(self):
        # 2 x 2 folds on an 8 x 8 array, M = 8: (4 - 1) * max(8, 8) + (2*8 + 8 + 8 - 2) = 24 + 30
        self.assertEqual(G.tile_cycles(8, 16, 16, 8), 54)

    def test_tile_cycles_split(self):
        """M larger than the accumulator buffer is sent as pieces of at most m_max rows, one tile call each."""
        self.assertEqual(G.tile_cycles_split(50, 16, 32, 8, 64), G.tile_cycles(50, 16, 32, 8))
        self.assertEqual(G.tile_cycles_split(150, 16, 32, 8, 64),
                         2 * G.tile_cycles(64, 16, 32, 8) + G.tile_cycles(22, 16, 32, 8))


if __name__ == "__main__":
    unittest.main()
