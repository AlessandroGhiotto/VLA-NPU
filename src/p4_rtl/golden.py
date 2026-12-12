"""Golden (reference) models of the part-4a int8 weight-stationary tile.

Every expected output and cycle count the RTL testbenches check comes from here:

- gemm_i32: int8 x int8 GEMM with int32 accumulation (the array plus the K-fold accumulator).
- requant_i8: the integer-only rescale int32 -> int8 (fixed-point multiplier m0 / 2^shift, round half up,
  zero point, saturation), per output column.
- rne_bf16 / bf16_to_f32 / requant_bf16: the rescale int32 -> bf16 (round to nearest even at each step).
- quant_scale: a real scale as (m0, shift) for requant_i8.
- tile_cycles: array-busy cycles of one tile call, the closed form the DSE uses (mapping.ws_cycles with double
  buffering, weight preload not free).
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import mapping  # noqa: E402


def gemm_i32(x, w):
    """Y = X @ W for int8 X (M, K) and int8 W (K, N), accumulated exactly and returned as int32.

    The tile does not saturate: the sum must fit in int32, which holds for K <= 2^17 (K * 2^14 <= 2^31)."""
    x = np.asarray(x)
    w = np.asarray(w)
    assert x.dtype == np.int8 and w.dtype == np.int8, (x.dtype, w.dtype)
    y = x.astype(np.int64) @ w.astype(np.int64)
    assert np.all((y >= -2**31) & (y < 2**31)), "int32 overflow in the reference GEMM"
    return y.astype(np.int32)


def requant_i8(acc, m0, shift, zp):
    """sat8(((acc * m0) + 2^(shift-1)) >> shift + zp), per column (m0 and shift broadcast over the last axis).

    `>>` is an arithmetic shift (floor), so a tie rounds towards +infinity (round half up). With
    0 < m0 < 2^31 and 1 <= shift <= 62 every intermediate fits in int64."""
    acc = np.asarray(acc, dtype=np.int64)
    m0 = np.asarray(m0, dtype=np.int64)
    shift = np.asarray(shift, dtype=np.int64)
    assert np.all((m0 > 0) & (m0 < 2**31)), "m0 out of range"
    assert np.all((shift >= 1) & (shift <= 62)), "shift out of range"
    r = (acc * m0 + (np.int64(1) << (shift - 1))) >> shift
    return np.clip(r + int(zp), -128, 127).astype(np.int8)


def rne_bf16(x):
    """float32 -> bf16 bit pattern (uint16), round to nearest, ties to even. NaN and Inf are not handled
    (the tile never produces them: inputs are int32 and finite scales)."""
    bits = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16).astype(np.uint16)


def bf16_to_f32(b):
    """bf16 bit pattern (uint16) -> float32 (exact)."""
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def int_to_bf16(acc):
    """Integer (|acc| <= 2^31) -> bf16 bit pattern, one round to nearest, ties to even, on the integer itself
    (converting through float32 first would round twice for |acc| >= 2^24)."""
    a = np.asarray(acc, dtype=np.int64)
    m = np.abs(a)
    e = np.where(m > 0, np.frexp(m.astype(np.float64))[1] - 1, 0)        # position of the leading one
    sh = np.maximum(e - 7, 0)                                           # bits below the 8-bit significand
    kept = m >> sh
    rem = m - (kept << sh)
    half = np.where(sh > 0, np.int64(1) << np.maximum(sh - 1, 0), 0)
    up = (sh > 0) & ((rem > half) | ((rem == half) & ((kept & 1) == 1)))
    kept = kept + up
    ovf = kept == 256
    kept = np.where(ovf, 128, kept)
    e = e + ovf
    man = np.where(e >= 7, kept & 0x7F, (m << np.maximum(7 - e, 0)) & 0x7F)
    bits = (np.where(a < 0, 1, 0) << 15) | ((e + 127) << 7) | man
    return np.where(m == 0, 0, bits).astype(np.uint16)


def requant_bf16(acc, scale_bf16):
    """int32 -> bf16 rescale: round acc to bf16 (int_to_bf16), multiply by the bf16 scale of its column, round again.

    The product of two bf16 values (8-bit significands) is exact in float32, so the second step is a
    single rounding of the exact product."""
    a = bf16_to_f32(int_to_bf16(acc))
    s = bf16_to_f32(scale_bf16)
    return rne_bf16((a * s).astype(np.float32))


def requant_bf16_rows(acc, scale_col_bf16, scale_row_bf16):
    """int32 -> bf16 with a per-column (weight) and a per-row (token, dynamic quantization) scale:
    bf16(bf16(acc) * s_col * s_row). Three 8-bit significands multiply to at most 24 bits, so the float32 product
    is exact and the result has one rounding (RNE). With s_row = 1.0 it equals requant_bf16."""
    a = bf16_to_f32(int_to_bf16(acc)).astype(np.float64)
    p = a * bf16_to_f32(scale_col_bf16).astype(np.float64) * bf16_to_f32(scale_row_bf16).astype(np.float64)
    assert np.array_equal(p.astype(np.float32).astype(np.float64), p), "product not exact in float32"
    return rne_bf16(p.astype(np.float32))


def quant_scale(real_scale):
    """(m0, shift) with m0 in [2^30, 2^31) and m0 / 2^shift within 2^-31 relative of real_scale."""
    assert real_scale > 0
    frac, exp = math.frexp(real_scale)  # real_scale = frac * 2^exp, frac in [0.5, 1)
    m0 = round(frac * 2**31)
    shift = 31 - exp
    if m0 == 2**31:
        m0 //= 2
        shift -= 1
    assert 1 <= shift <= 62, f"scale {real_scale} needs shift {shift}"
    return m0, shift


def tile_cycles(M, N, K, lanes):
    """Array-busy cycles of one tile call (M rows streamed through ceil(K/lanes) x ceil(N/lanes) folds), from the
    first weight-load cycle to the cycle the last partial sum leaves the array: the DSE's closed form."""
    return mapping.ws_cycles(M, N, K, lanes, lanes, double_buffer=True, preload_free=False)


def tile_cycles_split(M, N, K, lanes, m_max):
    """Array-busy cycles when M rows are sent as consecutive tile calls of at most m_max rows each (the accumulator
    buffer holds m_max rows): the sum of tile_cycles over the pieces."""
    full, rest = divmod(M, m_max)
    return full * tile_cycles(m_max, N, K, lanes) + (tile_cycles(rest, N, K, lanes) if rest else 0)
