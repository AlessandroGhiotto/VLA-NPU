"""Stimulus for the tile from real SmolVLA layers (part 4 Track A, Task 9). NumPy only.

  stimulus.py [--n 16] [--m 64]   -> hw/stim/tiles_n<n>.npz (every tile of the four dumped layers, plus random-like
                                     tiles with the shapes of pi0.5 and GR00T layers, for the power runs of Task 12)

Input: hw/stim/smolvla_<layer>.npz from dump_tiles.py with `x` (M, K) and `w` (K, Nout) in GEMM layout (Y = X @ W).
Quantization (`quantize_layer`):
  weights      symmetric, one scale per output column: s_w = max|w[:, c]| / 127, int8 in [-127, 127];
  activations  "dynamic" (default; the scheme B1's accuracy gate chose): one scale per row, s_x = max|x[m, :]| / 127;
               "static": one scale per tensor, max|x| / 127;
  output       bf16 path: column scale bf16(s_w), row scale bf16(s_x) (golden.requant_bf16_rows); int8 path
               (static only): s_y = max|x @ w| / 127, (m0, shift) = quant_scale(s_x * s_w / s_y), zp = 0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden as G  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STIM = ROOT / "hw" / "stim"


def _q(v, s, lo):
    return np.clip(np.round(v / s), lo, 127).astype(np.int8)


def quantize_arrays(x, w, mode: str = "dynamic") -> dict:
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    s_w = np.maximum(np.abs(w).max(0), 1e-12) / 127.0
    if mode == "dynamic":
        s_x = np.maximum(np.abs(x).max(1), 1e-12) / 127.0
    elif mode == "static":
        s_x = np.full(x.shape[0], max(np.abs(x).max(), 1e-12) / 127.0)
    else:
        raise ValueError(mode)
    x_i8 = _q(x, s_x[:, None], -128)
    w_i8 = _q(w, s_w[None, :], -127)
    out = {"x_i8": x_i8, "w_i8": w_i8, "s_x": s_x, "s_w": s_w, "mode": mode,
           "scale_bf16": G.rne_bf16(s_w.astype(np.float32)), "row_scale_bf16": G.rne_bf16(s_x.astype(np.float32)),
           "zp": 0}
    if mode == "static":
        s_y = max(np.abs(x @ w).max(), 1e-12) / 127.0
        ms = [G.quant_scale(float(s_x[0] * sw / s_y)) for sw in s_w]
        out["m0"] = np.array([m for m, _ in ms], dtype=np.int64)
        out["shift"] = np.array([s for _, s in ms], dtype=np.int64)
    else:                              # no int8 output with dynamic scales; unit scale keeps the arrays defined
        ms = [G.quant_scale(1.0)] * len(s_w)
        out["m0"] = np.array([m for m, _ in ms], dtype=np.int64)
        out["shift"] = np.array([s for _, s in ms], dtype=np.int64)
    return out


def quantize_layer(npz_path, mode: str = "dynamic") -> dict:
    d = np.load(npz_path)
    return quantize_arrays(d["x"], d["w"], mode)


def _pad(a, rows=None, cols=None):
    r = (rows or a.shape[0]) - a.shape[0]
    c = (cols or a.shape[1]) - a.shape[1]
    return np.pad(a, ((0, r), (0, c)))


def tiles(q: dict, n: int, m: int) -> list[dict]:
    """Pieces of at most m rows; K and Nout padded with zeros to multiples of n (padded columns get the scale of
    column 0, padded K rows of W are zero so they add nothing)."""
    k, nout = q["w_i8"].shape
    kp, npd = -(-k // n) * n, -(-nout // n) * n
    w = _pad(q["w_i8"], kp, npd)
    pad_cols = npd - nout

    def padv(v):
        return np.concatenate([v, np.repeat(v[:1], pad_cols)]) if pad_cols else v
    out = []
    for lo in range(0, q["x_i8"].shape[0], m):
        out.append({"x_i8": _pad(q["x_i8"][lo:lo + m], cols=kp), "w_i8": w,
                    "scale_bf16": padv(q["scale_bf16"]), "m0": padv(q["m0"]), "shift": padv(q["shift"]),
                    "row_scale_bf16": q["row_scale_bf16"][lo:lo + m], "zp": q["zp"], "nout": nout})
    return out


def random_like(M: int, K: int, Nout: int, std_x: float, std_w: float, seed: int) -> dict:
    """Gaussian x (M, K) and w (K, Nout) with the given standard deviations (for layers without dumped data)."""
    rng = np.random.default_rng(seed)
    return {"x": rng.normal(0, std_x, (M, K)).astype(np.float32), "w": rng.normal(0, std_w, (K, Nout)).astype(np.float32)}


# layers of other models for the power runs, (M, K, Nout): pi0.5 Gemma-2B MLP, GR00T Eagle q_proj (one tile each)
OTHER_SHAPES = {"pi05_mlp_up": (64, 2048, 256), "groot_q_proj": (64, 2048, 256)}


def main(n: int = 16, m: int = 64):
    out = {}
    for p in sorted(STIM.glob("smolvla_*.npz")):
        q = quantize_layer(p)
        for i, t in enumerate(tiles(q, n, m)[:2]):           # two tiles per layer are enough for activity
            for key in ("x_i8", "w_i8", "scale_bf16", "row_scale_bf16"):
                out[f"{p.stem}_{i}_{key}"] = t[key]
    d = np.load(next(iter(sorted(STIM.glob("smolvla_*.npz"))))) if list(STIM.glob("smolvla_*.npz")) else None
    std_x = float(d["x"].std()) if d is not None else 1.0
    std_w = float(d["w"].std()) if d is not None else 0.02
    for j, (name, (M, K, Nout)) in enumerate(OTHER_SHAPES.items()):
        r = random_like(M, K, Nout, std_x, std_w, seed=j)
        t = tiles(quantize_arrays(r["x"], r["w"]), n, m)[0]
        for key in ("x_i8", "w_i8", "scale_bf16", "row_scale_bf16"):
            out[f"{name}_0_{key}"] = t[key]
    rng = np.random.default_rng(99)
    out["uniform_0_x_i8"] = rng.integers(-128, 128, (m, 4 * n), dtype=np.int8)
    out["uniform_0_w_i8"] = rng.integers(-128, 128, (4 * n, 4 * n), dtype=np.int8)
    STIM.mkdir(parents=True, exist_ok=True)
    np.savez(STIM / f"tiles_n{n}.npz", **out)
    print("wrote", STIM / f"tiles_n{n}.npz", len(out), "arrays")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--m", type=int, default=64)
    a = ap.parse_args()
    main(a.n, a.m)
