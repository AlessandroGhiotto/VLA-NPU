"""Shared helpers for recording VLA stages on meta tensors (host venv external/venv-p2: torch 2.9 CPU,
transformers 4.57.3, diffusers 0.35.1).

Attention follows PyTorchSim's compiler, as in part 1: an attention call without a mask becomes one fused
flash-attention op (PyTorchSim's SDPA template); an attention call with a mask (causal, padding, image/text split)
is decomposed into QK^T bmm + softmax + PV bmm, which is what Inductor gives PyTorchSim. Grouped-query attention
on the fused path folds the query heads that share a key/value head into the query length (same FLOPs, K/V read
once per KV head), so no K/V copy is invented.
"""
import contextlib
import csv
import json
import math

import torch
import torch.nn.functional as F

_SDPA = F.scaled_dot_product_attention


_FUSED = [True]


_FOLD = [False]


def _math(q, k, v, attn_mask=None, scale=None):
    """Explicit QK^T, softmax, PV (part 1's smolvla_phases.attention form, which PyTorchSim compiles).

    With the prescale option (sdpa_policy(fused=False, fold=True)) Q is scaled before QK^T instead of the scores:
    Inductor otherwise moves the scale onto the expanded, transposed K, a copy that PyTorchSim stores element by
    element. (Folding the query heads onto the K/V heads, as the fused path does, hits a view PyTorchSim's code
    generator does not support.)"""
    B, H, L, E = q.shape
    Hk, S = k.shape[-3], k.shape[-2]
    if _FOLD[0]:
        q, scale = q * (scale or E ** -0.5), 1.0
    if Hk != H:
        r = H // Hk
        k = k.unsqueeze(2).expand(B, Hk, r, S, E).reshape(B, H, S, E)
        v = v.unsqueeze(2).expand(B, Hk, r, S, v.shape[-1]).reshape(B, H, S, v.shape[-1])
    s = torch.matmul(q, k.transpose(-1, -2)) * (scale or E ** -0.5)
    if attn_mask is not None:
        s = s + attn_mask
    return torch.matmul(torch.softmax(s, dim=-1), v)


def _sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    if not _FUSED[0] and not is_causal and (attn_mask is None or attn_mask.dtype != torch.bool):
        return _math(q, k, v, attn_mask, scale)
    if attn_mask is not None or is_causal:
        if k.shape[-3] != q.shape[-3]:
            enable_gqa = True
        return _SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale,
                     enable_gqa=enable_gqa)
    B, H, L, E = q.shape
    Hk = k.shape[-3]
    if q.device.type == "meta":                         # meta has no fused kernel: call the CPU flash op directly
        fused = lambda a, b, c: torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(a, b, c, scale=scale)[0]  # noqa: E731
    else:                                               # CPU / NPU: the backend's fused kernel (npu_context on NPU)
        fused = lambda a, b, c: _SDPA(a, b, c, scale=scale)  # noqa: E731
    if Hk != H:                                         # (B, H, L, E) -> (B, Hk, (H/Hk) L, E)
        r = H // Hk
        out = fused(q.reshape(B, Hk, r * L, E), k, v)
        return out.reshape(B, H, L, v.shape[-1])
    return fused(q, k, v)


@contextlib.contextmanager
def sdpa_policy(fused=True, fold=False):
    """Route F.scaled_dot_product_attention as described in the module docstring. fused=False decomposes every
    attention explicitly (PyTorchSim spot checks: its flash template rejects head_dim 48, and some GQA views);
    fold=True then keeps the GQA query fold of the fused path (_math)."""
    _FUSED[0] = fused
    _FOLD[0] = fold
    F.scaled_dot_product_attention = _sdpa
    torch.nn.functional.scaled_dot_product_attention = _sdpa
    try:
        yield
    finally:
        _FUSED[0] = True
        _FOLD[0] = False
        F.scaled_dot_product_attention = _SDPA
        torch.nn.functional.scaled_dot_product_attention = _SDPA


def meta(*shape, dtype=torch.float32):
    return torch.empty(*shape, device="meta", dtype=dtype)


def n_params(module):
    return sum(p.numel() for p in module.parameters())


def write_stage(out_dir, stage, rows):
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"ops_{stage}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    """GEMM / attention GFLOP of a recorded stage (2 FLOPs per MAC)."""
    fl = 0
    for r in rows:
        if r["kind"] == "gemm":
            fl += 2 * r["M"] * r["N"] * r["K"] * (r["batch"] or 1)
        elif r["kind"] == "attention":
            fl += 4 * r["B"] * r["H"] * r["L"] * r["S"] * r["E"]
    return fl / 1e9


def write_meta(out_dir, meta):
    (out_dir / "stages.json").write_text(json.dumps(meta, indent=1) + "\n")


def ceil_div(a, b):
    return math.ceil(a / b)
