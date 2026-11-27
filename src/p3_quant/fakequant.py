"""Fake quantization (part 3a): a module whose W8A8 conversions run as fp32 ops, so that PyTorchSim (fp32 only here)
times the conversion kernels and the cost model can be checked against it (src/p2_alignment/spot_layers.py,
layers with the suffix `:q=<scheme>`).

  wrap(module, scheme)   replaces every nn.Linear in place by FakeQuantLinear and returns a FakeQuant wrapper;
  attention(wrapped)     context: while active, F.scaled_dot_product_attention is the fake-quant attention when the
                         scheme quantizes attention (attn-int8), else left as it is. It is entered around both the
                         recording and the compile / launch, as record_common.sdpa_policy is (Dynamo resolves the
                         patched function at trace time);
  record(module, args)   record_ops.record plus a column `fq` naming the conversion each op belongs to ("quantize",
                         "rescale", or "").

The conversions (static scales, the only kind emulated; values are arbitrary, PyTorchSim times ops, not values):
  quantize    x -> clamp(round(x * (1/s)), -128, 127)          mul, round, clamp
  rescale     acc -> acc * m + z                                mul, add   (int32 accumulator -> bf16)
              m = s_x * s_w per output channel and z a per-channel offset (zero point) for a Linear; a constant
              scale and offset for an attention matmul (the offset is nonzero so that Inductor's no-op removal
              keeps the add)
  dequantize  not emitted: with local conversions every int8 value is produced by a quantize right before its
              GEMM consumer
A wrapped Linear quantizes its input, multiplies the integer-valued input by integer-valued weights (fp32
storage, quantized once at wrap time, per output channel) plus an integer bias, and rescales the result to bf16;
bf16 itself is not emulated (fp32 values). With attention in int8, the attention (decomposed into bmm, softmax,
bmm as record_common._math does) quantizes Q, K, V and the softmax output and rescales both matmul outputs.

Differences from the quantization pass (src/p3_quant/quantize.py), which stores each buffer in the format its
consumers want: the wrapper converts locally, so a GEMM output feeding only int8 GEMMs is rescaled to bf16 and
quantized again by its consumer instead of rescaled straight to int8 (no round / clamp in the rescale), a stage
input read only by GEMMs (the expert's time condition, the KV cache) is quantized at run time instead of stored in
int8, a tensor read by several Linears (q, k, v) is quantized once per Linear, and the KV cache is quantized after
the cat. tests/test_p3_fakequant.py lists what this changes in the conversion kernel count of one expert layer.

PyTorchSim lowers round to math.roundeven (PyTorchSimFrontend/mlir/mlir_ops.py), so round is used as is.
"""
import contextlib
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p2_dse"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_ops  # noqa: E402

ACT_SCALE = 0.05              # static per-tensor activation scale
PROB_SCALE = 1 / 127          # softmax output in [0, 1]
OFFSET = 0.5                  # attention-matmul rescale offset (zero point)
CONVERSIONS = {"quantize", "rescale", "rescale_dyn", "dequantize", "amax"}   # quantize.py op names


def _tag(kind, fn):
    """Run fn; when recording (record_ops.OpRecorder active, not compiling), mark the ops it recorded with kind."""
    if torch.compiler.is_compiling():
        return fn()
    from torch.utils._python_dispatch import _get_current_dispatch_mode
    mode = _get_current_dispatch_mode()
    n0 = len(mode.rows) if isinstance(mode, record_ops.OpRecorder) else None
    out = fn()
    if n0 is not None:
        for r in mode.rows[n0:]:
            r["fq"] = kind
    return out


def quantize(x, scale=ACT_SCALE):
    return _tag("quantize", lambda: torch.clamp(torch.round(x * (1 / scale)), -128, 127))


def rescale(acc, m, z):
    return _tag("rescale", lambda: acc * m + z)


class FakeQuantLinear(nn.Module):
    """nn.Linear as an int8 GEMM: quantize the input, integer weights per output channel, rescale to bf16."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        with torch.no_grad():
            w = lin.weight
            s_w = (w.abs().amax(dim=1) / 127).clamp(min=1e-8)
            self.weight = nn.Parameter(torch.clamp(torch.round(w / s_w[:, None]), -128, 127), requires_grad=False)
            self.bias = None if lin.bias is None else nn.Parameter(torch.round(lin.bias / (ACT_SCALE * s_w)),
                                                                   requires_grad=False)
            self.register_buffer("m", ACT_SCALE * s_w)
            # z stays a buffer (a graph input, value unknown to Inductor): a constant 0 would be removed by
            # Inductor's no-op pass and the rescale's add would disappear from the PyTorchSim run
            self.register_buffer("z", torch.zeros_like(s_w))

    def forward(self, x):
        return rescale(F.linear(quantize(x), self.weight, self.bias), self.m, self.z)


class FakeQuant(nn.Module):
    """The wrapped module; `scheme` tells attention() whether the attention matmuls are int8."""

    def __init__(self, body, scheme):
        super().__init__()
        self.body, self.scheme = body, scheme

    def forward(self, *args):
        return self.body(*args)


def wrap(module: nn.Module, scheme) -> nn.Module:
    """Replace every nn.Linear of module (in place: the part-2b layers' forwards are closures over their own
    submodules) by FakeQuantLinear; return a FakeQuant wrapper. Only W8A8 static schemes have conversion ops."""
    if scheme.uniform or scheme.acts != "int8" or scheme.scales != "static":
        raise ValueError(f"fake quantization emulates W8A8 static schemes only, not {scheme.name}")
    for parent in list(module.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                setattr(parent, name, FakeQuantLinear(child))
    return FakeQuant(module, scheme)


def _attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """record_common._math with int8 matmuls: quantize Q, K, V before the GQA expand, rescale QK^T to bf16 before
    the softmax scale and the mask, quantize the probabilities, rescale PV."""
    if is_causal or (attn_mask is not None and attn_mask.dtype == torch.bool):
        raise NotImplementedError("fake-quant attention takes an additive float mask or none")
    B, H, L, E = q.shape
    Hk, S = k.shape[-3], k.shape[-2]
    q, k, v = quantize(q), quantize(k), quantize(v)
    if Hk != H:
        r = H // Hk
        k = k.unsqueeze(2).expand(B, Hk, r, S, E).reshape(B, H, S, E)
        v = v.unsqueeze(2).expand(B, Hk, r, S, v.shape[-1]).reshape(B, H, S, v.shape[-1])
    s = rescale(torch.matmul(q, k.transpose(-1, -2)), ACT_SCALE * ACT_SCALE, OFFSET) * (scale or E ** -0.5)
    if attn_mask is not None:
        s = s + attn_mask
    p = quantize(torch.softmax(s, dim=-1), PROB_SCALE)
    return rescale(torch.matmul(p, v), PROB_SCALE * ACT_SCALE, OFFSET)


@contextlib.contextmanager
def attention(wrapped):
    """While active, F.scaled_dot_product_attention is the fake-quant attention if wrapped's scheme quantizes
    attention; nest it inside record_common.sdpa_policy (it restores the function it found)."""
    if not (isinstance(wrapped, FakeQuant) and wrapped.scheme.attention == "int8"):
        yield
        return
    prev = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = _attention
    torch.nn.functional.scaled_dot_product_attention = _attention
    try:
        yield
    finally:
        F.scaled_dot_product_attention = prev
        torch.nn.functional.scaled_dot_product_attention = prev


def record(module, args, device=None):
    """record_ops.record with the column `fq` on every row."""
    rows, outs = record_ops.record(module, args, device)
    for r in rows:
        r.setdefault("fq", "")
    return rows, outs


def to_ops(rows):
    """kernels.Op list of recorded rows (kernels.load_ops without the CSV)."""
    import kernels as KM
    ops = []
    for r in rows:
        dims = {k: int(r[k]) for k in ("M", "N", "K", "batch", "B", "H", "L", "S", "E") if str(r[k]) != ""}
        ins = KM._bufs(r["ins"]) if isinstance(r["ins"], str) else r["ins"]
        outs = KM._bufs(r["outs"]) if isinstance(r["outs"], str) else r["outs"]
        ops.append(KM.Op(int(r["idx"]), r["op"], r["kind"], int(r["numel"]), ins, outs, dims))
    return ops


def is_conversion_kernel(kernel, tagged=None, kinds=None):
    """A kernel holding a conversion op: a quantize.py op (tagged None) or an op whose idx is in tagged (a fake-quant
    graph; tagged maps idx -> conversion kind, or is a set of idx; kinds restricts the kinds counted)."""
    if tagged is None:
        return any(o.base in CONVERSIONS for o in kernel.ops)
    if kinds is None:
        return any(o.idx in tagged for o in kernel.ops)
    return any(o.idx in tagged and tagged[o.idx] in kinds for o in kernel.ops)
