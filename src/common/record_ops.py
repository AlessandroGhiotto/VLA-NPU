"""Record every aten op of a module call with its data flow, for the analytical cost model (needs torch).

Runs the module under a TorchDispatchMode (CPU or meta tensors, no NPU) and returns one row per non-view op:
  op        aten name (packet.overload)
  kind      gemm | attention | copy | reduction | vector
  gemm      M, N, K, batch for mm / addmm / bmm / baddbmm / convolution (as im2col)
  attention B, H, L, S, E for scaled-dot-product attention (one fused op)
  numel     elements the op computes: output elements, or the largest input for reductions
  ins/outs  "buffer:bytes;..." for every tensor read / written
Buffers are storages, so views (reshape, transpose, expand, slice, ...) alias their base and cost nothing. Parameters
and module buffers are external buffers "W<i>", the call's inputs "I<i>", everything produced inside "B<i>"; an
in-place op writes a new version of its buffer. Bytes are the elements the argument actually covers (stride-0
broadcast dims counted once) times the element size.

src/p2_dse/kernels.py groups these rows into NPU kernels; src/p2_workloads/record_smolvla.py records SmolVLA.
"""
import math

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

aten = torch.ops.aten
GEMM = {aten.mm.default, aten.addmm.default, aten.bmm.default, aten.baddbmm.default, aten.convolution.default}
ATTENTION = {aten._scaled_dot_product_flash_attention_for_cpu.default, aten._scaled_dot_product_attention_math.default,
             aten._scaled_dot_product_efficient_attention.default, aten._scaled_dot_product_flash_attention.default}
COPY = {"clone", "cat", "copy", "copy_", "stack", "index_select", "embedding", "_to_copy", "gather", "index",
        "constant_pad_nd", "repeat", "where_copy"}
REDUCTION = {"mean", "var_mean", "var", "amax", "amin", "sum", "max", "min", "std", "norm", "linalg_vector_norm",
             "_softmax", "_safe_softmax", "_log_softmax", "logsumexp", "argmax", "cumsum"}
FREE = {"detach", "lift_fresh", "_local_scalar_dense", "empty", "empty_like", "empty_strided", "zeros", "ones",
        "full", "scalar_tensor", "arange", "new_empty", "new_zeros", "new_ones", "full_like", "zeros_like",
        "ones_like", "alias", "_unsafe_view", "view", "set_", "resize_", "is_nonzero", "item", "sym_size"}


def gemm_dims(func, args, out):
    if func is aten.mm.default:
        return args[0].shape[0], args[1].shape[1], args[0].shape[1], 1
    if func is aten.addmm.default:
        return args[1].shape[0], args[2].shape[1], args[1].shape[1], 1
    if func is aten.bmm.default:
        return args[0].shape[1], args[1].shape[2], args[0].shape[2], args[0].shape[0]
    if func is aten.baddbmm.default:
        return args[1].shape[1], args[2].shape[2], args[1].shape[2], args[1].shape[0]
    w = args[1]                                                    # convolution as im2col GEMM
    k = w.shape[1] * math.prod(w.shape[2:])
    return out.shape[0] * math.prod(out.shape[2:]), w.shape[0] // args[8], k, args[8]


def covered_bytes(t):
    """Bytes of the elements a (possibly broadcast) view actually covers."""
    n = math.prod(s for s, st in zip(t.shape, t.stride()) if st != 0) if t.dim() else 1
    return n * t.element_size()


class OpRecorder(TorchDispatchMode):
    def __init__(self, module, inputs, device=None):
        super().__init__()
        self.device = device
        self.rows, self.buf, self.keep = [], {}, []
        for i, (_, p) in enumerate(list(module.named_parameters()) + list(module.named_buffers())):
            self.buf.setdefault(self.key(p), f"W{i}")
        for i, t in enumerate(x for x in tree_flatten(inputs)[0] if isinstance(x, torch.Tensor)):
            self.buf.setdefault(self.key(t), f"I{i}")
        self.n_new = 0

    @staticmethod
    def key(t):
        return t.untyped_storage()._cdata

    def name(self, t):
        k = self.key(t)
        if k not in self.buf:                                      # created outside any recorded op
            self.buf[k] = f"C{len(self.buf)}"
        return self.buf[k]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        ins = [x for x in tree_flatten((args, kwargs))[0] if isinstance(x, torch.Tensor)]
        in_keys = {self.key(t) for t in ins}
        in_desc = [(self.name(t), covered_bytes(t)) for t in ins]
        out = func(*args, **kwargs)
        outs = [x for x in tree_flatten(out)[0] if isinstance(x, torch.Tensor)]
        base = func.overloadpacket.__name__
        if self.device and not any(t.device.type == self.device for t in outs):
            return out                                             # host-side bookkeeping (e.g. lengths.tolist())
        if func.is_view or base in FREE:
            for t in outs:                                         # views alias; creations become new buffers
                if self.key(t) not in in_keys:
                    self.new_buffer(t)
            return out
        out_desc = []
        for t in outs:
            self.keep.append(t)                                    # keep storages alive: no address reuse
            out_desc.append((self.new_buffer(t), covered_bytes(t)))
        row = {"idx": len(self.rows), "op": f"{base}.{func._overloadname}", "kind": self.kind(func, base),
               "M": "", "N": "", "K": "", "batch": "", "B": "", "H": "", "L": "", "S": "", "E": "",
               "numel": max([t.numel() for t in outs] + [0]),
               "ins": ";".join(f"{b}:{n}" for b, n in in_desc), "outs": ";".join(f"{b}:{n}" for b, n in out_desc)}
        if row["kind"] == "gemm":
            row["M"], row["N"], row["K"], row["batch"] = gemm_dims(func, args, outs[0])
        elif row["kind"] == "attention":
            q, k = args[0], args[1]                                # (B, H, L, E), (B, H, S, E)
            row["B"], row["H"], row["L"], row["E"] = q.shape
            row["S"] = k.shape[2]
        elif row["kind"] == "reduction":
            row["numel"] = max(t.numel() for t in ins)
        self.rows.append(row)
        return out

    def new_buffer(self, t):
        self.n_new += 1
        self.buf[self.key(t)] = f"B{self.n_new}"
        return f"B{self.n_new}"

    @staticmethod
    def kind(func, base):
        if func in GEMM:
            return "gemm"
        if func in ATTENTION:
            return "attention"
        if base in COPY or base.rstrip("_") in COPY:
            return "copy"
        if base in REDUCTION:
            return "reduction"
        return "vector"


def record(module, inputs, device=None):
    """(rows, output buffer names) of module(*inputs). With device="meta", ops whose outputs are not on that
    device (host-side index arithmetic) are not recorded."""
    rec = OpRecorder(module, inputs, device)
    with torch.no_grad(), rec:
        out = module(*inputs)
    outs = [rec.name(t) for t in tree_flatten(out)[0] if isinstance(t, torch.Tensor)]
    return rec.rows, outs
