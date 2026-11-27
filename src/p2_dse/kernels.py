"""Group recorded ops (src/common/record_ops.py) into NPU kernels with their DRAM traffic (standard library).

Fusion rules, read off PyTorchSim's kernel lists (part-1 replays, inst_kernels.csv), which Inductor produces:
  - every GEMM (mm, addmm, conv), batched matmul (bmm) and fused attention (SDPA) is its own kernel, without
    epilogue fusion (the GELU after the vision fc1 is a separate kernel);
  - copies (cat, clone, ...) are their own kernels;
  - consecutive elementwise and reduction ops between those fuse into one vector kernel, except that an op that
    consumes a reduction computed in the current kernel starts a new one (the reduction must finish first); the
    new kernel recomputes the previous kernel's elementwise ops from their inputs instead of reading their results
    (Inductor's add_var_mean -> add_..._var_mean_sub, amax_add_mul -> sum_add_sub_mul_exp -> add_sub_mul_div_exp);
  - LayerNorm runs as two passes (statistics, normalise) and softmax as three (max, exp-sum, normalise), each
    reading its input again, as PyTorchSim's var_mean / normalise and amax / exp-sum / div kernels do.
A kernel reads every buffer it uses that it does not produce (once). A buffer is written by the last kernel that
produces it before each kernel that reads it, and by its last producer if it is a stage output; buffers living
inside one kernel never reach DRAM. GEMMs and attention get
their tiled traffic (re-reads) in cost_model.py instead.

Kernel classes match parse_e2e.py's kernel_class, so model and simulation can be compared class by class.
"""
import csv
import json
from dataclasses import dataclass, field

GEMM_CLS = "GEMM (linear layers)"
FLASH_CLS = "attention (fused flash)"
BMM_CLS = "attention matmul (QK^T, PV)"
SOFTMAX_CLS = "attention softmax"
VECTOR_CLS = "other vector (norms, RoPE, act., copies)"
CLASSES = [GEMM_CLS, FLASH_CLS, BMM_CLS, SOFTMAX_CLS, VECTOR_CLS]

# lane-ops per element (elementwise, transcendental) of the ops Inductor decomposes: GELU (tanh form) is ~8
# multiply/adds and a tanh, LayerNorm statistics a sum and a sum of squares, its apply sub/mul/mul/add, softmax
# max / sub-exp-sum / sub-exp-div. Any other op is one elementwise lane-op, or one transcendental for these:
TRANSCENDENTAL = {"exp", "tanh", "sigmoid", "rsqrt", "sqrt", "div", "pow", "erf", "log", "sin", "cos", "reciprocal"}
LANE_OPS = {"gelu": (8, 1), "silu": (1, 1), "layer_norm_stats": (2, 0), "layer_norm_apply": (4, 0),
            "softmax_max": (1, 0), "softmax_expsum": (1, 1), "softmax_norm": (1, 2),
            # part 3a conversion ops (src/p3_quant/quantize.py): bf16 -> int8, int32 -> int8/bf16 (one more multiply
            # with dynamic scales), int8 -> bf16, and the per-tensor maximum before a dynamic quantize
            "quantize": (3, 0), "rescale": (5, 0), "rescale_dyn": (6, 0), "dequantize": (2, 0), "amax": (1, 0)}


@dataclass
class Op:
    idx: int
    op: str
    kind: str
    numel: int
    ins: list
    outs: list
    dims: dict = field(default_factory=dict)
    softmax: bool = False
    epilogue: bool = False          # part 3a: a rescale run by the unit at the array output (fused into the GEMM)

    @property
    def base(self):
        return self.op.split(".")[0]


@dataclass
class Kernel:
    kind: str                       # gemm | bmm | attention | copy | vector
    cls: str
    ops: list
    read_bytes: int = 0
    write_bytes: int = 0
    elem: int = 0                   # elementwise lane-ops
    trans: int = 0                  # transcendental lane-ops
    reads: dict = field(default_factory=dict)       # buffer -> bytes read from DRAM (vector / copy kernels)
    writes: dict = field(default_factory=dict)      # buffer -> bytes written to DRAM
    outputs: frozenset = frozenset()                # the stage's output buffers (compulsory writes)
    fmts: dict = field(default_factory=dict)        # part 3a: buffer -> number format (empty: hw.elem_bytes)

    @property
    def dims(self):
        return self.ops[0].dims


def _bufs(s):
    out = []
    for item in filter(None, s.split(";")):
        b, n = item.rsplit(":", 1)
        out.append((b, int(n)))
    return out


def load_ops(path):
    ops = []
    with open(path) as f:
        for r in csv.DictReader(f):
            dims = {k: int(r[k]) for k in ("M", "N", "K", "batch", "B", "H", "L", "S", "E") if r[k]}
            ops.append(Op(int(r["idx"]), r["op"], r["kind"], int(r["numel"]), _bufs(r["ins"]), _bufs(r["outs"]),
                          dims))
    return ops


def expand(ops):
    """Split LayerNorm into 2 passes and softmax into 3, as PyTorchSim runs them."""
    out = []
    for o in ops:
        if o.base == "native_layer_norm":
            x = o.ins[0]
            stats = (f"{o.outs[0][0]}.stats", 8)
            out.append(Op(o.idx, "layer_norm_stats", "reduction", o.numel, [x], [stats]))
            out.append(Op(o.idx, "layer_norm_apply", "vector", o.numel, o.ins + [stats], [o.outs[0]]))
        elif o.base in ("_softmax", "_safe_softmax", "softmax"):
            x, y = o.ins[0], o.outs[0]
            mx, sm = (f"{y[0]}.max", 8), (f"{y[0]}.sum", 8)
            out.append(Op(o.idx, "softmax_max", "reduction", o.numel, [x], [mx], softmax=True))
            out.append(Op(o.idx, "softmax_expsum", "reduction", o.numel, [x, mx], [sm], softmax=True))
            out.append(Op(o.idx, "softmax_norm", "vector", o.numel, [x, mx, sm], [y], softmax=True))
        else:
            out.append(o)
    return out


def _fmt(b, fmts):
    """Format of a buffer; the statistics buffers `expand` adds (`<y>.stats`, `.max`, `.sum`) take their output's."""
    while b not in fmts and "." in b:
        b = b.rsplit(".", 1)[0]
    return fmts.get(b, "fp32")


def group(ops, stage_outputs=(), fmts=None):
    """Kernels of one stage, in program order, with vector-kernel traffic.

    fmts (part 3a, src/p3_quant/quantize.py): buffer -> number format, stored on each kernel for its buffers. An op
    with `epilogue` set (a rescale at the array output) joins the GEMM / bmm kernel it follows."""
    kernels, cur, cur_reductions = [], [], set()

    def close():
        if cur:
            soft = any(o.softmax for o in cur)
            kernels.append(Kernel("vector", SOFTMAX_CLS if soft else VECTOR_CLS, list(cur)))
            cur.clear()
            cur_reductions.clear()

    for o in expand(ops):
        if o.epilogue and not cur and kernels and kernels[-1].kind in ("gemm", "bmm"):
            kernels[-1].ops.append(o)
            continue
        if o.kind in ("gemm", "attention", "copy"):
            close()
            if o.kind == "gemm":
                kind, cls = ("bmm", BMM_CLS) if o.dims.get("batch", 1) > 1 else ("gemm", GEMM_CLS)
            elif o.kind == "attention":
                kind, cls = "attention", FLASH_CLS
            else:
                kind, cls = "copy", VECTOR_CLS
            kernels.append(Kernel(kind, cls, [o]))
            continue
        if any(b in cur_reductions for b, _ in o.ins):
            recompute = [x for x in cur if x.kind != "reduction"]
            close()
            cur.extend(recompute)
        cur.append(o)
        if o.kind == "reduction":
            cur_reductions.update(b for b, _ in o.outs)
    close()

    producers, size = {}, {}
    for i, k in enumerate(kernels):
        for o in k.ops:
            for b, n in o.outs:
                producers.setdefault(b, []).append(i)
                size[b] = max(size.get(b, 0), n)
    writes = [dict() for _ in kernels]

    def mark_write(b, before):
        p = [i for i in producers.get(b, []) if i < before]
        if p:
            writes[p[-1]][b] = size[b]

    for i, k in enumerate(kernels):
        produced = {b for o in k.ops for b, _ in o.outs}
        reads = {}
        for o in k.ops:
            for b, n in o.ins:
                if b not in produced:
                    reads[b] = max(reads.get(b, 0), n)
                    mark_write(b, i)
        k.read_bytes = sum(reads.values())
        k.reads = reads
    for b in stage_outputs:
        mark_write(b, len(kernels))
    for k, w in zip(kernels, writes):
        k.write_bytes = sum(w.values())
        k.writes = w
        k.outputs = frozenset(stage_outputs)
        if fmts is not None:
            k.fmts = {b: _fmt(b, fmts) for o in k.ops for b, _ in o.ins + o.outs}
        for o in k.ops:
            e, t = LANE_OPS.get(o.base, (0, 1) if o.base in TRANSCENDENTAL else (1, 0))
            k.elem += e * o.numel
            k.trans += t * o.numel
    return kernels


def load_stage(ops_csv, stages_json, stage):
    meta = json.load(open(stages_json))[stage]
    return group(load_ops(ops_csv), meta["outputs"]), meta["multiplier"]
