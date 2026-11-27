"""Quantization pass (part 3a): number format of every buffer of a stage and the conversion ops a scheme needs.

Runs on the raw op list of a stage (kernels.load_ops), before kernels.group. Recorded buffer bytes stay the fp32
size (elements x 4), also for inserted buffers; the real format of each buffer is in the returned `fmts`.

Rules (spec 2026-11-27-part3-quantization-design.md, "The data path to model"):
  - uniform schemes: ops unchanged, every buffer in the one format;
  - a GEMM (mm, addmm, convolution, bmm) whose second operand is a weight `W*` multiplies in the scheme's
    activation format, any other GEMM (bmm, activation x activation mm) and the fused attention op in the scheme's
    attention format; the weight operand is stored in `scheme.weights`, the bias in int32 for an int8 GEMM (added
    into the accumulator) and in bf16 otherwise;
  - an int8 GEMM writes its int32 accumulator `<out>.acc`, then one `rescale` (`rescale_dyn` with dynamic scales;
    `epilogue=True` when the rescale unit sits at the array output) writes `<out>` in int8 if every consumer wants
    int8, else in bf16; a bf16 GEMM writes bf16 directly; the fused attention op writes bf16;
  - vector and reduction ops read and write bf16; a copy writes its first input's format (other inputs are
    converted to it) and inserts nothing for its first input; a consumer reached through copies counts as a
    consumer of the copied buffer;
  - a stage input (or any buffer not produced in the stage and not a GEMM weight / bias) is stored in int8 if every
    consumer wants int8, else bf16;
  - a consumer that wants a format other than the stored one reads a converted buffer, made once per buffer and
    format just before its first such consumer: `quantize` -> `<b>.q` (int8; with dynamic scales after an `amax`
    reduction -> `<b>.amax`), `dequantize` -> `<b>.dq` (bf16);
  - with `boundary` set, stage outputs (and with raw_inputs False stage inputs) are stored in that format (the
    format the stages hand to each other: KV caches, the System-2 -> System-1 interface).
"""
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p2_dse"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kernels import Op  # noqa: E402
from formats import Scheme  # noqa: E402

STATS_BYTES = 8         # the amax output: a scale, sized like the softmax statistics in kernels.expand


def _roles(o):
    """(activation operand, second operand, bias) of a GEMM op; bias None if absent."""
    n = [b for b, _ in o.ins]
    if o.base in ("addmm", "baddbmm"):
        return n[1], n[2], n[0]
    if o.base == "convolution":
        return n[0], n[1], n[2] if len(n) > 2 else None
    return n[0], n[1], None


def _mac(o, s):
    """Multiply format of a GEMM or attention op."""
    if o.kind == "attention":
        return s.attention
    return s.acts if _roles(o)[1].startswith("W") else s.attention


def _wants(o, s):
    """Buffer -> format the op reads it in; the weight and bias of a weight GEMM are left out (fixed formats);
    None for a copy (reads what is stored)."""
    if o.kind == "copy":
        return None
    if o.kind == "gemm":
        a, w, bias = _roles(o)
        mac = _mac(o, s)
        if w.startswith("W"):
            return {a: mac}
        return {a: mac, w: mac}
    if o.kind == "attention":
        return {x: (s.attention if i < 3 else "bf16") for i, (x, _) in enumerate(o.ins)}
    return {x: "bf16" for x, _ in o.ins}


def quantize_stage(ops: list, outputs: list, scheme: Scheme, boundary: str | None = None,
                   raw_inputs: bool = True) -> tuple:
    """Rewritten op list and fmts (buffer name -> format) of one stage under `scheme`.

    boundary (non-uniform schemes): every stage output is stored in this format; a producer writing another format
    writes `<y>.pre` (a GEMM's rescale writes `<y>` directly) and a quantize / dequantize writes `<y>`; later ops of
    the stage read `<y>.pre` (or a conversion of it). With raw_inputs False, every stage input `I*` is stored in
    `boundary` too; with raw_inputs True stage inputs follow the consumer rule."""
    if scheme.uniform:
        return ops, {x: scheme.uniform for o in ops for x, _ in o.ins + o.outs}
    s = scheme
    size, consumers, produced = {}, {}, set()
    fixed = {}                                  # GEMM weights and biases
    for i, o in enumerate(ops):
        for x, n in o.ins + o.outs:
            size[x] = max(size.get(x, 0), n)
        for x, _ in o.ins:
            consumers.setdefault(x, []).append(i)
        produced.update(x for x, _ in o.outs)
        if o.kind == "gemm":
            _, w, bias = _roles(o)
            if w.startswith("W"):
                fixed[w] = s.weights
                if bias is not None and bias.startswith("W"):
                    fixed[bias] = "int32" if _mac(o, s) == "int8" else "bf16"

    memo = {}

    def demand(x):
        """Formats the consumers of x want (through copies)."""
        if x not in memo:
            memo[x] = set()
            d = set()
            for i in consumers.get(x, []):
                o = ops[i]
                w = _wants(o, s)
                if w is None:
                    d |= demand(o.outs[0][0])
                elif x in w:
                    d.add(w[x])
            memo[x] = d
        return memo[x]

    def choose(x):
        d = demand(x)
        return "int8" if d == {"int8"} else "bf16"

    fmt, conv, out = dict(fixed), {}, []
    dyn = s.scales == "dynamic"
    stage_out = set(outputs) if boundary else set()
    alias = {}                                  # stage output -> the internal buffer its producer now writes

    def convert(x, target, idx, name=None):
        if (x, target) in conv:
            return conv[(x, target)]
        n = size[x]
        src = fmt[x]
        if target == "int8" and src == "bf16":
            name = name or f"{x}.q"
            ins = [(x, n)]
            if dyn:
                am = f"{x}.amax"
                out.append(Op(idx, "amax", "reduction", n // 4, [(x, n)], [(am, STATS_BYTES)]))
                fmt[am] = "fp32"
                ins.append((am, STATS_BYTES))
            out.append(Op(idx, "quantize", "vector", n // 4, ins, [(name, n)]))
        elif target == "bf16" and src in ("int8", "int4"):
            name = name or f"{x}.dq"
            out.append(Op(idx, "dequantize", "vector", n // 4, [(x, n)], [(name, n)]))
        else:
            raise ValueError(f"no conversion {src} -> {target} for {x}")
        size[name] = n
        fmt[name] = target
        conv[(x, target)] = name
        return name

    for o in ops:
        if alias:
            o = replace(o, ins=[(alias.get(x, x), n) for x, n in o.ins])
        for x, _ in o.ins:
            if x not in fmt and x not in produced:
                fmt[x] = boundary if (boundary and not raw_inputs and x.startswith("I")) else choose(x)
        w = _wants(o, s)
        if w is None:
            target = fmt[o.ins[0][0]]
            w = {x: target for x, _ in o.ins[1:]}
        ins = [(convert(x, w[x], o.idx) if x in w and fmt[x] != w[x] else x, n) for x, n in o.ins]
        new = o if ins == o.ins else replace(o, ins=ins)
        if o.kind == "gemm" and _mac(o, s) == "int8":
            y, n = o.outs[0]
            acc = f"{y}.acc"
            out.append(replace(new, outs=[(acc, n)]))
            out.append(Op(o.idx, "rescale_dyn" if dyn else "rescale", "vector", n // 4, [(acc, n)], [(y, n)],
                          epilogue=s.rescale_unit))
            fmt[acc] = "int32"
            fmt[y] = boundary if y in stage_out else choose(y)
            continue
        made = fmt[o.ins[0][0]] if o.kind == "copy" else "bf16"
        late = [y for y, _ in o.outs if y in stage_out and made != boundary]
        if late:                                # the producer writes <y>.pre, a conversion writes the output <y>
            new = replace(new, outs=[(f"{y}.pre" if y in late else y, n) for y, n in new.outs])
        out.append(new)
        for y, _ in new.outs:
            fmt[y] = made
        for y in late:
            alias[y] = f"{y}.pre"
            size[alias[y]] = size[y]
            convert(alias[y], boundary, o.idx, name=y)

    bufs = {x for o in out for x, _ in o.ins + o.outs}
    return out, {x: fmt[x] for x in bufs}
