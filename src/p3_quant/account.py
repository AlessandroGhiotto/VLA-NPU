#!/usr/bin/env python3
"""Where the time and the bytes go under a quantization scheme (part 3a, host).

split_q is bounds.split (src/p2_dse/bounds.py) with one more share: `conversion`, the time of the conversion ops
the quantization pass inserted (quantize, dequantize, rescale, rescale_dyn, amax).
  conversion  vector time of conversion lane-ops (pro rata by lane-ops inside a mixed vector kernel), the DRAM time
              not hidden behind compute of a kernel made only of conversion ops, and the conversions inside the
              fused int8 flash kernel (ATTN_CONV_OPS lane-ops per score element of each tile pair). A rescale at the
              array output (Op.epilogue, inside a GEMM kernel) costs no time: the rescale unit hides it.
  array, weight_wait, vector, dram, fixed  as in bounds.py, without the conversion part.
The six shares sum to the stage cost of cost_model.stage_cost.

stage_account lists, per category, the lane-ops and DRAM bytes of one stage instance:
  GEMM operands          X, W, output, scale and bias bytes of GEMM / bmm kernels (lane-ops: 0)
  accumulator and rescale  rescale / rescale_dyn ops (the epilogue ones too) and the bytes of vector kernels
                         dominated by them, int32 round trips included
  quantize, dequantize   those ops (amax counts as quantize); the int8 flash kernel's per-pair conversions add their
                         lane-ops here (their bytes stay under attention)
  non-linear (bf16)      every other vector, reduction and copy kernel
  attention              fused attention kernels (bytes)
A vector kernel's lane-ops go to the category of each op; its bytes go to the category with most lane-ops if it
contains only conversion ops, else to non-linear.

  python3 src/p3_quant/account.py   -> results/p3_quant/bounds.csv, results/p3_quant/account.csv
"""
import csv
import os
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(REPO / "src" / "p2_dse"), str(REPO / "src" / "common")]
import cost_model as CM  # noqa: E402
import kernels as KM  # noqa: E402
import realtime as RT  # noqa: E402
import stages as ST  # noqa: E402
from formats import FORMAT_BYTES, SCHEMES  # noqa: E402

OUT = REPO / "results" / os.environ.get("QUANT_OUT", "p3_quant")
CONV = {"quantize": "quantize", "amax": "quantize", "dequantize": "dequantize",
        "rescale": "accumulator and rescale", "rescale_dyn": "accumulator and rescale"}
CATS = ["GEMM operands", "accumulator and rescale", "quantize", "dequantize", "non-linear (bf16)", "attention"]
PARTS = ("array", "weight_wait", "vector", "conversion", "dram", "fixed")


def elem_bytes(scheme_name):
    u = SCHEMES[scheme_name].uniform
    return FORMAT_BYTES[u] if u else 2


def part1_hw(scheme_name):
    """The part-1 edge NPU with the scheme's MAC format, min-traffic tiling and a vector unit as wide as the array."""
    return CM.Hardware(64, 64 << 10, 51.2, 1.0, elem_bytes(scheme_name), policy="min_traffic", vec_lanes=64)


def _lane_ops(o):
    e, t = KM.LANE_OPS.get(o.base, (0, 1) if o.base in KM.TRANSCENDENTAL else (1, 0))
    return (e + t) * o.numel


def _conv_ops(k):
    """Conversion lane-ops of a vector / reduction / copy kernel, and whether every op in it is a conversion."""
    ops = [o for o in k.ops if not o.epilogue]
    return sum(_lane_ops(o) for o in ops if o.base in CONV), bool(ops) and all(o.base in CONV for o in ops)


def split_q(key, system, hw, scheme_name):
    """{array, weight_wait, vector, conversion, dram, fixed} in ms for one inference of a system under a scheme."""
    prm = CM.load_params()
    free = CM.Hardware(**{**hw.__dict__, "preload_free": True})
    out = dict.fromkeys(PARTS, 0.0)
    systems = RT.stage_systems(key)
    for st, (ks, mult) in ST.stage_kernels_q(key, scheme_name).items():
        if systems[st] != system:
            continue
        for k in ks:
            c = CM.kernel_breakdown(k, hw, prm)
            wait = c["array"] - CM.kernel_cost(k, free, prm)["compute"] if k.kind in ("gemm", "bmm") else 0.0
            sh = {"array": c["array"] - wait, "weight_wait": wait, "vector": c["vector"], "conversion": 0.0,
                  "dram": c["exposed"], "fixed": c["lat"]}
            if k.kind == "attention" and k.fmts and k.fmts[k.ops[0].ins[0][0]] == "int8" \
                    and k.fmts[k.ops[0].outs[0][0]] != "int8":
                d, ln = k.dims, hw.lanes
                pairs = d["B"] * d["H"] * math.ceil(d["L"] / ln) * math.ceil(d["S"] / ln)
                conv = min(pairs * CM.ATTN_CONV_OPS * ln * ln / (hw.vec_lanes or ln), sh["vector"])
                sh["vector"] -= conv
                sh["conversion"] += conv
            elif k.kind in ("vector", "copy"):
                conv, only = _conv_ops(k)
                total = k.elem + k.trans
                if conv:
                    moved = sh["vector"] * min(conv / total, 1.0) if total else 0.0
                    sh["vector"] -= moved
                    sh["conversion"] += moved
                if only:
                    sh["conversion"] += sh["dram"]
                    sh["dram"] = 0.0
            for n in PARTS:
                out[n] += mult * sh[n] / (hw.freq_ghz * 1e6)
    return out


def _category(k, op=None):
    if k.kind in ("gemm", "bmm"):
        return "GEMM operands"
    if k.kind == "attention":
        return "attention"
    return CONV.get(op.base, "non-linear (bf16)") if op is not None else None


def stage_account(key, stage, scheme_name, hw):
    """Rows {category, lane_ops, dram_bytes} of one instance of a stage, summing to the stage's bytes."""
    prm = CM.load_params()
    ks, _ = ST.stage_kernels_q(key, scheme_name)[stage]
    acc = {c: {"lane_ops": 0.0, "dram_bytes": 0.0} for c in CATS}
    for k in ks:
        nbytes = CM.kernel_cost(k, hw, prm)["bytes"]
        if k.kind in ("gemm", "bmm"):
            acc["GEMM operands"]["dram_bytes"] += nbytes
            for o in k.ops:
                if o.epilogue:
                    acc["accumulator and rescale"]["lane_ops"] += _lane_ops(o)
            continue
        if k.kind == "attention":
            acc["attention"]["dram_bytes"] += nbytes
            if k.fmts and k.fmts[k.ops[0].ins[0][0]] == "int8" and k.fmts[k.ops[0].outs[0][0]] != "int8":
                d, ln = k.dims, hw.lanes
                pairs = d["B"] * d["H"] * math.ceil(d["L"] / ln) * math.ceil(d["S"] / ln)
                acc["dequantize"]["lane_ops"] += pairs * 2 * ln * ln
                acc["quantize"]["lane_ops"] += pairs * 3 * ln * ln
            continue
        by_cat = {}
        for o in k.ops:
            cat = _category(k, o)
            by_cat[cat] = by_cat.get(cat, 0) + _lane_ops(o)
            acc[cat]["lane_ops"] += _lane_ops(o)
        _, only = _conv_ops(k)
        main = max(by_cat, key=by_cat.get) if only else "non-linear (bf16)"
        acc[main]["dram_bytes"] += nbytes
    return [{"category": c, **acc[c]} for c in CATS]


def chosen():
    """(model key, point, system, scheme, Hardware) of the feasible one-NPU k = 1 designs, one scheme per NPU."""
    names = {m["name"]: k for k, m in RT.MODELS.items()}
    with (OUT / "designs.csv").open() as f:
        for r in csv.DictReader(f):
            if r["scheme_set"] != "all schemes, one per NPU" or r["design"] != "one NPU, k = 1" \
                    or r["feasible"] != "True":
                continue
            n, scheme, vm, mb, bw, pol = re.match(r"(\d+)x\d+ (.+) vec x(\d+) (\d+) MB ([\d.]+) GB/s (\w+)$",
                                                  r["s2_engine"]).groups()
            n = int(n)
            for system in ("S2", "S1"):
                s = r[f"{system.lower()}_scheme"]
                hw = CM.Hardware(n, int(mb) * 1024 * 1024 // n, float(bw), float(r[f"{system.lower()}_clock_ghz"]),
                                 elem_bytes(s), policy=pol, vec_lanes=n * int(vm))
                yield names[r["model"]], r["point"], system, s, hw


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    def add(key, setting, system, scheme, hw):
        t = split_q(key, system, hw, scheme)
        tot = sum(t.values())
        if tot <= 0:
            return
        rows.append({"model": RT.MODELS[key]["name"], "setting": setting, "system": system, "scheme": scheme,
                     "npu": f"{hw.lanes}x{hw.lanes} {hw.spad_per_lane * hw.lanes >> 20} MB {hw.bw_gbs:g} GB/s "
                            f"{hw.freq_ghz:g} GHz vec x{(hw.vec_lanes or hw.lanes) // hw.lanes}",
                     "ms": round(tot, 2), **{f"{n}_pct": round(100 * v / tot, 2) for n, v in t.items()}})

    for key in RT.MODELS:
        for scheme in SCHEMES:
            for system in ("S2", "S1"):
                add(key, "part-1 edge NPU, min-traffic tiling", system, scheme, part1_hw(scheme))
    for key, point, system, scheme, hw in chosen():
        add(key, f"chosen one NPU, k = 1 ({point})", system, scheme, hw)
    with (OUT / "bounds.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    acc = []
    for stage in ("prefix", "denoise"):
        for scheme in SCHEMES:
            hw = part1_hw(scheme)
            for r in stage_account("pi05", stage, scheme, hw):
                acc.append({"model": RT.MODELS["pi05"]["name"], "stage": stage, "scheme": scheme,
                            "multiplier": ST.stage_kernels_q("pi05", scheme)[stage][1], **r})
    with (OUT / "account.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(acc[0]))
        w.writeheader()
        w.writerows(acc)
    print(f"{len(rows)} bounds rows, {len(acc)} account rows -> {OUT}")


if __name__ == "__main__":
    main()
