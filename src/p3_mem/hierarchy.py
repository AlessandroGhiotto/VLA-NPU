"""Part 3b stage-level memory-hierarchy terms (host, standard library + the cost model).

Per-kernel rows of one system (kernel_rows) with the terms that depend on neighbouring kernels:
  prefetch    the first W tile of a GEMM / bmm, or the first K and V tiles of a flash kernel, is loaded while the
              previous kernel of the same stage run computes, when that kernel leaves room for it in the scratchpad
              (spad - footprint of the previous kernel >= the bytes of the tile). The tile then leaves fill_bytes.
              Footprints: GEMM = its tile's copies (X, W, Y with their double-buffering), flash = double-buffered
              Q, K, V, O tiles of `lanes` rows plus the lanes x lanes score tile, vector / copy = min(its DRAM
              bytes, spad // 2) (one streaming double buffer). Never for the first kernel of a stage run: System 1
              can preempt System 2 between stages and the run starts with nothing to hide the load behind.
  on-chip     an int8-MAC GEMM without rescale epilogue writes an int32 buffer (fmts "int32"); when only the next
  int32       kernel reads it, that kernel is a vector kernel (the rescale) and the whole buffer fits spad // 2, the
              buffer stays in the scratchpad: its write is dropped from the GEMM and its read from the vector kernel
              (by_buffer, bytes, the GEMM's last-Y-tile fill and the Y part of its single-buffered bytes).
boundary_kernel: the conversion of the S2 -> S1 interface between two schemes' formats.
Both are analytical terms (level "all"), not checked against the simulator.

A row has: compute, by_buffer, bytes (= sum of by_buffer), fill_bytes, nodb_bytes, eta, lat, tile_iters (GEMM / bmm tile iterations x batch, priced by prm.c_tile; the
tiling does not change under prefetch or on-chip int32), reps, kind, stage, first,
cls, idx (kernel index within its stage). row_cycles gives its cycles as cost_model.kernel_cost does.
"""
import dataclasses
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "p3_quant"), str(ROOT / "p2_dse"),
                str(ROOT / "common")]
import cost_model as CM  # noqa: E402
import kernels as KM  # noqa: E402
import mapping  # noqa: E402
import realtime as RT  # noqa: E402
import stages as ST  # noqa: E402
from formats import FORMAT_BYTES, SCHEMES, interface_format  # noqa: E402


@dataclass(frozen=True)
class Memory:
    fill: bool = False
    db_search: bool = False
    prefetch: bool = False
    onchip_acc: bool = False
    l2_mb: float = 0.0
    shared_dram: bool = False


LEVELS = {"off": Memory(),
          "checked": Memory(fill=True, db_search=True, shared_dram=True),
          "all": Memory(fill=True, db_search=True, shared_dram=True, prefetch=True, onchip_acc=True)}


def _gemm_info(k, hw):
    """(tile, db, xb, wb, accb, yb) of a GEMM / bmm kernel: the tile and double-buffering the cost model uses
    (same arguments as cost_model._gemm_extras) and the bytes per element of X, W, the GEMM's own output and the
    buffer written to DRAM."""
    d, o = k.dims, k.ops[0]
    M, N, K = d["M"], d["N"], d["K"]
    forced = k.kind == "gemm"
    x, w, _ = CM._gemm_roles(o)
    y = (k.ops[-1] if k.ops[-1].epilogue else o).outs[0][0]
    if k.fmts:
        acc = o.outs[0][0]
        xb, wb, yb, ab = CM._fb(k, x), CM._fb(k, w), CM._fb(k, y), CM._fb(k, acc)
        tile, db = CM._tile_db(M, N, K, hw, forced, (xb, wb, ab), yb)
        return tile, db, xb, wb, ab, yb
    eb = hw.elem_bytes
    tile, db = CM._tile_db(M, N, K, hw, forced)
    return tile, db, eb, eb, eb, eb


def footprint(k, hw, row):
    """Scratchpad bytes a kernel holds while it runs (see the module docstring)."""
    spad = hw.lanes * hw.spad_per_lane
    if k.kind in ("gemm", "bmm"):
        d = k.dims
        tile, db, xb, wb, ab, _ = _gemm_info(k, hw)
        tm, tn, tk = min(tile.m, d["M"]), min(tile.n, d["N"]), min(tile.k, d["K"])
        cx, cw, cy = (1 + bool(b) for b in db)
        return tm * tk * xb * cx + tk * tn * wb * cw + tm * tn * ab * cy
    if k.kind == "attention":
        d, ln = k.dims, hw.lanes
        q, kk, v = (b for b, _ in k.ops[0].ins[:3])
        y = k.ops[0].outs[0][0]
        qb, kb, vb, yb = ((CM._fb(k, b) for b in (q, kk, v, y)) if k.fmts else (hw.elem_bytes,) * 4)
        E = d["E"]
        return 2 * (min(ln, d["L"]) * E * (qb + yb) + min(ln, d["S"]) * E * (kb + vb)) + ln * ln * 4
    return min(row["bytes"], spad // 2) + row.get("resident", 0)


def _first_tile_bytes(k, hw):
    """Bytes of the W tile of a GEMM / bmm, or of the first K and V tiles of a flash kernel (0 for the others)."""
    if k.kind in ("gemm", "bmm"):
        d = k.dims
        tile, _, _, wb, _, _ = _gemm_info(k, hw)
        return min(tile.k, d["K"]) * min(tile.n, d["N"]) * wb
    if k.kind == "attention":
        d = k.dims
        kk, v = (b for b, _ in k.ops[0].ins[1:3])
        kb, vb = ((CM._fb(k, kk), CM._fb(k, v)) if k.fmts else (hw.elem_bytes,) * 2)
        return min(hw.lanes, d["S"]) * d["E"] * (kb + vb)
    return 0


def _acc_buffer(k):
    """Name of the int32 output of a GEMM without epilogue (the only candidate for on-chip int32), else None."""
    if k.kind not in ("gemm", "bmm") or not k.fmts or k.ops[-1].epilogue:
        return None
    acc = k.ops[0].outs[0][0]
    return acc if k.fmts.get(acc) == "int32" else None


def onchip_candidates(ks, hw):
    """Indices of the GEMMs of a kernel list whose int32 output stays on chip: it is not a stage output, only the
    next kernel reads it, that kernel is a vector kernel, and M * N * 4 bytes fit spad // 2."""
    spad = hw.lanes * hw.spad_per_lane
    out = []
    for i, k in enumerate(ks[:-1]):
        acc = _acc_buffer(k)
        if acc is None or acc in k.outputs or ks[i + 1].kind != "vector":
            continue
        if acc not in ks[i + 1].reads or any(acc in j.reads for j in ks[i + 2:]):
            continue
        d = k.dims
        if d["M"] * d["N"] * d.get("batch", 1) * FORMAT_BYTES["int32"] > spad // 2:
            continue
        out.append(i)
    return out


def _add(d, name, v):
    d[name] = d.get(name, 0) + v


def fill_by_buffer(k, hw):
    """{buffer: bytes} of the fill of a kernel, the split of cost_model's fill_bytes by operand (same tiles): GEMM /
    bmm = first X tile, first W tile, last Y tile of the double-buffered operands; flash = first Q tile, first K and V tiles, last O tile."""
    out = {}
    if k.kind in ("gemm", "bmm"):
        d = k.dims
        tile, db, xb, wb, _, yb = _gemm_info(k, hw)
        tm, tn, tk = min(tile.m, d["M"]), min(tile.n, d["N"]), min(tile.k, d["K"])
        x, w, _ = CM._gemm_roles(k.ops[0])
        y = (k.ops[-1] if k.ops[-1].epilogue else k.ops[0]).outs[0][0]
        for name, v, f in ((x, tm * tk * xb, db[0]), (w, tk * tn * wb, db[1]), (y, tm * tn * yb, db[2])):
            if f:                       # a single-buffered operand has no fill: its loads are all in nodb
                _add(out, name, v)
    elif k.kind == "attention":
        d, ln = k.dims, hw.lanes
        q, kk, v = (b for b, _ in k.ops[0].ins[:3])
        y = k.ops[0].outs[0][0]
        qb, kb, vb, yb = ((CM._fb(k, b) for b in (q, kk, v, y)) if k.fmts else (hw.elem_bytes,) * 4)
        for name, n in ((q, min(ln, d["L"]) * d["E"] * qb), (y, min(ln, d["L"]) * d["E"] * yb),
                        (kk, min(ln, d["S"]) * d["E"] * kb), (v, min(ln, d["S"]) * d["E"] * vb)):
            _add(out, name, n)
    return out


def _first_tile_by(k, hw):
    """{buffer: bytes} of what _first_tile_bytes counts."""
    if k.kind in ("gemm", "bmm"):
        _, w, _ = CM._gemm_roles(k.ops[0])
        return {w: _first_tile_bytes(k, hw)}
    if k.kind == "attention":
        d, ln = k.dims, hw.lanes
        kk, v = (b for b, _ in k.ops[0].ins[1:3])
        kb, vb = ((CM._fb(k, kk), CM._fb(k, v)) if k.fmts else (hw.elem_bytes,) * 2)
        out = {}
        _add(out, kk, min(ln, d["S"]) * d["E"] * kb)
        _add(out, v, min(ln, d["S"]) * d["E"] * vb)
        return out
    return {}


def nodb_by_buffer(k, hw):
    """{buffer: DRAM bytes} of the single-buffered operands of a GEMM / bmm: the split of cost_model's nodb_bytes."""
    if k.kind not in ("gemm", "bmm"):
        return {}
    d = k.dims
    tile, db, xb, wb, _, yb = _gemm_info(k, hw)
    batch = d.get("batch", 1) if k.kind == "bmm" else 1
    t = mapping.dram_bytes(d["M"], d["N"], d["K"], tile, op_bytes=(xb, wb, yb))
    x, w, _ = CM._gemm_roles(k.ops[0])
    y = (k.ops[-1] if k.ops[-1].epilogue else k.ops[0]).outs[0][0]
    out = {}
    for name, key, f in ((x, "X", db[0]), (w, "W", db[1]), (y, "Y", db[2])):
        if not f:
            _add(out, name, float(t[key]) * batch)
    return out


def _row(k, hw, prm, stage, idx, reps):
    c = CM.kernel_cost(k, hw, prm)
    return {"compute": c["compute"], "by_buffer": dict(c["by_buffer"]), "bytes": c["bytes"],
            "fill_bytes": c["fill_bytes"], "nodb_bytes": c["nodb_bytes"], "eta": CM.kernel_eta(k, prm),
            "lat": CM.kernel_lat(k, prm), "tile_iters": c["tile_iters"], "reps": reps, "kind": k.kind, "cls": k.cls, "stage": stage, "idx": idx,
            "first": idx == 0, "fill_by": fill_by_buffer(k, hw), "nodb_by": nodb_by_buffer(k, hw)}


def apply_stage_terms(ks, rows, hw, mem):
    """Prefetch and on-chip int32 on the rows of one stage (in place)."""
    chosen = set(onchip_candidates(ks, hw)) if mem.onchip_acc else set()
    for i in chosen:
        k, nxt = ks[i], ks[i + 1]
        acc = _acc_buffer(k)
        d = k.dims
        tile, db, xb, wb, ab, yb = _gemm_info(k, hw)
        r, rn = rows[i], rows[i + 1]
        r["by_buffer"].pop(acc, None)
        rn["by_buffer"].pop(acc, None)
        if db[2]:                       # a single-buffered Y has no fill (cost_model._gemm_extras)
            r["fill_bytes"] -= min(tile.m, d["M"]) * min(tile.n, d["N"]) * yb
        r["fill_by"].pop(acc, None)
        r["nodb_by"].pop(acc, None)
        if not db[2]:
            r["nodb_bytes"] = mapping.nodb_bytes(d["M"], d["N"], d["K"], tile, (db[0], db[1], True),
                                                 (xb, wb, ab), yb) * d.get("batch", 1) if not all(db[:2]) else 0.0
        rn["resident"] = d["M"] * d["N"] * d.get("batch", 1) * FORMAT_BYTES["int32"]    # held while rn runs
        for x in (r, rn):
            x["bytes"] = sum(x["by_buffer"].values())
        r["nodb_bytes"] = min(r["nodb_bytes"], r["bytes"])
    if mem.prefetch:
        spad = hw.lanes * hw.spad_per_lane
        for i in range(1, len(ks)):
            tile_b = _first_tile_bytes(ks[i], hw)
            if tile_b and spad - footprint(ks[i - 1], hw, rows[i - 1]) >= tile_b:
                # only the tile's part still in the fill leaves it (a single-buffered W has no fill)
                for n, v in _first_tile_by(ks[i], hw).items():
                    if n in rows[i]["fill_by"]:
                        cut = min(rows[i]["fill_by"][n], v)
                        rows[i]["fill_by"][n] -= cut
                        rows[i]["fill_bytes"] = max(rows[i]["fill_bytes"] - cut, 0)


def stage_systems_opt(key, stg):
    """RT.stage_systems(key) extended to the pseudo-stages of the workload options ("<stage>@<tag>" runs on the
    system of "<stage>")."""
    systems = RT.stage_systems(key)
    return {st: systems[st.split("@")[0]] for st in stg}


def kernel_rows(key, system, scheme, hw, prm, mem, options=()):
    """One row per kernel of the stages of `system` ("S1" or "S2") of model `key` under `scheme`, in stage order.
    `options`: names of WORKLOAD_OPTIONS applied to the kernel lists first (default none = part 3a kernels)."""
    stg = apply_options(key, ST.stage_kernels_q(key, scheme), options)
    systems = stage_systems_opt(key, stg)
    rows = []
    for st, (ks, mult) in stg.items():
        if systems[st] != system:
            continue
        sr = [_row(k, hw, prm, st, i, mult) for i, k in enumerate(ks)]
        apply_stage_terms(ks, sr, hw, mem)
        rows += sr
    return rows


def row_cycles(r, hw, prm):
    """Cycles of one run of a row (cost_model.kernel_cost's formula on the row's bytes)."""
    bw = r["eta"] * hw.bytes_per_cycle
    compute, nodb = r["compute"], r["nodb_bytes"]
    F = min(r["fill_bytes"], max(r["bytes"] - nodb, 0.0)) if prm.fill else 0.0
    mem_t = (r["bytes"] - nodb - F) / bw
    hidden = 0.0 if prm.serial is None else prm.serial * min(compute, mem_t)
    return max(compute, mem_t) + hidden + (nodb + F) / bw + prm.c_tile * r["tile_iters"] + r["lat"]


def boundary_kernel(key, s2_scheme, s1_scheme):
    """Vector kernel converting the S2 -> S1 interface (interface_elems elements) from the S2 interface format to
    the S1 one: dequantize (2 lane-ops per element) when the target format is wider, quantize (3) otherwise; None
    when the formats are equal."""
    f2, f1 = interface_format(SCHEMES[s2_scheme]), interface_format(SCHEMES[s1_scheme])
    if f2 == f1:
        return None
    n = RT.MODELS[key]["interface_elems"]
    e = 2 if FORMAT_BYTES[f1] > FORMAT_BYTES[f2] else 3
    op = KM.Op(0, "dequantize.default" if e == 2 else "quantize.default", "elementwise", n,
               [("Ibnd", n * 4)], [("Obnd", n * 4)], {})
    k = KM.Kernel("vector", KM.VECTOR_CLS, [op], elem=e * n, trans=0,
                  reads={"Ibnd": n * 4}, writes={"Obnd": n * 4}, fmts={"Ibnd": f2, "Obnd": f1})
    k.read_bytes, k.write_bytes = n * 4, n * 4
    return k


def boundary_rows(key, s2_scheme, s1_scheme, hw, prm):
    """The boundary conversion as a row list (empty for equal formats), reps 1: charged to every S1 run."""
    k = boundary_kernel(key, s2_scheme, s1_scheme)
    return [] if k is None else [{**_row(k, hw, prm, "boundary", 0, 1), "first": True}]


# ------------------------------------------------------------------------------------------------ workload options
# Exact edits of a model's kernel list, applied only when requested (kernel_rows / l2_items `options`). Each function
# takes (key, {stage: (kernels, multiplier)}) and returns a new dict; the kernels of the input are never modified.

def _writes(ks):
    w = set()
    for k in ks:
        w |= set(k.writes)
    return w


def groot_kv_once(key, stg):
    """GR00T: the K and V projections of the DiT's cross-attention layers run once per chunk, not once per step.
    Evidence that their input is fixed over the denoising steps (external/Isaac-GR00T):
      gr00t/model/gr00t_n1d7/gr00t_n1d7.py:394 `vl_embeds = backbone_features` is set before the loop
      (`for t in range(self.num_inference_timesteps)`, line 439-ish) and only `action_features` / `timesteps_tensor`
      change inside it; lines 495-510 pass the same `encoder_hidden_states=vl_embeds` every step;
      gr00t/model/modules/dit.py:203-230 (BasicTransformerBlock.forward) applies the timestep (`temb`) only to
      `norm1(hidden_states, temb)`, the query side, and attn1 computes K/V from `encoder_hidden_states` alone
      (dit.py:405-440: cross-attention blocks get the unchanged `encoder_hidden_states`).
    So K = Wk vl, V = Wv vl do not depend on the step.
    Rule (robust to the scheme): in the stage "denoise", a GEMM whose X operand is a stage input (name I*, written by
    no kernel of the stage) read only by GEMMs, at least two of them (K and V of each cross-attention layer; for GR00T
    this is the backbone-feature buffer, 16 layers x 2 = 32 GEMMs), is moved with the vector kernel that follows it
    when that kernel reads only the GEMM's int32 output (the dedicated rescale of the int8 schemes) into the
    pseudo-stage "denoise@kv" with multiplier 1 (with a bf16 interface X is the int8 copy of that input, and the
    kernels that make the copy move too); the stage keeps the rest and reads K / V (or their int32 accumulator
    when the rescale is fused into a bigger kernel) from DRAM every step."""
    if key != "groot":
        raise ValueError("groot_kv_once applies to the GR00T model only")
    ks, mult = stg["denoise"]
    written = _writes(ks)
    # int8 copies of a stage input made in the stage (bf16 interface: a `quantize`, after an `amax` with dynamic
    # scales): {copy: the kernels that only make it}. Fixed over the steps like the input itself. A conversion fused
    # with per-step work stays in the step, which overestimates its cost a little.
    made, copies = {}, {}
    for i, k in enumerate(ks):
        for o in k.ops:
            src_in = [n for n, _ in o.ins]
            if o.base not in ("amax", "quantize") or not all(n in made or (n[0] == "I" and n not in written)
                                                             for n in src_in):
                continue
            only = {i} if {p.base for p in k.ops} <= {"amax", "quantize"} else set()
            src = only.union(*(made[n] for n in src_in if n in made))
            for n, _ in o.outs:
                made[n] = src
                if o.base == "quantize":
                    copies[n] = src
    cons = {}
    for i, k in enumerate(ks):
        for n in k.reads:
            if (n[0] == "I" and n not in written) or n in copies:
                cons.setdefault(n, []).append(i)
    xin = {n for n, idx in cons.items()
           if len(idx) >= 2 and all(ks[i].kind == "gemm" and CM._gemm_roles(ks[i].ops[0])[0] == n for i in idx)}
    if not xin:
        raise ValueError("no cross-attention K/V input found")
    move = set()
    for n in xin:
        move |= copies.get(n, set())
        for i in cons[n]:
            move.add(i)
            acc = next(iter(ks[i].writes))
            if i + 1 < len(ks) and ks[i + 1].kind == "vector" and set(ks[i + 1].reads) == {acc}:
                move.add(i + 1)
    kv, rest = [], []
    for i, k in enumerate(ks):
        if i in move:
            kv.append(dataclasses.replace(k, outputs=frozenset(k.writes)) if k.kind == "gemm" else k)
        else:
            rest.append(k)
    # the moved kernels' own stage outputs: what the remaining kernels read
    still = set().union(*(set(k.reads) for k in rest))
    kv = [dataclasses.replace(k, outputs=frozenset(n for n in k.writes if n in still)) for k in kv]
    out = {}
    for st, v in stg.items():
        if st == "denoise":
            out["denoise@kv"] = (kv, 1)
        out[st] = (rest, mult) if st == "denoise" else v
    return out


def pi05_adarms_table(key, stg):
    """pi0.5: the adaRMS modulation Linears of the action expert become table reads.
    In pi05's expert each adaRMS norm modulates with Linear(cond) -> 3 x width values (shift, scale, gate), and cond
    depends on the flow time only (src/p2_workloads/record_pi05.py: `cond = silu(time_mlp_out(silu(time_mlp_in(temb))))`
    with temb a sinusoid of t, line 163). The 10-step schedule is fixed, so those outputs are constants: per step
    3 x 1024 values per norm (37 norms: 2 per layer x 18 + the final one).
    Rule: the 'time closure' is the set of buffers computed only from weights and from the non-weight inputs of the
    stage's first kernel (the timestep and the frequency table), a buffer matching by its name before the first '.'
    (the int8 schemes' quantized copy B14.q of B14, written by a kernel that also holds other work); a modulation GEMM is a GEMM whose non-weight
    reads are all in the closure and whose N = 3 K. Each is removed; its output buffer becomes an unwritten input of
    its consumers, read from DRAM as bf16 (the table: the consumer's recorded element count at 2 bytes). The
    time-embedding kernels that then feed nothing (sinusoid, the two time-MLP Linears) are removed too: they also
    depend on t only and the table holds their result. With dynamic scales a time-embedding op can be fused with
    other work; that kernel and the two Linears it reads then stay (0.5% of the expert's weights)."""
    if key != "pi05":
        raise ValueError("pi05_adarms_table applies to the pi0.5 model only")
    ks, mult = stg["denoise"]
    closure = {n for n in ks[0].reads if n[0] != "W"}
    in_closure = []
    for k in ks:
        nw = [n for n in k.reads if n[0] != "W"]
        in_closure.append(bool(nw) and all(n.split(".")[0] in closure for n in nw))
        if in_closure[-1]:
            closure |= {n.split(".")[0] for n in k.writes}
        for o in k.ops:                         # a closure op fused with other work (dynamic scales)
            src = [n for n, _ in o.ins if n[0] != "W"]
            if src and all(n.split(".")[0] in closure for n in src):
                closure |= {n.split(".")[0] for n, _ in o.outs}
    drop = set()
    tab = {}
    for i, k in enumerate(ks):
        if k.kind == "gemm" and in_closure[i]:
            d = k.dims
            if d["N"] == 3 * d["K"]:
                drop.add(i)
                for n in k.writes:
                    tab[n] = True
    if not drop:
        raise ValueError("no adaRMS modulation GEMM found")
    # remove dead closure kernels (their outputs are read by no kept kernel and are no stage output)
    changed = True
    while changed:
        changed = False
        keep = [k for i, k in enumerate(ks) if i not in drop]
        reads = set().union(*(set(k.reads) for k in keep))
        for i, k in enumerate(ks):
            if i not in drop and in_closure[i] and not (set(k.writes) & reads) and not (set(k.writes) & k.outputs):
                drop.add(i)
                changed = True
    rest = []
    for i, k in enumerate(ks):
        if i in drop:
            continue
        if set(k.reads) & set(tab) and k.fmts:
            f = dict(k.fmts)
            for n in set(k.reads) & set(tab):
                f[n] = "bf16"
            k = dataclasses.replace(k, fmts=f)
        rest.append(k)
    return {**stg, "denoise": (rest, mult)}


WORKLOAD_OPTIONS = {"groot_kv_once": groot_kv_once, "pi05_adarms_table": pi05_adarms_table}


def apply_options(key, stg, options=()):
    """`stg` ({stage: (kernels, multiplier)}) with the named WORKLOAD_OPTIONS applied; the same object when none."""
    for name in options:
        stg = WORKLOAD_OPTIONS[name](key, stg)
    return stg


# ------------------------------------------------------------------------------------------------ L2 pinning
# One static pinned set per design: whole tensors that stay in the L2 (a shared on-chip SRAM between the scratchpad
# and the DRAM). All of a pinned tensor's traffic, including the tiled re-reads inside a kernel and every
# repetition of its stage, is served by the L2 at L2_BYTES_PER_LANE_CYCLE bytes per lane per cycle. Buffer names are
# local to a stage, so a pinned tensor is the key (stage, name). The plan is a frozenset of such keys.

# 2 B per lane per cycle, measured on PyTorchSim (Task 8, src/p3_mem/check_l2.py, results/p3_mem/check_l2.csv): warm
# launches with every weight line an L2 hit move 117 B/cycle (128 B/cycle once lat + c_tile are removed) on 64 lanes and
# 4 LPDDR5 channels. TOGSim's interconnect delivers one 32 B request per memory node per cycle and the L2 sits per
# channel, so hits top out at 4 x 32 B; 8 core ports instead of 4 change nothing. The first assumption was 4.
L2_BYTES_PER_LANE_CYCLE = 2
K_CONTROLLER = 8            # k assumed for models trained at k = 1 (it only orders the greedy)
REF_LANES, REF_SPAD_PER_LANE = 64, 64 << 10     # reference hardware of the saved-bytes ranking (the DSE's default)


def interface_pairs(key):
    """{(s1 stage, input name): (s2 stage, output name) or None}: the System-2 tensors System 1 reads.
    Matching rule (the recorded names differ between stages: an S1 stage names its external inputs I0, I1, ..., an S2
    stage its outputs B<n>): take the S1 stages' external inputs `I*` (read by a kernel, written by none of the stage's
    kernels, in index order) and
      1. drop those equal in recorded bytes to an unused output of an earlier S1 stage (an S1 to S1 hand-over such as
         TIC-VLA's policy_encode -> policy; not an interface);
      2. match each remaining one to an unused S2 stage output of the same recorded bytes (S2 stages from the last
         to the first, so GR00T's adapter output is taken before the identical-size prefix output);
      3. an input still unmatched whose recorded bytes are within 5% of interface_elems * 4 is an interface without
         a named S2 output (RoboDual's hidden states, a slice of the generalist's last layer; TIC-VLA's lean
         variant, whose kv_forward is not recorded, 4.5% above its interface_elems): value None.
    The sizes are scheme-independent (fp32 recordings)."""
    systems = RT.stage_systems(key)
    stg = ST.stage_kernels_q(key, "bf16")
    with open(RT.WORK / RT.MODELS[key]["work"] / "stages.json") as f:
        outs = json.load(f)
    pool2, pool1, result = [], [], {}
    for st in reversed(list(stg)):
        if systems[st] == "S2":
            w = {}
            for k in stg[st][0]:
                w.update(k.writes)
            pool2 += [(st, n, w[n]) for n in outs[st]["outputs"] if n in w]
    iface = RT.MODELS[key]["interface_elems"] * 4
    for st, (ks, _) in stg.items():
        if systems[st] != "S1":
            continue
        written, w = set(), {}
        for k in ks:
            written |= set(k.writes)
            w.update(k.writes)
        ext = {}
        for k in ks:
            for n, b in k.reads.items():
                if n[0] == "I" and n not in written:
                    ext[n] = b
        for n, b in sorted(ext.items(), key=lambda x: int(x[0][1:])):
            hit = next((j for j, (_, _, ob) in enumerate(pool1) if ob == b), None)
            if hit is not None:
                pool1.pop(hit)
                continue
            hit = next((j for j, (_, _, ob) in enumerate(pool2) if ob == b), None)
            if hit is not None:
                s2, o, _ = pool2.pop(hit)
                result[(st, n)] = (s2, o)
            elif abs(b - iface) <= 0.05 * iface:
                result[(st, n)] = None
        pool1 += [(st, n, w[n]) for n in outs[st]["outputs"] if n in w]
    return result


def _buf_bytes(k, name, recorded, eb):
    """Compulsory bytes of a buffer recorded with `recorded` fp32 bytes in kernel k's format (`eb` bytes per element
    when the kernel has no formats)."""
    return recorded / 4 * (CM._fb(k, name) if k.fmts else eb)


def _ref_hw(scheme):
    import dse_quant as DQ
    return CM.Hardware(REF_LANES, REF_SPAD_PER_LANE, 51.2, 1.0, DQ.elem_bytes(scheme), "heuristic", {}, False)


def l2_items(key, s2_scheme, s1_scheme, hw=None, prm=None, k_ctl=None, options=()):
    """Pinnable tensors of model `key`: dicts with name ("stage/buffer"), stage, system, bytes (compulsory size in its
    format; an int8 / int4 weight includes its scales), saved_per_s (DRAM bytes per second that pinning removes) and
    keys (the (stage, buffer) keys the plan holds for it).
    Items: every weight buffer W* of every stage (System 2 under s2_scheme, System 1 under s1_scheme) and every
    interface tensor (interface_pairs; counted as System 1 items, bytes in the S1 reader's format, saved bytes =
    every S1 read plus the S2 write). Saved bytes are the cost model's by_buffer bytes (tiled re-reads included) on
    the reference hardware `hw` (64 lanes, 64 KB per lane, heuristic tiles; one per system's scheme) times the stage's
    multiplier, per second: S1 stages per period P1 = realtime.s1_period, S2 stages per k P1 (k = the model's trained
    k when > 1, else K_CONTROLLER; the choice only orders the greedy). With the option "groot_kv_once" the per-chunk
    K and V tensors (written by the pseudo-stage "denoise@kv", read by "denoise" every step) are items too
    (`per_chunk_kv`, keys = both stage keys, saved = the write plus every step's read); the interface input moves
    into the pseudo-stage and its saved bytes are summed over the stage and its pseudo-stages."""
    prm = prm or CM.load_params()
    m = RT.MODELS[key]
    p1 = RT.s1_period(m)
    k_ctl = k_ctl or (m["k_trained"] if m["k_trained"] > 1 else K_CONTROLLER)
    pair = interface_pairs(key)
    rate = {"S1": 1 / p1, "S2": 1 / (k_ctl * p1)}
    items, w_by_stage, itf_s1, itf_s2 = [], {}, {}, {}
    hw_s, kv_stages = {}, {}
    for system, scheme in (("S2", s2_scheme), ("S1", s1_scheme)):
        h = hw or _ref_hw(scheme)
        hw_s[system] = h
        stg = apply_options(key, ST.stage_kernels_q(key, scheme), options)
        systems = stage_systems_opt(key, stg)
        eb = h.elem_bytes
        for st, (ks, mult) in stg.items():
            if systems[st] != system:
                continue
            size, scale = {}, {}
            for k in ks:
                for n, b in list(k.reads.items()) + list(k.writes.items()):
                    if n[0] == "W" and n not in size:
                        size[n] = _buf_bytes(k, n, b, eb)
                if k.kind in ("gemm", "bmm") and k.fmts:
                    x, w, _ = CM._gemm_roles(k.ops[0])
                    d = k.dims
                    sc = CM._scales_once(k, w, k.ops[0].outs[0][0], d["N"], d["K"])
                    if sc and w not in scale:
                        scale[w] = sc * (d.get("batch", 1) if k.kind == "bmm" else 1)
            rows = [_row(k, h, prm, st, i, mult) for i, k in enumerate(ks)]
            saved = {}
            for r in rows:
                for n, v in r["by_buffer"].items():
                    saved[n] = saved.get(n, 0) + v * mult * rate[system]
            for n, bts in size.items():
                items.append({"name": f"{st}/{n}", "stage": st, "system": system, "bytes": bts + scale.get(n, 0),
                              "saved_per_s": saved.get(n, 0.0), "keys": ((st, n),)})
            if system == "S1":
                itf_s1[st] = (ks, saved)
                if "@" in st:
                    kv_stages[st] = (ks, saved)
            else:
                itf_s2[st] = (ks, saved, mult)
    for (st, n), src in pair.items():
        hosts = [h for h in itf_s1 if h.split("@")[0] == st and any(n in k.reads for k in itf_s1[h][0])]
        k0 = next(k for h in hosts for k in itf_s1[h][0] if n in k.reads)
        rec = k0.reads[n]
        keys, sv = [(h, n) for h in hosts], sum(itf_s1[h][1].get(n, 0.0) for h in hosts)
        if src is not None:
            s2, o = src
            keys.append((s2, o))
            sv += itf_s2[s2][1].get(o, 0.0)
        items.append({"name": f"{hosts[0]}/{n}", "stage": hosts[0], "system": "S1",
                      "bytes": _buf_bytes(k0, n, rec, hw_s["S1"].elem_bytes), "saved_per_s": sv, "keys": tuple(keys),
                      "interface": True})
    for kst, (ks, saved) in kv_stages.items():
        base = kst.split("@")[0]
        cons_saved = itf_s1[base][1]
        for k in ks:
            for n in k.outputs:
                items.append({"name": f"{kst}/{n}", "stage": kst, "system": "S1",
                              "bytes": _buf_bytes(k, n, k.writes[n], hw_s["S1"].elem_bytes),
                              "saved_per_s": saved.get(n, 0.0) + cons_saved.get(n, 0.0),
                              "keys": ((kst, n), (base, n)), "per_chunk_kv": True})
    return items


def l2_plan(items, l2_mb):
    """Greedy pinned set: System-1 items first, each group by saved_per_s / bytes descending, whole tensors only, an
    item that no longer fits is skipped; total bytes <= l2_mb * 2**20. Returns the frozenset of (stage, buffer) keys."""
    cap, used, plan = l2_mb * 2 ** 20, 0.0, set()
    for system in ("S1", "S2"):
        grp = sorted((i for i in items if i["system"] == system and i["saved_per_s"] > 0),
                     key=lambda i: -i["saved_per_s"] / max(i["bytes"], 1e-9))
        for i in grp:
            if used + i["bytes"] <= cap:
                used += i["bytes"]
                plan.update(i["keys"])
    return frozenset(plan)


def split_rows(rows, plan):
    """Rows with the L2 split added: dram (bytes of unpinned buffers), l2 (bytes of pinned ones, all tiled re-reads
    included), nodb_dram (single-buffered DRAM bytes of the unpinned operands) and fill_dram (fill of the unpinned
    operands; a pinned operand's fill is an L2 read). A row with no pinned buffer keeps its own values exactly."""
    out = []
    for r in rows:
        pinned = [n for n in r["by_buffer"] if (r["stage"], n) in plan]
        if not pinned:
            out.append({**r, "dram": r["bytes"], "l2": 0.0, "nodb_dram": r["nodb_bytes"],
                        "fill_dram": r["fill_bytes"]})
            continue
        l2 = sum(r["by_buffer"][n] for n in pinned)
        dram = r["bytes"] - l2
        nodb = min(sum(v for n, v in r["nodb_by"].items() if n not in pinned), dram, r["nodb_bytes"])
        fill = sum(v for n, v in r["fill_by"].items() if n not in pinned)
        out.append({**r, "dram": dram, "l2": l2, "nodb_dram": nodb, "fill_dram": min(fill, r["fill_bytes"])})
    return out


def split_bytes(rows, plan):
    """(dram_bytes, l2_bytes): per-kernel lists, the by_buffer bytes of unpinned and pinned buffers."""
    sr = split_rows(rows, plan)
    return [r["dram"] for r in sr], [r["l2"] for r in sr]


def system_time_l2(rows_split, lanes, bw_gbs, f_ghz, prm):
    """Seconds of one run of a system with an L2 (rows from split_rows), the part-3b cost model:
      sum reps ( max(compute, (dram - nodb - F) / (eta BW), l2 / (L2_BYTES_PER_LANE_CYCLE lanes))
                 + serial term + (nodb + F) / (eta BW) + c_tile tile_iters + lat )  cycles / f,
    F = fill_dram if prm.fill else 0 (clipped to dram - nodb): the fill of unpinned operands is exposed and leaves the
    steady-state DRAM term (cost_model.kernel_cost); a pinned operand's fill is an L2 read and stays inside the L2 term.
    BW = bw_gbs / f_ghz bytes per cycle. With no pinned buffer it equals the sum of row_cycles."""
    bpc = bw_gbs / f_ghz
    total = 0.0
    for r in rows_split:
        bw = r["eta"] * bpc
        F = min(r["fill_dram"], max(r["dram"] - r["nodb_dram"], 0.0)) if prm.fill else 0.0
        mem_t = (r["dram"] - r["nodb_dram"] - F) / bw
        l2_t = r["l2"] / (L2_BYTES_PER_LANE_CYCLE * lanes)
        hidden = 0.0 if prm.serial is None else prm.serial * min(r["compute"], mem_t)
        cyc = (max(r["compute"], mem_t, l2_t) + hidden + (r["nodb_dram"] + F) / bw
               + prm.c_tile * r["tile_iters"] + r["lat"])
        total += r["reps"] * cyc
    return total / (f_ghz * 1e9)
