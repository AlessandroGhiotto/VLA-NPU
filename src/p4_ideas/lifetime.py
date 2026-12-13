"""B1 lifetime model: turns the fault campaign's critical rates into a vulnerability per system (host python3).

live_bits(key, system, row, scheme)   one dict per kernel of the system on a part-3b design (level-all memory; the
                              CLI passes the scheme the campaign ran, campaign_scheme): seconds per run (hierarchy.row_cycles / clock), mult (stage multiplier) and
                              the bits the kernel holds on chip while it runs:
    weight_bits   GEMM weight tile, tile.k x tile.n x weight bits x buffers;
    acc_bits      int32 values: the array's lanes^2 partial-sum registers and the GEMM's int32 output tile x
                  buffers (int32 under both rescale variants), the attention score tile (lanes^2 x 32), and the
                  int32 output a vector kernel keeps resident (on-chip int32 term); attention matmuls (bmm) and
                  fused attention count here only with int8 attention, with bf16 attention they hold floats
                  (act_bits), as in the campaign, whose acc site then covers the linear layers only;
    act_bits      activation tiles (GEMM X, attention Q and output, vector kernels' working set); no fault site of
                  the campaign covers them, so they are reported but not in V;
    kv_bits       on-chip tile of an interface tensor (the prefix KV cache System 1 reads);
    kv_dram_bits  storage bits of the interface tensors this kernel is the first to read (the sum over a system's
                  rows is the cache size; not multiplied by mult).
  Every buffer counts as live for the whole kernel (an upper bound with double buffering).

vulnerability(rates, bits, k, domain, period_s, threshold)
  -> {group: {bit_s, V, V_per_bit_s, V_lo, V_hi}} per control period (one System-1 run), groups S2, S1, KV:
    onchip  transient rates (site, stage); S2 runs once per k periods, so its bit-seconds count 1/k per period, and
            its output (the KV cache) reaches k chunks: reach k for S2 sites, 1 for S1 sites and for the KV tile one
            denoising step reads. A cost-model stage maps to the campaign stages: vision, connector -> vision;
            other S2 stages -> prefix; an S1 stage of multiplier m -> expert_1 .. expert_STEPS, m / STEPS each.
    dram    the KV cache in DRAM (or L2), the only stored value with a finite lifetime: bit_s = cache bits x
            period_s, rate of (kv, expert, persistent), reach (k + 1) / 2 (an upset in period j of the k periods
            reaches the k - j + 1 chunks still to come). Weights in DRAM stay corrupted until reloaded; their
            persistent rates are reported in fault_rates.csv, not turned into V.
  threshold "floor" uses rate, ci_lo, ci_hi; "fixed" uses rate_fixed, ci_fixed_lo, ci_fixed_hi (when present).
  A (site, stage) with live bits and no rate row raises KeyError naming it.

CLI -> results/p4_ideas/vulnerability.csv (SmolVLA at its main point, every k of its chosen designs; reuse label
`what-if` for k > 1) and the B1 rows of results/p4_ideas/verdicts.csv.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import designs as D  # noqa: E402  (adds p3_mem, p3_quant, p2_dse, common to sys.path)
import cost_model as CM  # noqa: E402
import hierarchy as HI  # noqa: E402
import realtime as RT  # noqa: E402
import stages as ST  # noqa: E402
from formats import FORMAT_BYTES, SCHEMES, interface_format  # noqa: E402

STEPS = 10                      # = faults.STEPS (SmolVLA's denoising steps)
RESULTS = D.ROOT / "results" / "p4_ideas"
SITES = (("weight", "weight_bits"), ("acc", "acc_bits"), ("kv", "kv_bits"))
COLS = {"floor": ("rate", "ci_lo", "ci_hi"), "fixed": ("rate_fixed", "ci_fixed_lo", "ci_fixed_hi")}
VISION_STAGES = ("vision", "connector", "patch")


def _campaign_stages(stage, system, mult):
    if stage.startswith("expert_") or (system == "S2" and stage in ("vision", "prefix")):
        return [(stage, mult)]
    if system == "S2":
        return [("vision" if any(v in stage for v in VISION_STAGES) else "prefix", mult)]
    return [(f"expert_{j}", mult / STEPS) for j in range(1, STEPS + 1)]


def _rate_table(rates, mode, cols):
    out = {}
    for r in rates:
        if r["mode"] != mode:
            continue
        vals = []
        for c in cols:
            v = r.get(c, r.get(cols[0]))
            vals.append(float(v if v not in (None, "") else r.get(cols[0])))
        out[(r["site"], r["stage"])] = vals
    return out


def _empty():
    return {"bit_s": 0.0, "V": 0.0, "V_lo": 0.0, "V_hi": 0.0, "act_bit_s": 0.0}


def _finish(groups):
    for g in groups.values():
        g["V_per_bit_s"] = g["V"] / g["bit_s"] if g["bit_s"] else float("nan")
    return groups


def vulnerability(rates, bits, k, domain, period_s=None, threshold="floor"):
    cols = COLS[threshold]
    groups = {}
    if domain == "dram":
        table = _rate_table(rates, "persistent", cols)
        cache = sum(float(r.get("kv_dram_bits", 0)) for r in bits)
        if cache:
            if ("kv", "expert") not in table:
                raise KeyError("no rate row for (kv, expert, persistent)")
            g = groups.setdefault("KV", _empty())
            g["bit_s"] = cache * period_s
            reach = (k + 1) / 2
            for name, v in zip(("V", "V_lo", "V_hi"), table[("kv", "expert")]):
                g[name] = v * reach * g["bit_s"]
        return _finish(groups)
    if domain != "onchip":
        raise ValueError(f"domain must be onchip or dram, not {domain!r}")
    table = _rate_table(rates, "transient", cols)
    for r in bits:
        s2 = r["system"] == "S2"
        per_period = 1.0 / k if s2 else 1.0
        for stage, m in _campaign_stages(r["stage"], r["system"], float(r["mult"])):
            t = float(r["seconds"]) * m * per_period
            for site, field in SITES:
                b = float(r.get(field, 0))
                if not b:
                    continue
                if (site, stage) not in table:
                    raise KeyError(f"no rate row for ({site}, {stage}, transient)")
                grp = "KV" if site == "kv" else r["system"]
                reach = k if (s2 and site != "kv") else 1
                g = groups.setdefault(grp, _empty())
                g["bit_s"] += b * t
                for name, v in zip(("V", "V_lo", "V_hi"), table[(site, stage)]):
                    g[name] += v * reach * b * t
            if float(r.get("act_bits", 0)):
                groups.setdefault(r["system"], _empty())["act_bit_s"] += float(r["act_bits"]) * t
    return _finish(groups)


def _operand_tiles(k, hw, int_attention=True):
    """{buffer: on-chip bits} of a GEMM / bmm / attention kernel's operand tiles, and its int32 bits (attention: the
    partial-sum registers and the score tile; with a bf16 attention these hold floats, returned as activations)."""
    d, ln = k.dims, hw.lanes
    if k.kind in ("gemm", "bmm"):
        tile, db, xb, wb, ab, _ = HI._gemm_info(k, hw)
        tm, tn, tk = min(tile.m, d["M"]), min(tile.n, d["N"]), min(tile.k, d["K"])
        cx, cw, cy = (1 + bool(b) for b in db)
        x, w, _ = CM._gemm_roles(k.ops[0])
        acc = ln * ln * 32 + tm * tn * ab * 8 * cy
        if k.kind == "bmm" and not int_attention:          # an attention matmul in bf16: no int32 accumulator
            return {x: tm * tk * xb * 8 * cx, "acc": acc}, {w: tk * tn * wb * 8 * cw}, 0.0
        return {x: tm * tk * xb * 8 * cx}, {w: tk * tn * wb * 8 * cw}, acc
    q, kk, v = (b for b, _ in k.ops[0].ins[:3])
    y = k.ops[0].outs[0][0]
    qb, kb, vb, yb = ((CM._fb(k, b) for b in (q, kk, v, y)) if k.fmts else (hw.elem_bytes,) * 4)
    E, L, S = d["E"], min(ln, d["L"]), min(ln, d["S"])
    acts = {q: 2 * L * E * qb * 8, y: 2 * L * E * yb * 8, kk: 2 * S * E * kb * 8, v: 2 * S * E * vb * 8}
    if int_attention:
        return acts, {}, ln * ln * 32 + ln * ln * 32
    acts["scores"] = ln * ln * 32 + ln * ln * 32
    return acts, {}, 0.0


def campaign_scheme(design_scheme, gate=None):
    """The scheme the fault campaign ran (the accuracy gate's choice, e.g. "W8A8 dynamic attn-bf16") with the rescale
    variant of the design's scheme ("rescale-vector" when the design's scheme has none)."""
    if gate is None:
        gate = (RESULTS / "accuracy_gate.csv").read_text().splitlines()[-1].split("chosen:")[1].strip()
    sch = SCHEMES.get(design_scheme.split(" / ")[-1].strip())
    return f"{gate} rescale-{sch.rescale if sch is not None and sch.rescale else 'vector'}"


def live_bits(key, system, row, scheme=None):
    """scheme None = the design's own scheme for the system; otherwise this scheme for both systems."""
    spec = D.engine_of(row, system)
    f = D.clock_of(row, system)
    kv_scheme = scheme or row["s1_scheme"]                 # the cache is written in System 1's format
    scheme = scheme or (row["s2_scheme"] if system == "S2" else row["s1_scheme"])
    hw = D.hardware(spec, f, scheme)
    prm = CM.load_params(D.ROOT / "configs" / "p3" / "cost_params_fill.json")
    stg = ST.stage_kernels_q(key, scheme)
    systems = HI.stage_systems_opt(key, stg)
    iface = {name for (_st, name) in HI.interface_pairs(key)} if system == "S1" else set()
    kv_fmt = FORMAT_BYTES[interface_format(SCHEMES[kv_scheme])]
    int_att = SCHEMES[scheme].attention == "int8"
    seen, out = set(), []
    for st, (ks, mult) in stg.items():
        if systems[st] != system:
            continue
        rows = [HI._row(k, hw, prm, st, i, mult) for i, k in enumerate(ks)]
        HI.apply_stage_terms(ks, rows, hw, HI.LEVELS["all"])
        for k, r in zip(ks, rows):
            wbits = abits = kvbits = kvdram = 0.0
            accbits = r.get("resident", 0) * 8.0
            if k.kind in ("gemm", "bmm", "attention"):
                acts, ws, acc = _operand_tiles(k, hw, int_att)
                accbits += acc
                for b, n in {**acts, **ws}.items():
                    if b in iface:
                        kvbits += n
                    elif b in ws:
                        wbits += n if k.kind == "gemm" else 0.0
                        abits += 0.0 if k.kind == "gemm" else n      # a bmm's second operand is an activation
                    else:
                        abits += n
            else:
                fp = (HI.footprint(k, hw, r) - r.get("resident", 0)) * 8.0
                rd = sum(k.reads.values()) or 1
                share = sum(v for b, v in k.reads.items() if b in iface) / rd
                kvbits, abits = fp * share, fp * (1 - share)
            for b in k.reads:
                if b in iface and b not in seen:
                    seen.add(b)
                    kvdram += k.reads[b] / FORMAT_BYTES["fp32"] * kv_fmt * 8     # recorded sizes are fp32 bytes
            out.append({"system": system, "stage": st, "idx": r["idx"], "kind": k.kind, "mult": mult,
                        "seconds": HI.row_cycles(r, hw, prm) / (f * 1e9), "weight_bits": wbits, "acc_bits": accbits,
                        "act_bits": abits, "kv_bits": kvbits, "kv_dram_bits": kvdram})
    return out


def load_rates(path=RESULTS / "fault_rates.csv"):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def masked_share(rates, steps=range(1, 6), threshold="floor"):
    """Share of masked-or-tolerable outcomes over the transient cells of expert steps `steps` (all sites pooled):
    floor = (masked + tolerable) / (n - excluded), excluded = records without a floor class (tiny floor);
    fixed = 1 - crit_fixed / n."""
    cells = [r for r in rates if r["mode"] == "transient" and r["stage"] in {f"expert_{j}" for j in steps}]
    n = sum(int(r["n"]) for r in cells)
    if threshold == "floor":
        nf = n - sum(int(r.get("excluded") or 0) for r in cells)
        return sum(int(r["masked"]) + int(r["tolerable"]) for r in cells) / nf if nf else float("nan")
    return 1 - sum(int(r["crit_fixed"]) for r in cells) / n if n else float("nan")


VULN_FIELDS = ["model", "point", "k", "reuse", "design", "domain", "system", "threshold", "bit_s", "V", "V_lo",
               "V_hi", "V_per_bit_s", "act_bit_s"]


def run(model="smolvla", point="s = 15"):
    m = RT.MODELS[model]
    rates = load_rates()
    period = RT.s1_period(m)
    rows = [r for r in D.chosen(m["name"]) if r["point"] == point]
    out = []
    for row in sorted(rows, key=lambda r: (int(r["k"]), r["design"])):
        bits = [b for sysn in ("S2", "S1")
                for b in live_bits(model, sysn, row, campaign_scheme(row[f"{sysn.lower()}_scheme"]))]
        k = int(row["k"])
        for domain in ("onchip", "dram"):
            for thr in ("floor", "fixed"):
                v = vulnerability(rates, bits, k, domain, period, thr)
                for grp, g in v.items():
                    out.append({"model": m["name"], "point": point, "k": k,
                                "reuse": "trained" if k == m["k_trained"] else "what-if", "design": row["design"],
                                "domain": domain, "system": grp, "threshold": thr,
                                **{f: (round(g[f], 9) if isinstance(g[f], float) else g[f])
                                   for f in VULN_FIELDS[8:]}})
    with open(RESULTS / "vulnerability.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=VULN_FIELDS)
        w.writeheader()
        w.writerows(out)
    return out, rates


def _div(a, b):
    return a / b if b else (float("inf") if a else float("nan"))


def verdict_rows(vuln, rates):
    """B1 rows: the S2 / S1 ratio of V_per_bit_s on chip at k = 1 (go if >= 2 or <= 1/2 at both thresholds,
    with its interval from the rates' 95% intervals) or >= 80% masked-or-tolerable in expert steps 1-5."""
    rows, factor_ok = [], []
    for thr in ("floor", "fixed"):
        g = {r["system"]: r for r in vuln if r["k"] == 1 and r["domain"] == "onchip" and r["threshold"] == thr
             and r["design"] == "one NPU, k = 1"}
        s2, s1 = g["S2"], g["S1"]
        ratio = _div(s2["V"] / s2["bit_s"], s1["V"] / s1["bit_s"])
        lo = _div(s2["V_lo"] / s2["bit_s"], s1["V_hi"] / s1["bit_s"])
        hi = _div(s2["V_hi"] / s2["bit_s"], s1["V_lo"] / s1["bit_s"])
        ok = ratio >= 2 or ratio <= 0.5
        factor_ok.append(ok)
        rows.append({"idea": "B1", "rule": f"on-chip V per bit-second, S2 / S1 at k = 1 ({thr}): >= 2 or <= 1/2",
                     "value": f"{ratio:.3g} (bounds from per-cell 95% intervals {lo:.3g}-{hi:.3g})", "passes": ok})
    masked = []
    for thr in ("floor", "fixed"):
        sh = masked_share(rates, threshold=thr)
        masked.append(sh >= 0.8)
        rows.append({"idea": "B1", "rule": f"expert steps 1-5 masked or tolerable ({thr}): >= 80%",
                     "value": f"{100 * sh:.1f}%", "passes": sh >= 0.8})
    go = all(factor_ok) or masked[0]
    rows.append({"idea": "B1", "rule": "factor >= 2 at both thresholds, or steps 1-5 >= 80% masked or tolerable",
                 "value": "go" if go else "no-go", "passes": go})
    return rows


def verdicts(vuln, rates):
    """verdict_rows written into results/p4_ideas/verdicts.csv, replacing earlier B1 rows, keeping the others."""
    rows = verdict_rows(vuln, rates)
    path = RESULTS / "verdicts.csv"
    keep = []
    if path.exists():
        with open(path) as fh:
            keep = [r for r in csv.DictReader(fh) if r["idea"] != "B1"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["idea", "rule", "value", "passes"])
        w.writeheader()
        w.writerows(keep + rows)
    return rows


if __name__ == "__main__":
    vuln, rates = run()
    for r in verdicts(vuln, rates):
        print(r)
