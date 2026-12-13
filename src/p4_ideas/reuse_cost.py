"""B2 steps 3-4 (spec Track B2, idea 5): what frame-to-frame token reuse saves on the chosen designs, and how much
fresher System 2 can be at the same compute (host python3, standard library + the part-2/3 cost model).

Step 3, saving(use, design_row, frac_static): the System time and energy of one encoder use before and after reuse,
on part 3b's chosen design (results/p3_mem/designs.csv, level all, no workload option, one NPU, the model's main
operating point at k = k_trained). With a fraction f of image tokens static:
  vision-encoder stages   every GEMM / bmm with M a multiple of a per-image token count gets M = ceil((1 - f) M);
                          attention keeps its key rows and scales its query rows; vector and copy kernels scale
                          lane-ops and activation traffic by 1 - f (buffers named W*, weights, unchanged);
  prefix stages           the same with r = 1 - f x image tokens / prefix tokens (text and state are recomputed);
  overhead                one vector kernel per image after the encoder: 3 lane-ops per pixel value (subtract,
                          compare, accumulate), the previous frame read once (1 byte per value) and the encoder
                          output tokens gathered and scattered once (bf16).
Times come from hierarchy.kernel_rows' rows and row_cycles at the system's clock, energies as dse_mem computes them
(hw_cost.system_energy_q dynamic part x V(f)^2 / V(1)^2 + DRAM bytes after the stage terms), so frac_static = 0
without overhead gives part 3b's s2_ms / s2_mj (tests).

Step 4, fresher(use, design_row, curve): the smallest k' <= k for which an incremental System 2 every k' System-1
periods costs no more per period than a full System 2 every k (static fraction at gap k' x P1 from the curve).

The seven encoder uses of the spec (five System 2, two System 1) are USES. Static fractions come from
reuse_layout_fractions.csv: each model's own layout on the frames of SmolVLA's action test (SO-100, top and wrist
cameras, pairs in the middle of six episodes), so the fraction and the action effect come from the same frames;
the whole-episode average of static_fraction.csv (which includes the still start and end of each episode) is
reported beside it. The threshold is the largest one at which SmolVLA's actions stayed below the noise floor for
every pair at the nearest measured gap >= the use's gap (reuse_actions.csv), SmolVLA standing in for the other four
models.

CLI -> results/p4_ideas/reuse_saving.csv, fresher_s2.csv and the B2 rows of verdicts.csv.
"""
from __future__ import annotations

import copy
import csv
import math
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / d) for d in ("p4_ideas", "p3_mem", "p3_quant", "p2_dse", "common")]
import cost_model as CM  # noqa: E402
import hierarchy as HI  # noqa: E402
import hw_cost as HC  # noqa: E402
import kernels as KM  # noqa: E402
import realtime as RT  # noqa: E402
import stages as ST  # noqa: E402
from formats import FORMAT_BYTES, SCHEMES  # noqa: E402

RES = ROOT / "results" / "p4_ideas"
DESIGNS = ROOT / "results" / "p3_mem" / "designs.csv"
FILL_PARAMS = ROOT / "configs" / "p3" / "cost_params_fill.json"
SCHEME_DEFAULT = "W8A8 static attn-int8 rescale-vector"
GO_FRAC, GO_SAVING, GO_USES = 0.30, 0.15, 2
PREFIX = "prefix"
DATASET = "lerobot/svla_so100_pickplace"

# use id -> (model key, system, static_patches layout, {stage: per-image token counts | PREFIX}, image tokens per
# image in the prefix). Per-image counts: patches (+ CLS / registers) and tokens after pixel shuffle; the recorded
# kernels' M (part-2 recorders).
USES = {
    "smolvla": ("smolvla", "S2", "smolvla", {"vision": (1024,), "connector": (64,), "prefix": PREFIX}, 64),
    "groot": ("groot", "S2", "groot", {"vision": (256, 64), "prefix": PREFIX, "adapter": PREFIX}, 64),
    "pi05": ("pi05", "S2", "pi05", {"vision": (256,), "prefix": PREFIX}, 256),
    "robodual_gen": ("robodual", "S2", "robodual_gen", {"gen_vision": (256, 261), "gen_prefix": PREFIX}, 256),
    "ticvla": ("ticvla", "S2", "ticvla", {"vision": (1025, 1024, 256), "prefix": PREFIX}, 256),
    "ticvla_policy_encode": ("ticvla", "S1", "ticvla", {"policy_encode": (1025, 1024, 256)}, 256),
    "robodual_spec": ("robodual", "S1", "robodual_spec", {"spec_encode": (197, 196)}, 196),
}


# ---------------------------------------------------------------- kernels


def stage_kernels(key, stage, scheme):
    return ST.stage_kernels_q(key, scheme)[stage][0]


def params():
    return CM.load_params(FILL_PARAMS)


def hardware(N, spad_kb_total, bw_gbs, f_ghz, scheme, policy, vec_mult=1):
    """cost_model.Hardware of an N x N engine with spad_kb_total KB of scratchpad (dse_mem's construction)."""
    u = SCHEMES[scheme].uniform
    eb = FORMAT_BYTES[u] if u else 2                                # = dse_quant.elem_bytes
    return CM.Hardware(N, spad_kb_total * 1024 // N, bw_gbs, f_ghz, eb, policy, {}, False,
                       vec_lanes=None if vec_mult == 1 else N * vec_mult)


def _sc(n, r):
    return max(1, math.ceil(r * n)) if n else n


def _is_tokens(m, toks):
    return any(m >= t and m % t == 0 for t in toks)


def _scale_bufs(d, r, keep=()):
    return {b: (n if b.startswith("W") or b in keep else _sc(n, r)) for b, n in d.items()}


def scale_kernels(ks, r, tokens):
    """Deep copies of ks with the token rows scaled by r (module docstring). tokens: one count or several."""
    toks = (tokens,) if isinstance(tokens, int) else tuple(tokens)
    out = []
    for k in ks:
        c = copy.deepcopy(k)
        out.append(c)
        if r == 1.0:
            continue
        d = c.ops[0].dims
        if c.kind in ("gemm", "bmm"):
            if not _is_tokens(d["M"], toks):
                continue
            d["M"] = _sc(d["M"], r)
            keep = ()
        elif c.kind == "attention":
            if not _is_tokens(d["L"], toks):
                continue
            d["L"] = _sc(d["L"], r)
            keep = tuple(b for b, _ in c.ops[0].ins[1:])          # K and V rows unchanged
        else:
            keep = ()
        for o in c.ops:
            o.numel = _sc(o.numel, r)
        c.elem, c.trans = _sc(c.elem, r), _sc(c.trans, r)
        old = sum(c.reads.values())
        c.reads, c.writes = _scale_bufs(c.reads, r, keep), _scale_bufs(c.writes, r)
        if old:
            c.read_bytes = round(c.read_bytes * sum(c.reads.values()) / old)
        c.write_bytes = _sc(c.write_bytes, r)
    return out


def reuse_overhead(pixels, tokens, hidden, bytes_per):
    """(lane-ops, DRAM bytes) of change detection and token gather / scatter for one image: 3 lane-ops per pixel
    value; the previous frame read once (1 byte per value) and tokens x hidden x bytes_per read and written once."""
    return 3 * pixels, pixels + 2 * tokens * hidden * bytes_per


def overhead_kernel(pixels, tokens, hidden):
    """reuse_overhead as a vector kernel (bf16 tokens, int8 frame) so the cost model prices it like the others."""
    ops, dram = reuse_overhead(pixels, tokens, hidden, 2)
    rec = CM.RECORDED_BYTES
    reads = {"F_prev": pixels * rec, "T_old": tokens * hidden * rec}
    writes = {"T_new": tokens * hidden * rec}
    op = KM.Op(0, "reuse_detect", "vector", ops, list(reads.items()), list(writes.items()))
    k = KM.Kernel("vector", "reuse", [op], read_bytes=sum(reads.values()), write_bytes=sum(writes.values()),
                  elem=ops, reads=reads, writes=writes, fmts={"F_prev": "int8", "T_old": "bf16", "T_new": "bf16"})
    assert CM._buffer_bytes(k, "F_prev", reads["F_prev"], None) + 2 * CM._buffer_bytes(k, "T_old", reads["T_old"],
                                                                                       None) == dram
    return k


# ---------------------------------------------------------------- designs


def _engine(label):
    """(N, spad KB total, bw GB/s, tiling) of an engine label, parsed by designs.parse_engine (ValueError naming
    the label if it does not parse). This cost path models vector width x1 and no L2 only, so other labels are
    rejected by name instead of being costed as x1 without L2."""
    import designs as D
    e = D.parse_engine(label)
    if e.vec_mult != 1 or e.l2_mb:
        raise ValueError(f"reuse_cost models vec x1 without L2 only: {label!r}")
    return e.n, int(e.spad_mb * 1024), e.bw_gbs, e.tiling


def chosen_designs(path=DESIGNS, kind=("one NPU, k = 1", "one NPU, S2 every k"), k=None):
    """model key -> part 3b's least-area design at its main operating point (level all, no option, one NPU) and
    k = k_trained (or the given k)."""
    names = {RT.MODELS[m]["name"]: m for m in USES_MODELS}
    out = {}
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        m = names.get(r["model"])
        if (m is None or m in out or r["level"] != "all" or r["options"] or r["design"] not in kind
                or r["feasible"] != "True" or "common" in r["point"] or "10 Hz" in r["point"]):
            continue
        if int(r["k"]) != (k if k is not None else RT.MODELS[m]["k_trained"]):
            continue
        out[m] = r
    return out


USES_MODELS = sorted({u[0] for u in USES.values()})


def _system_cost(key, system, scheme, hw, prm, f, scaled=None, extra=None):
    """(seconds, joules) of one run of a system; scaled = {stage: kernel list} replaces those stages' kernels;
    extra = {stage: kernel} appended to that stage."""
    mem = HI.LEVELS["all"]
    stg = ST.stage_kernels_q(key, scheme)
    systems = HI.stage_systems_opt(key, stg)
    cyc = db = dram_kc = 0.0
    kr = []
    for st, (ks, mult) in stg.items():
        if systems[st] != system:
            continue
        ks = list((scaled or {}).get(st, ks))
        if extra and st in extra:
            ks.append(extra[st])
        rows = [HI._row(k, hw, prm, st, i, mult) for i, k in enumerate(ks)]
        HI.apply_stage_terms(ks, rows, hw, mem)
        cyc += sum(mult * HI.row_cycles(r, hw, prm) for r in rows)
        db += sum(mult * r["bytes"] for r in rows)
        dram_kc += sum(mult * CM.kernel_cost(k, hw, prm)["bytes"] for k in ks)
        kr += [(k, mult) for k in ks]
    pj = HC.EN["dram_pj_per_byte"]
    e1 = HC.system_energy_q(kr, SCHEMES[scheme], hw.lanes, 1.0, hw, prm)
    v2 = (RT.volt(f) / RT.volt(1.0)) ** 2
    return cyc / (f * 1e9), (e1 - dram_kc * pj * 1e-12) * v2 + db * pj * 1e-12


def _use_setup(use, row):
    key, system, layout, stages, img_tok = USES[use]
    lab = row["s2_engine"] if system == "S2" or row["s1_engine"] == "same" else row["s1_engine"]
    N, spad, bw, tiling = _engine(lab)
    scheme = row["s2_scheme"] if system == "S2" else row["s1_scheme"]
    f = float(row["s2_clock_ghz"] if system == "S2" else row["s1_clock_ghz"])
    return key, system, layout, stages, img_tok, hardware(N, spad, bw, f, scheme, tiling), scheme, f


def saving(use, row, frac_static, overhead=True):
    """Step 3 for one encoder use on one design row (module docstring)."""
    import static_patches as SP
    key, system, layout, stages, img_tok, hw, scheme, f = _use_setup(use, row)
    prm = params()
    stg = ST.stage_kernels_q(key, scheme)
    vis = next(s for s, t in stages.items() if t != PREFIX)
    n_img = stg[vis][1]
    r_vis = 1.0 - frac_static
    scaled, r_pre = {}, 1.0
    for st, toks in stages.items():
        ks = stg[st][0]
        if toks == PREFIX:
            m = max((k.dims["M"] for k in ks if k.kind == "gemm"), key=lambda x: sum(
                1 for k in ks if k.kind == "gemm" and k.dims["M"] == x))
            r_pre = 1.0 - frac_static * n_img * img_tok / m
            scaled[st] = scale_kernels(ks, r_pre, m)
        else:
            scaled[st] = scale_kernels(ks, r_vis, toks)
    extra = None
    if overhead:
        lay = SP.LAYOUTS[layout]
        last = [s for s, t in stages.items() if t != PREFIX][-1]           # runs once per image (reps = images)
        hidden = [k for k in stg[last][0] if k.kind == "gemm"][-1].dims["N"]
        extra = {last: overhead_kernel(lay.image_px ** 2 * 3, img_tok, hidden)}
    t0, e0 = _system_cost(key, system, scheme, hw, prm, f)
    t1, e1 = _system_cost(key, system, scheme, hw, prm, f, scaled, extra)
    return {"use": use, "model": key, "system": system, "stages": "+".join(stages), "frac_static": round(frac_static, 4),
            "r_vision": round(r_vis, 4), "r_prefix": round(r_pre, 4), "t_before_ms": t0 * 1e3, "t_after_ms": t1 * 1e3,
            "e_before_mj": e0 * 1e3, "e_after_mj": e1 * 1e3, "t_saved": 1 - t1 / t0, "e_saved": 1 - e1 / e0}


# ---------------------------------------------------------------- curves and thresholds


def make_curve(points):
    """Callable gap (s) -> value, linear in log(gap) between the points, clamped outside them."""
    pts = sorted(points)
    lg = [math.log(g) for g, _ in pts]

    def c(g):
        x = math.log(max(g, 1e-9))
        if x <= lg[0]:
            return pts[0][1]
        if x >= lg[-1]:
            return pts[-1][1]
        i = next(j for j in range(1, len(lg)) if x <= lg[j])
        w = (x - lg[i - 1]) / (lg[i] - lg[i - 1])
        return pts[i - 1][1] + w * (pts[i][1] - pts[i - 1][1])
    return c


def fresher_k(k, p1, t_full, t_inc, curve):
    """Smallest k' in 1..k with t_inc(curve(k' p1)) / k' <= t_full / k; k when none."""
    for kp in range(1, k + 1):
        if t_inc(curve(kp * p1)) / kp <= t_full / k:
            return kp
    return k


@lru_cache(maxsize=None)
def _static_rows():
    with open(RES / "static_fraction.csv") as fh:
        return list(csv.DictReader(fh))


def static_curve(layout, threshold, dataset=DATASET):
    """Mean static token fraction over the dataset's cameras vs gap, for one layout and threshold."""
    by = {}
    for r in _static_rows():
        if r["dataset"] == dataset and r["layout"] == layout and int(float(r["threshold"])) == int(threshold):
            by.setdefault(float(r["gap_s_actual"]), []).append(float(r["frac_tokens"]))
    return make_curve([(g, sum(v) / len(v)) for g, v in by.items()])


FRAMES = RES / "reuse_layout_fractions.csv"


def frames_curve(layout, threshold, path=FRAMES):
    """Static token fraction vs gap on the action test's frames (reuse_run.py --fractions), one layout and
    threshold; the curve the verdict and step 4 use."""
    with open(path) as fh:
        pts = [(float(r["gap_s"]), float(r["frac_tokens"])) for r in csv.DictReader(fh)
               if r["layout"] == layout and int(r["threshold"]) == int(threshold)]
    return make_curve(pts)


def accepted_thresholds(path=RES / "reuse_actions.csv", threshold="floor"):
    """{measured gap (s): largest change threshold with every pair's action change below its noise floor
    (threshold "floor", the spec's rule) or below the fixed threshold (threshold "fixed", reported beside it);
    0 if none}."""
    by = {}
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        ok = r["below_floor"] == "True" if threshold == "floor" else r["crit_fixed"] == "False"
        by.setdefault(float(r["gap_s"]), {}).setdefault(int(r["threshold"]), []).append(ok)
    return {g: max([t for t, v in d.items() if all(v)], default=0) for g, d in by.items()}


def threshold_at(acc, gap):
    """The accepted threshold at the nearest measured gap >= gap (the largest measured gap beyond them)."""
    gs = sorted(acc)
    g = next((x for x in gs if x >= gap - 1e-6), gs[-1])
    return acc[g], g


def real_gap(use):
    key, system = USES[use][0], USES[use][1]
    m = RT.MODELS[key]
    return RT.s1_period(m) * (m["k_trained"] if system == "S2" else 1)


def frac_at(use, gap, acc, curve=None):
    """(static fraction, accepted threshold, gap of the action test it comes from) at a gap; curve(layout, thr)
    defaults to frames_curve."""
    thr, g_meas = threshold_at(acc, gap)
    if thr == 0:
        return 0.0, thr, g_meas
    return (curve or frames_curve)(USES[use][2], thr)(gap), thr, g_meas


def fresher(use, row, acc, grid=21):
    """Step 4 for one System-2 use on the design row at its k: incremental cost interpolated on a grid of static
    fractions."""
    key, system = USES[use][0], USES[use][1]
    assert system == "S2"
    k, p1 = int(row["k"]), RT.s1_period(RT.MODELS[key])
    fs = [i / (grid - 1) for i in range(grid)]
    ts = [saving(use, row, x)["t_after_ms"] for x in fs]
    t_full = saving(use, row, 0.0, overhead=False)["t_before_ms"]

    def t_inc(x):
        i = min(int(x * (grid - 1)), grid - 2)
        w = x * (grid - 1) - i
        return ts[i] + w * (ts[i + 1] - ts[i])

    def curve(g):
        return frac_at(use, g, acc)[0]
    kp = fresher_k(k, p1, t_full, t_inc, curve)
    return {"use": use, "model": key, "k": k, "k_prime": kp, "gap_s": round(k * p1, 4),
            "gap_prime_s": round(kp * p1, 4), "frac_at_gap_prime": round(curve(kp * p1), 4),
            "cost_full_ms_per_period": round(t_full / k, 4),
            "cost_incremental_ms_per_period": round(t_inc(curve(kp * p1)) / kp, 4)}


# ---------------------------------------------------------------- CLI


def _write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _merge_verdicts(rows, path=RES / "verdicts.csv"):
    old = []
    if path.exists():
        with open(path) as fh:
            old = list(csv.DictReader(fh))
    keep = [r for r in old if r["idea"] != "B2"]
    _write(path, keep + rows)


def main():
    acc = accepted_thresholds()
    acc_fixed = accepted_thresholds(threshold="fixed")
    designs = chosen_designs()
    sav = []
    for use in USES:
        key = USES[use][0]
        g = real_gap(use)
        fr, thr, g_meas = frac_at(use, g, acc)
        s = saving(use, designs[key], fr)
        whole = frac_at(use, g, acc, static_curve)[0]
        s.update(gap_s=round(g, 4), threshold=thr, sensitivity_gap_s=g_meas,
                 frac_whole_episode=round(whole, 4), t_saved_whole_episode=round(saving(use, designs[key], whole)[
                     "t_saved"], 4), design=designs[key]["s2_engine"], k=designs[key]["k"])
        s["go"] = bool(fr >= GO_FRAC and max(s["t_saved"], s["e_saved"]) >= GO_SAVING)
        fr_f, thr_f, _ = frac_at(use, g, acc_fixed)
        s_f = saving(use, designs[key], fr_f)
        s.update(threshold_fixed=thr_f, frac_static_fixed=round(fr_f, 4), t_saved_fixed=round(s_f["t_saved"], 4),
                 e_saved_fixed=round(s_f["e_saved"], 4),
                 go_fixed=bool(fr_f >= GO_FRAC and max(s_f["t_saved"], s_f["e_saved"]) >= GO_SAVING))
        for c in ("t_before_ms", "t_after_ms", "e_before_mj", "e_after_mj"):
            s[c] = round(s[c], 4)
        for c in ("t_saved", "e_saved"):
            s[c] = round(s[c], 4)
        sav.append(s)
        print(f"{use:22s} gap {g:.3f} s thr {thr} frac {fr:.3f}: time -{s['t_saved']:.1%}, energy -{s['e_saved']:.1%}"
              f" go {s['go']}", flush=True)
    _write(RES / "reuse_saving.csv", sav)
    fr_rows = []
    for use in [u for u in USES if USES[u][1] == "S2"]:
        key = USES[use][0]
        for k in RT.k_values(RT.MODELS[key]):
            row = chosen_designs(k=k).get(key)
            if row is None:
                continue
            fr_rows.append(fresher(use, row, acc))
            print("fresher", fr_rows[-1], flush=True)
    _write(RES / "fresher_s2.csv", fr_rows)
    n_go = sum(s["go"] for s in sav)
    verd = [{"idea": "B2", "rule": f"{s['use']}: >= {GO_FRAC:.0%} tokens reusable below the floor at the real gap "
                                   f"and >= {GO_SAVING:.0%} of the system's time or energy saved",
             "value": f"frac {s['frac_static']:.3f}, time -{s['t_saved']:.1%}, energy -{s['e_saved']:.1%}",
             "passes": s["go"]} for s in sav]
    verd.append({"idea": "B2", "rule": f"at least {GO_USES} of the {len(sav)} encoder uses pass",
                 "value": f"{n_go} of {len(sav)}", "passes": n_go >= GO_USES})
    n_go_f = sum(s["go_fixed"] for s in sav)
    verd.append({"idea": "B2", "rule": f"reported beside the rule: at least {GO_USES} of the {len(sav)} uses pass "
                                       f"with the fixed threshold in place of the floor",
                 "value": f"{n_go_f} of {len(sav)}", "passes": n_go_f >= GO_USES})
    _merge_verdicts(verd)
    print(f"B2 verdict: {n_go} of {len(sav)} uses pass -> {'go' if n_go >= GO_USES else 'no-go'}")


if __name__ == "__main__":
    main()
