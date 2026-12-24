#!/usr/bin/env python3
"""Cost model against every PyTorchSim run available (host, needs scipy: ~/miniconda3/bin/python3).

Data:
  smolvla   the part-1 SmolVLA stage runs with an instruction replay (results/<cfg>/torchsim_e2e/<stage>/timing),
            one point per (config, stage, kernel class), as in validate_stages.py
  spot      every finished spot-layer run of GR00T and π0.7 (results/<cfg>/p2_spot/<layer>, spot_layers.py),
            one point per run: its total cycles (PyTorchSim's kernel names fuse some GEMMs into norm kernels, so the
            classes do not line up; the totals do)
Each point's error is log(model / PyTorchSim). Fits minimise the sum of squared errors over the training points
(same starting point and bounds as validate_stages.py).

Experiments:
  current          the parameters in configs/p2/cost_params.json (fitted on two SmolVLA runs)
  smolvla-only     fit on all SmolVLA runs, test on every spot run (models never seen by the fit)
  all              fit on everything (in-sample)
  leave-one-config-out   for each hardware config: fit on all points of the other configs, predict that config
  leave-one-model-out    for each model (SmolVLA, GR00T, π0.7): fit on the others, predict that model

  python3 src/p2_alignment/validate_all.py [--write-params '7 params']
  -> results/p2_alignment/validate_all.csv (one row per point and experiment), summary on stdout;
     --write-params stores that variant's "all" fit in configs/p2/cost_params_all.json (the DSE reads
     configs/p2/cost_params.json unless COST_PARAMS points elsewhere)
Variants: "6 params" (one fixed latency for every kernel) and "7 params" (a separate fixed latency lat_vec for the
kernels that do not use the array).
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "src" / "p2_dse"), str(REPO / "src" / "common"), str(REPO / "src" / "p2_workloads")]
import cost_model as CM  # noqa: E402
import kernels as KM  # noqa: E402
import parse_togsim  # noqa: E402
import spot_layers as S  # noqa: E402
import validate_stages as V  # noqa: E402

OUT = REPO / "results" / "p2_alignment"
X0 = [0.9, 0.7, 500, 1, 500, 0.5, 500, 0.6, 0.1]
BOUNDS = ([0.1, 0.1, 0, 0.01, 0, 0, 0, 0.05, 0], [1, 1, 1e5, 100, 1e4, 1, 1e5, 1, 1])
VARIANTS = {"6 params": 6,                 # one fixed latency for every kernel (validate_stages.py's model)
            "7 params": 7,                 # + lat_vec: separate fixed latency for kernels that do not use the array
            "8 params": 8,                 # + eta_copy: separate DRAM efficiency for copy kernels
            "6 + serial": (6, "serial")}   # + serial: part of the shorter of compute and DRAM time not overlapped
NAMES = V.NAMES + ["lat_vec", "eta_copy", "serial"]


def model_of(layer):
    names = {"groot": "GR00T", "pi07": "π0.7", "pi05": "π0.5", "robodual": "RoboDual", "ticvla": "TIC-VLA"}
    return next((n for p, n in names.items() if layer.startswith(p)), "SmolVLA")


DESIGN_CHUNKS = {"p2d_smolvla": {"vision": "p2d_smolvla_s2", "connector": "p2d_smolvla_s2",
                                 "prefix": "p2d_smolvla_s2", "denoise": "p2d_smolvla_s1"}}   # S2 / S1 clocks


def smolvla_stages():
    """{config: [stages with an instruction replay]}; timing_heuristic (2 cores) is left out: the model has one array."""
    out = {}
    for c in sorted(REPO.glob("results/*/torchsim_e2e/*/timing/inst_kernels.csv")):
        cfg, st = c.parents[3].name, c.parents[1].name
        if cfg != "timing_heuristic" and st in V.STAGES:
            out.setdefault(cfg, []).append(st)
    return out


def smolvla_hardware(cfg, stage):
    """validate_stages.hardware, from the replay of a given stage (some design configs have no denoise run)."""
    import re
    h = parse_togsim.hardware(REPO / "results" / cfg / "torchsim_e2e" / stage / "timing" / "replay.log")
    yml = (REPO / "configs" / "pytorchsim" / f"{cfg}.yml").read_text()
    spl = int(re.search(r"^vpu_spad_size_kb_per_lane:\s*(\d+)", yml, re.M).group(1)) << 10
    tiles_file = REPO / "configs" / "pytorchsim" / f"mapping_{cfg}.json"
    tiles = json.loads(tiles_file.read_text()) if "external" in yml and tiles_file.exists() else {}
    return CM.Hardware(h["sa_dim"], spl, h["dram_gbs"], h["freq_mhz"] / 1e3, tiles=tiles, preload_free=True)


class Point:
    """One comparison: the kernels to cost (on one hardware) and the simulated cycles.

    The parameter-independent part of cost_model.kernel_cost (GEMM compute, bytes, attention tile pairs and their
    array cycles, vector lane-ops per lane) is computed once, so a fit evaluates in numpy; `exact` checks it."""
    def __init__(self, source, config, name, group, ks, hw, sim, dtype="fp32"):
        self.source, self.config, self.name, self.group, self.sim = source, config, name, group, sim
        self.model = model_of(name) if source == "spot" else "SmolVLA"
        self.dtype, self.ks, self.hw, self.artifact = dtype, ks, hw, False
        unit = CM.Params(1, 1, 0, 1, 0, 0)
        kind, fixed, pairs, arr, lane, byts = [], [], [], [], [], []
        for k in ks:
            c = CM.kernel_cost(k, hw, unit)
            byts.append(c["bytes"] / hw.bytes_per_cycle)
            if k.kind == "attention":
                d, ln = k.dims, hw.lanes
                n = d["B"] * d["H"] * math.ceil(d["L"] / ln) * math.ceil(d["S"] / ln)
                a = (CM.mapping.ws_cycles(ln, ln, d["E"], ln, ln, double_buffer=False)
                     + CM.mapping.ws_cycles(d["E"], ln, ln, ln, ln, double_buffer=False))
                kind.append(1); fixed.append(0); pairs.append(n); arr.append(a); lane.append(0)
            elif k.kind in ("gemm", "bmm"):
                kind.append(0); fixed.append(c["compute"]); pairs.append(0); arr.append(0); lane.append(0)
            else:
                kind.append(2 if k.kind in ("vector", "copy") else 3); fixed.append(0); pairs.append(0); arr.append(0)
                lane.append((k.elem + k.trans) / hw.lanes)
        self.kind, self.fixed, self.pairs, self.arr, self.lane, self.mem = map(np.array, (kind, fixed, pairs, arr,
                                                                                        lane, byts))
        self.vec_eta = np.isin(self.kind, (2,))
        self.copy = np.array([k.kind == "copy" for k in ks])

    def cycles(self, prm):
        att = self.pairs * (self.arr + prm.c_sm0 - prm.overlap * np.minimum(self.arr, prm.c_sm0))
        comp = np.where(self.kind == 1, att, np.where(self.kind >= 2, prm.c_vec * self.lane, self.fixed))
        eta = np.where(self.vec_eta, prm.eta_vec, prm.eta)
        if prm.eta_copy is not None:
            eta = np.where(self.copy, prm.eta_copy, eta)
        lat = np.where(self.kind >= 2, prm.lat if prm.lat_vec is None else prm.lat_vec, prm.lat)
        mem = self.mem / eta
        hidden = 0.0 if prm.serial is None else prm.serial * np.minimum(comp, mem)
        return float((np.maximum(comp, mem) + hidden + lat).sum())

    def exact(self, prm):
        return sum(CM.kernel_cost(k, self.hw, prm)["cycles"] for k in self.ks)


def artifact(d):
    """A run with a kernel that rewrites DRAM lines it already wrote for most of its writes (a transposed or strided
    store issued element by element) and that takes more than 10% of the run: PyTorchSim's code generation, not
    the hardware (spot_layers.py pi07_expert). Such runs are compared but not fitted."""
    f = d / "inst_kernels.csv"
    if not f.exists():
        return False
    rows = list(csv.DictReader(open(f)))
    total = sum(int(r["cycles"]) for r in rows)
    return any(int(r["wr_rewrites"]) > 0.5 * int(r["wr_requests"]) and int(r["cycles"]) > 0.1 * total for r in rows)


def load_points():
    pts = []
    sk = {st: KM.load_stage(V.WORK / f"ops_{st}.csv", V.WORK / "stages.json", st)[0] for st in V.STAGES}
    for cfg, stages in smolvla_stages().items():
        for st in stages:
            hw = smolvla_hardware(cfg, st)
            sim = V.simulated(cfg, st)
            for cl in KM.CLASSES:
                ks = [k for k in sk[st] if k.cls == cl]
                if ks and sim[cl][0]:
                    p = Point("smolvla", cfg, f"{st}/{cl}", st, ks, hw, sim[cl][0])
                    p.freq = hw.freq_ghz
                    pts.append(p)
    for d, meta in S.spot_runs():
        if artifact(d):
            print(f"  not fitted: {d.parent.parent.name}/{d.name} (PyTorchSim stores a kernel element by element)")
        hw = S.spot_hardware(d, meta)
        ks = KM.group(KM.load_ops(d / "ops.csv"), meta["outputs"])
        sim = parse_togsim.parse_log(d / "stdout.log")["cycles"]
        p = Point("spot", d.parent.parent.name, d.name, d.name, ks, hw, sim, meta.get("dtype", "fp32"))
        p.artifact = artifact(d)
        pts.append(p)
    return pts


def fit(train, n=6):
    """n: number of leading parameters (6, 7, 8), or (6, name) for the six plus one named extra parameter."""
    train = [p for p in train if not p.artifact and not p.config.startswith("p2d_")]     # design checks: never fitted
    idx = list(range(n)) if isinstance(n, int) else list(range(n[0])) + [NAMES.index(n[1])]

    def params(x):
        full = [None] * len(NAMES)
        for i, v in zip(idx, x):
            full[i] = v
        return CM.Params(*full)

    def resid(x):
        prm = params(x)
        return [math.log(p.cycles(prm) / p.sim) for p in train]
    x = least_squares(resid, x0=[X0[i] for i in idx], bounds=([BOUNDS[0][i] for i in idx], [BOUNDS[1][i] for i in idx])).x
    return params(x)


def chunk_configs(pts, designs=False):
    """Configs with all four SmolVLA stages (designs=True: the design chunks instead)."""
    have = defaultdict(set)
    for p in pts:
        if p.source == "smolvla":
            have[p.config].add(p.group)
    if designs:
        return sorted(d for d, m in DESIGN_CHUNKS.items() if all(st in have[c] for st, c in m.items()))
    return sorted(c for c, st in have.items() if st == set(V.STAGES) and not c.startswith("p2d_"))


def chunk_ratio(pts, cfg, prm):
    """Action-chunk time, model / PyTorchSim (stages at their own clock for a design chunk)."""
    where = DESIGN_CHUNKS.get(cfg)
    m = s = 0.0
    for p in pts:
        if p.source == "smolvla" and (p.config == cfg if where is None else where.get(p.group) == p.config):
            m += V.MULT[p.group] * p.cycles(prm) / p.freq
            s += V.MULT[p.group] * p.sim / p.freq
    return m / s


def summary(label, ratios):
    e = np.abs(np.log(np.array(ratios)))
    r = np.array(ratios)
    print(f"  {label:44s} n={len(r):3d}  median |err| {100 * (np.exp(np.median(e)) - 1):5.1f}%  "
          f"within 10%: {np.mean(np.abs(r - 1) <= 0.10):4.0%}  within 20%: {np.mean(np.abs(r - 1) <= 0.20):4.0%}  "
          f"range {r.min():.2f}-{r.max():.2f}")


def fmt(prm):
    return ", ".join(f"{n}={getattr(prm, n):.3g}" for n in NAMES if getattr(prm, n) is not None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-params", choices=list(VARIANTS), help="store this variant's fit on all points")
    a = ap.parse_args()
    pts = load_points()
    chk = CM.load_params()
    assert all(abs(p.cycles(chk) / p.exact(chk) - 1) < 1e-9 for p in pts), "fast evaluation differs from kernel_cost"
    smol = [p for p in pts if p.source == "smolvla" and not p.config.startswith("p2d_")]
    spot = [p for p in pts if p.source == "spot" and not p.config.startswith("p2d_")]
    cfgs = sorted({p.config for p in pts if not p.config.startswith("p2d_")})
    print(f"{len(smol)} SmolVLA stage-class points on {len({p.config for p in smol})} configs, "
          f"{len(spot)} spot runs on {len({p.config for p in spot})} configs")

    rows = []
    chunks = []
    preds = {}
    fits = {}
    for variant, n in VARIANTS.items():
        print(f"\n======== {variant} ========")

        def record(exp, prm, subset):
            for p in subset:
                m = p.cycles(prm)
                preds[(exp, id(p))] = m
                rows.append({"variant": variant, "experiment": exp, "source": p.source, "model": p.model, "config": p.config,
                             "point": p.name, "dtype": p.dtype, "cycles_model": round(m), "cycles_sim": p.sim,
                             "ratio": round(m / p.sim, 3), "fitted": not p.artifact})

        exps = {"current": CM.load_params()} if n == 6 else {}
        exps["smolvla-only"] = fit(smol, n)
        exps["all"] = fit(pts, n)
        for e, prm in exps.items():
            record(e, prm, pts)
            print(f"\n[{e}] {fmt(prm)}")
            smol_chunks = [chunk_ratio(pts, c, prm) for c in chunk_configs(pts)]
            chunks += [{"variant": variant, "experiment": e, "config": c, "ratio": round(r, 4)}
                       for c, r in zip(chunk_configs(pts), smol_chunks)]
            summary("SmolVLA action chunk, per config", smol_chunks)
            for mdl in ("GR00T", "π0.7"):
                summary(f"{mdl} spot runs (fp32), totals",
                        [preds[(e, id(p))] / p.sim for p in spot if p.model == mdl and p.dtype == "fp32" and not p.artifact])
            art = [f"{p.config}/{p.name} {preds[(e, id(p))] / p.sim:.2f}" for p in spot if p.artifact]
            if art:
                print("  not fitted (element-by-element store):", ", ".join(art))
            summary("spot runs fp16, totals", [preds[(e, id(p))] / p.sim for p in spot if p.dtype == "fp16" and not p.artifact] or [1])

        print("\n[leave-one-config-out] fit on every other config, predict the held-out one")
        loco = []
        for c in cfgs:
            prm = fit([p for p in pts if p.config != c], n)
            held = [p for p in pts if p.config == c]
            record("leave-one-config-out", prm, held)
            rs = [preds[("leave-one-config-out", id(p))] / p.sim for p in held if p.source == "spot" and not p.artifact]
            ch = chunk_ratio(pts, c, prm) if c in chunk_configs(pts) else None
            if ch:
                chunks.append({"variant": variant, "experiment": "leave-one-config-out", "config": c,
                               "ratio": round(ch, 4)})
            loco += rs
            print(f"  {c:28s} " + (f"SmolVLA chunk {ch:5.2f}  " if ch else " " * 20)
                  + (f"spot {min(rs):.2f}-{max(rs):.2f} (n={len(rs)})" if rs else ""))
        summary("all held-out spot runs", loco)

        print("\n[leave-one-model-out] fit on the other models, predict the held-out one")
        for mdl in ("SmolVLA", "GR00T", "π0.7"):
            prm = fit([p for p in pts if p.model != mdl], n)
            held = [p for p in pts if p.model == mdl]
            record("leave-one-model-out", prm, held)
            if mdl == "SmolVLA":
                lomo = {c: chunk_ratio(pts, c, prm) for c in chunk_configs(pts)}
                chunks += [{"variant": variant, "experiment": "leave-one-model-out", "config": c, "ratio": round(r, 4)}
                           for c, r in lomo.items()]
                summary("SmolVLA chunk per config (fit on GR00T + π0.7)", list(lomo.values()))
            else:
                summary(f"{mdl} spot totals (fit on the others)",
                        [preds[("leave-one-model-out", id(p))] / p.sim for p in held if not p.artifact])
            print(f"    {fmt(prm)}")

        design = [p for p in pts if p.config.startswith("p2d_")]
        if design:
            print("\n[chosen designs] int8 designs run in fp32 with the same elements per cycle and per scratchpad "
                  "(never fitted)")
            for e in exps:
                record(f"design check, {e} fit", exps[e], design)
                rs = [f"{p.config.replace('p2d_', '')}/{p.name} {preds[(f'design check, {e} fit', id(p))] / p.sim:.2f}"
                      for p in design if p.source == "spot"]
                print(f"  {e:13s} " + ", ".join(rs))
                if "p2d_smolvla" in chunk_configs(pts, designs=True):
                    r = chunk_ratio(pts, "p2d_smolvla", exps[e])
                    chunks.append({"variant": variant, "experiment": f"design check, {e} fit", "config": "p2d_smolvla",
                                   "ratio": round(r, 4)})
                    print(f"  {'':13s} SmolVLA design, whole chunk {r:.2f}")
        fits[variant] = exps["all"]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "validate_all.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (OUT / "validate_all_chunks.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(chunks[0]))
        w.writeheader()
        w.writerows(chunks)
    print(f"\nwrote {(OUT / 'validate_all.csv').relative_to(REPO)}, validate_all_chunks.csv")
    if a.write_params:
        prm = fits[a.write_params]
        dest = V.PARAMS.with_name("cost_params_all.json")
        dest.write_text(json.dumps({"calibrated_on": f"all SmolVLA stage runs and spot runs ({len(pts)} points, "
                                        f"validate_all.py, {a.write_params})",
                                        **{n: float(getattr(prm, n)) for n in NAMES if getattr(prm, n) is not None}},
                                       indent=1) + "\n")
        print(f"wrote {dest.relative_to(REPO)}")


if __name__ == "__main__":
    main()
