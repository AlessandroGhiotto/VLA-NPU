#!/usr/bin/env python3
"""Calibrate the analytical cost model on one PyTorchSim configuration and validate it on the others (host).

Workload: SmolVLA's four stages as recorded op graphs (src/p2_workloads/record_smolvla.py), grouped into kernels
(src/p2_dse/kernels.py) and costed (src/p2_dse/cost_model.py) with PyTorchSim's tiling: the heuristic, or the
forced tiles of configs/pytorchsim/mapping_<stem>.json for the extmap configs, and PyTorchSim's free weight preload.
Reference: the part-1 instruction replays, results/<config>/torchsim_e2e/<stage>/timing/inst_{kernels,traffic}.csv
(cycles and DRAM bytes per kernel class). Hardware comes from TOGSim's startup lines (parse_togsim.hardware) and the
config's scratchpad size; the 2-core big NPU (timing_heuristic) is left out (the model has one array).

The six free parameters (cost_model.Params) are fitted on the CALIBRATE configurations only (the same 64x64 array
at 51.2 and 204.8 GB/s, so that compute and memory costs are separable), minimising the squared log error of the
per-stage, per-class cycles. Every other configuration is a validation point; the lane count (32, 128) and the
forced tiling are never seen by the fit.

  python3 src/p2_alignment/validate_stages.py
  -> configs/p2/cost_params.json, results/p2_alignment/stage_validation.csv (config x stage x class),
     results/p2_alignment/chunk_validation.csv (config: action-chunk ms and stage shares, model vs simulation)
"""
import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src" / "p2_dse"), str(REPO / "src" / "common")]
import cost_model as CM  # noqa: E402
import kernels as KM  # noqa: E402
import parse_togsim  # noqa: E402

WORK = REPO / "results" / "p2_workloads" / "smolvla"
OUT = REPO / "results" / "p2_alignment"
PARAMS = REPO / "configs" / "p2" / "cost_params.json"
STAGES = ["vision", "connector", "prefix", "denoise"]
MULT = {"vision": 3, "connector": 3, "prefix": 1, "denoise": 10}       # one action chunk
CALIBRATE = ["edge_64x64_lpddr5", "sweep_bw_64x64_ch16"]
VALIDATE = ["edge_32x32_lpddr5", "sweep_sa_128x128_spad4m", "sweep_bw_64x64_ch1", "extmap_64x64_ch1",
            "extmap_64x64_ch4"]
NAMES = ["eta", "eta_vec", "lat", "c_vec", "c_sm0", "overlap"]


def hardware(cfg):
    run = REPO / "results" / cfg / "torchsim_e2e" / "denoise" / "timing" / "replay.log"
    h = parse_togsim.hardware(run)
    yml = (REPO / "configs" / "pytorchsim" / f"{cfg}.yml").read_text()
    spl = int(re.search(r"^vpu_spad_size_kb_per_lane:\s*(\d+)", yml, re.M).group(1)) << 10
    tiles_file = REPO / "configs" / "pytorchsim" / f"mapping_{cfg}.json"
    tiles = json.loads(tiles_file.read_text()) if "external" in yml and tiles_file.exists() else {}
    return CM.Hardware(h["sa_dim"], spl, h["dram_gbs"], h["freq_mhz"] / 1e3, tiles=tiles, preload_free=True)


def simulated(cfg, stage):
    """class -> [cycles, kernels, MB] from the replay."""
    d = REPO / "results" / cfg / "torchsim_e2e" / stage / "timing"
    out, cls = defaultdict(lambda: [0, 0, 0.0]), {}
    for r in csv.DictReader(open(d / "inst_kernels.csv")):
        out[r["class"]][0] += int(r["cycles"])
        out[r["class"]][1] += 1
        cls[r["kernel"]] = r["class"]
    for r in csv.DictReader(open(d / "inst_traffic.csv")):
        out[cls[r["kernel"]]][2] += float(r["mb"])
    return out


def points(cfgs, stage_kernels):
    """[(cfg, stage, class, hw, kernels of that class, simulated [cycles, kernels, MB])]"""
    pts = []
    for cfg in cfgs:
        hw = hardware(cfg)
        for st in STAGES:
            sim = simulated(cfg, st)
            for cl in KM.CLASSES:
                ks = [k for k in stage_kernels[st] if k.cls == cl]
                if ks and sim[cl][0]:
                    pts.append((cfg, st, cl, hw, ks, sim[cl]))
    return pts


def model(pts, prm):
    return [CM.stage_cost(ks, hw, prm) for _, _, _, hw, ks, _ in pts]


def chunk_ratio(cfg, prm, stage_kernels):
    """model / simulated action-chunk time of one config."""
    hw = hardware(cfg)
    pts = points([cfg], stage_kernels)
    tot = defaultdict(lambda: [0, 0])
    for (_, st, _, _, _, sim), m in zip(pts, model(pts, prm)):
        tot[st][0] += round(m["cycles"])
        tot[st][1] += sim[0]
    return sum(MULT[st] * tot[st][0] for st in STAGES) / sum(MULT[st] * tot[st][1] for st in STAGES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fill", action="store_true",
                    help="part 3b: cost the exposed first-tile fill (Params.fill) and fit c_tile, the cycles per "
                         "GEMM / bmm tile iteration, as a seventh parameter")
    ap.add_argument("--params-out", type=Path, default=PARAMS)
    args = ap.parse_args()
    params_out = args.params_out if args.params_out.is_absolute() else REPO / args.params_out
    suffix = "_fill" if args.fill else ""
    stage_kernels = {st: KM.load_stage(WORK / f"ops_{st}.csv", WORK / "stages.json", st)[0] for st in STAGES}
    train = points(CALIBRATE, stage_kernels)

    def resid(x):
        prm = CM.Params(*x[:6], fill=args.fill, c_tile=x[6] if len(x) > 6 else 0.0)
        return [math.log(m["cycles"] / s[0]) for m, (*_, s) in zip(model(train, prm), train)]

    x0, lo, hi = [0.9, 0.7, 500, 1, 500, 0.5], [0.1, 0.1, 0, 0.01, 0, 0], [1, 1, 1e5, 100, 1e4, 1]
    if args.fill:
        x0, lo, hi = x0 + [300], lo + [0], hi + [1e4]
    fit = least_squares(resid, x0=x0, bounds=(lo, hi))
    prm = CM.Params(*fit.x[:6], fill=args.fill, c_tile=float(fit.x[6]) if args.fill else 0.0)
    params_out.parent.mkdir(parents=True, exist_ok=True)
    extra = {"fill": True, "c_tile": float(fit.x[6])} if args.fill else {}
    params_out.write_text(json.dumps({"calibrated_on": CALIBRATE, **dict(zip(NAMES, map(float, fit.x))), **extra},
                                     indent=1) + "\n")
    print("fitted on", CALIBRATE, ", ".join(f"{n}={v:.3g}" for n, v in zip(NAMES + ["c_tile"], fit.x)))

    rows = []
    pts = points(CALIBRATE + VALIDATE, stage_kernels)
    for (cfg, st, cl, hw, ks, sim), m in zip(pts, model(pts, prm)):
        rows.append({"config": cfg, "role": "calibration" if cfg in CALIBRATE else "validation", "stage": st,
                     "class": cl, "kernels_model": len(ks), "kernels_sim": sim[1],
                     "cycles_model": round(m["cycles"]), "cycles_sim": sim[0],
                     "mb_model": round(m["bytes"] / 1e6, 2), "mb_sim": round(sim[2], 2)})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"stage_validation{suffix}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # stage totals per config
    tot = defaultdict(lambda: [0, 0, 0.0, 0.0])
    for r in rows:
        t = tot[(r["config"], r["stage"])]
        t[0] += r["cycles_model"]
        t[1] += r["cycles_sim"]
        t[2] += r["mb_model"]
        t[3] += r["mb_sim"]
    print(f"{'config':26s} " + " ".join(f"{s:>16s}" for s in STAGES) + "   (model/sim: time, traffic)")
    errs = defaultdict(list)
    for cfg in CALIBRATE + VALIDATE:
        cells = []
        for st in STAGES:
            m, s, mb, sb = tot[(cfg, st)]
            cells.append(f"{m / s:6.2f} {mb / sb:5.2f}    ")
            errs[cfg in CALIBRATE].append(abs(m / s - 1))
        print(f"{cfg:26s} " + " ".join(f"{c:>16s}" for c in cells))
    v = np.array(errs[False])
    print(f"validation: stage time error mean {100 * v.mean():.1f}%, max {100 * v.max():.1f}%")

    chunk = []
    for cfg in CALIBRATE + VALIDATE:
        hw = hardware(cfg)
        r = {"config": cfg, "role": "calibration" if cfg in CALIBRATE else "validation"}
        for src, i in (("model", 0), ("sim", 1)):
            per = {st: MULT[st] * tot[(cfg, st)][i] / (hw.freq_ghz * 1e6) for st in STAGES}
            total = sum(per.values())
            r[f"chunk_ms_{src}"] = round(total, 1)
            for st in STAGES:
                r[f"{st}_pct_{src}"] = round(100 * per[st] / total, 1)
        chunk.append(r)
    with (OUT / f"chunk_validation{suffix}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(chunk[0]))
        w.writeheader()
        w.writerows(chunk)
    print(f"\n{'config':26s} {'chunk ms model/sim':>20s}   stage shares % model (sim)")
    for r in chunk:
        sh = "  ".join(f"{st[:3]} {r[f'{st}_pct_model']:4.1f} ({r[f'{st}_pct_sim']:4.1f})" for st in STAGES)
        print(f"{r['config']:26s} {r['chunk_ms_model']:9.1f} / {r['chunk_ms_sim']:<8.1f}  {sh}")
    print(f"wrote {params_out}, {(OUT / f'stage_validation{suffix}.csv').relative_to(REPO)}, "
          f"{(OUT / f'chunk_validation{suffix}.csv').relative_to(REPO)}")
    if args.fill:
        old = CM.load_params(PARAMS)
        fit6 = least_squares(lambda x: [math.log(m["cycles"] / s[0]) for m, (*_, s) in
                                        zip(model(train, CM.Params(*x, fill=True)), train)],
                             x0=x0[:6], bounds=(lo[:6], hi[:6]))
        nct = CM.Params(*fit6.x, fill=True)
        print("fill only (no c_tile):", ", ".join(f"{n}={v:.3g}" for n, v in zip(NAMES, fit6.x)))
        nct_out = params_out.with_name(params_out.stem + "_noctile.json")
        nct_out.write_text(json.dumps({"calibrated_on": CALIBRATE, **dict(zip(NAMES, map(float, fit6.x))),
                                       "fill": True, "c_tile": 0.0}, indent=1) + "\n")
        ref = REPO / "results" / "p3_mem" / "refit_fill.csv"
        ref.parent.mkdir(parents=True, exist_ok=True)
        with ref.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run", "err_old", "err_fill", "err_fill_ctile"])
            print(f"\n{'chunk error':26s} {'old':>8s} {'fill':>8s} {'fill+c_tile':>12s}")
            for cfg in CALIBRATE + VALIDATE:
                eo, ef, ec = (chunk_ratio(cfg, p, stage_kernels) - 1 for p in (old, nct, prm))
                w.writerow([cfg, f"{eo:.4f}", f"{ef:.4f}", f"{ec:.4f}"])
                print(f"{cfg:26s} {100 * eo:7.1f}% {100 * ef:7.1f}% {100 * ec:11.1f}%")


if __name__ == "__main__":
    main()
