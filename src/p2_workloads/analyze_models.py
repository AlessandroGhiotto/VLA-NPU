#!/usr/bin/env python3
"""Part-1-style characterisation of the three VLAs on one reference edge NPU, with the cost model (host, stdlib).

Reference NPU: part 1's edge 64x64 (one 64x64 WS array, 64 vector lanes, 4 MB scratchpad, 1 GHz, LPDDR5 x4 =
51.2 GB/s), fp32, PyTorchSim's heuristic tiling, and a physical weight preload (max(T, R) per fold). The parameters
are the calibrated ones (configs/p2/cost_params.json). Every stage is costed kernel by kernel
(src/p2_dse/kernels.py + cost_model.kernel_breakdown), so the views of part 1 can be rebuilt for any model:
where the chunk goes (kernel classes), the kernel timeline, where the time goes (array / vector / exposed DRAM /
per-kernel latency) and where the traffic comes from (compulsory / round trips / tiling re-reads).

  python3 src/p2_workloads/analyze_models.py
  -> results/p2_workloads/analysis_classes.csv  (model x stage x kernel class, one stage instance)
     results/p2_workloads/analysis_stages.csv   (model x stage: time and traffic split, ideal roofline time)
     results/p2_workloads/<model>/timeline.csv  (kernel sequence of one action chunk)
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src" / "p2_dse"), str(REPO / "src" / "common")]
import cost_model as CM  # noqa: E402
import kernels as KM  # noqa: E402

WORK = REPO / "results" / "p2_workloads"
MODELS = {"smolvla": "SmolVLA", "groot": "GR00T N1.7", "pi05": "π0.5", "robodual": "RoboDual", "ticvla": "TIC-VLA",
          "ticvla_lean": "TIC-VLA (130 CoT tokens, no K/V pass)"}   # π0.7 (pi07, pi07_min): tag p2a
SYSTEM = {"vision": "S2", "connector": "S2", "prefix": "S2", "adapter": "S2", "denoise": "S1"}
HW = CM.Hardware(lanes=64, spad_per_lane=64 << 10, bw_gbs=51.2, freq_ghz=1.0, elem_bytes=4, policy="heuristic",
                 preload_free=False)
PEAK_FLOPS = 2 * HW.lanes * HW.lanes * HW.freq_ghz * 1e9
FIELDS = ["cycles", "array", "vector", "exposed", "lat", "bytes", "compulsory", "roundtrip", "reread"]


def stages(key):
    meta = json.load(open(WORK / key / "stages.json"))
    return {s: m for s, m in meta.items() if not s.startswith("_")}


def main():
    prm = CM.load_params()
    summary = {r["model"] + "/" + r["stage"]: r for r in csv.DictReader(open(WORK / "workload_summary.csv"))}
    cls_rows, stage_rows = [], []
    for key, name in MODELS.items():
        timeline = []
        for stage, m in stages(key).items():
            ks = KM.group(KM.load_ops(WORK / key / f"ops_{stage}.csv"), m["outputs"])
            per_cls = defaultdict(lambda: dict.fromkeys(FIELDS + ["kernels"], 0.0))
            tot = dict.fromkeys(FIELDS, 0.0)
            for i, k in enumerate(ks):
                b = CM.kernel_breakdown(k, HW, prm)
                for f in FIELDS:
                    per_cls[k.cls][f] += b[f]
                    tot[f] += b[f]
                per_cls[k.cls]["kernels"] += 1
                timeline.append({"stage": stage, "kernel": i, "class": k.cls, "cycles": round(b["cycles"])})
            for cl, v in per_cls.items():
                cls_rows.append({"model": name, "stage": stage, "per_chunk": m["multiplier"], "class": cl,
                                 "kernels": int(v["kernels"]), "ms": round(v["cycles"] / (HW.freq_ghz * 1e6), 4),
                                 **{f"{f}_ms": round(v[f] / (HW.freq_ghz * 1e6), 4)
                                    for f in ("array", "vector", "exposed", "lat")},
                                 **{f"{f}_mb": round(v[f] / 1e6, 3)
                                    for f in ("bytes", "compulsory", "roundtrip", "reread")}})
            w = summary[f"{name}/{stage}"]
            gflop, comp_mb = float(w["gflop"]), float(w["compulsory_mb"])
            ideal_compute = gflop * 1e9 / PEAK_FLOPS * 1e3
            ideal_mem = comp_mb * 1e6 / (HW.bw_gbs * 1e9) * 1e3
            stage_rows.append({"model": name, "stage": stage, "system": m.get("system") or SYSTEM[stage],
                               "per_chunk": m["multiplier"], "kernels": len(ks), "gflop": gflop,
                               "ms": round(tot["cycles"] / (HW.freq_ghz * 1e6), 3),
                               **{f"{f}_ms": round(tot[f] / (HW.freq_ghz * 1e6), 3)
                                  for f in ("array", "vector", "exposed", "lat")},
                               **{f"{f}_mb": round(tot[f] / 1e6, 2)
                                  for f in ("bytes", "compulsory", "roundtrip", "reread")},
                               "ideal_compute_ms": round(ideal_compute, 3), "ideal_mem_ms": round(ideal_mem, 3),
                               "ideal_ms": round(max(ideal_compute, ideal_mem), 3),
                               "compulsory_roofline_mb": comp_mb})
        with (WORK / key / "timeline.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(timeline[0]))
            wr.writeheader()
            wr.writerows(timeline)
    for fname, rows in (("analysis_classes.csv", cls_rows), ("analysis_stages.csv", stage_rows)):
        with (WORK / fname).open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)

    print(f"reference NPU: 64x64, 4 MB, 51.2 GB/s, fp32, heuristic tiling, physical preload\n")
    print(f"{'model':11s} {'stage':9s} {'x':>2s} {'ms':>9s} {'ideal':>8s} {'array%':>6s} {'vec%':>5s} {'DRAM%':>6s} "
          f"{'lat%':>5s} {'MB':>8s} {'compul':>7s} {'rtrip':>7s} {'reread':>7s}")
    for r in stage_rows:
        t = r["ms"]
        print(f"{r['model']:11s} {r['stage']:9s} {r['per_chunk']:2d} {t:9.1f} {r['ideal_ms']:8.1f} "
              f"{100 * r['array_ms'] / t:6.0f} {100 * r['vector_ms'] / t:5.0f} {100 * r['exposed_ms'] / t:6.0f} "
              f"{100 * r['lat_ms'] / t:5.0f} {r['bytes_mb']:8.0f} {r['compulsory_mb']:7.0f} {r['roundtrip_mb']:7.0f} "
              f"{r['reread_mb']:7.0f}")
    print("\nper action chunk:")
    for name in MODELS.values():
        rs = [r for r in stage_rows if r["model"] == name]
        tot = sum(r["per_chunk"] * r["ms"] for r in rs)
        s2 = sum(r["per_chunk"] * r["ms"] for r in rs if r["system"] == "S2")
        ideal = sum(r["per_chunk"] * r["ideal_ms"] for r in rs)
        print(f"  {name:11s} {tot:9.0f} ms (S2 {s2:8.0f}, S1 {tot - s2:7.0f})   roofline ideal {ideal:8.0f} ms")


if __name__ == "__main__":
    main()
