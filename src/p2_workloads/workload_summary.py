#!/usr/bin/env python3
"""Workload table of the three VLAs per stage and per action chunk, from the recorded op graphs (host, stdlib).

  python3 src/p2_workloads/workload_summary.py  -> results/p2_workloads/workload_summary.csv

Per stage instance (fp32 recordings; bytes scale with the element size, so bf16 halves and int8 quarters them):
  GFLOP       2 x MACs of every GEMM, batched matmul and fused attention (QK^T and PV)
  weights MB  parameters the stage reads (each once)
  compulsory  weights + stage inputs + stage outputs: the DRAM traffic of a perfect (fully fused, infinite
              on-chip memory) execution; FLOP/B = GFLOP / compulsory
  act. MB     the largest intermediate tensor (what must fit on chip to avoid round trips)
  tokens      rows of the stage's main GEMMs (M of its most frequent GEMM shape)
"""
import csv
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / "results" / "p2_workloads"
MODELS = {"smolvla": "SmolVLA", "groot": "GR00T N1.7", "pi05": "π0.5", "robodual": "RoboDual", "ticvla": "TIC-VLA",
          "ticvla_lean": "TIC-VLA (130 CoT tokens, no K/V pass)"}   # π0.7 (pi07, pi07_min): tag p2a
SYSTEM = {"vision": "S2", "connector": "S2", "prefix": "S2", "adapter": "S2", "denoise": "S1"}


def bufs(s):
    for item in filter(None, s.split(";")):
        b, n = item.rsplit(":", 1)
        yield b, int(n)


def stage_stats(path, outputs):
    flops, weights, inputs, produced, largest, ms = 0, {}, {}, {}, 0, Counter()
    for r in csv.DictReader(open(path)):
        if r["kind"] == "gemm":
            M, N, K, b = int(r["M"]), int(r["N"]), int(r["K"]), int(r["batch"] or 1)
            flops += 2 * M * N * K * b
            if b == 1:
                ms[M] += 1
        elif r["kind"] == "attention":
            flops += 4 * int(r["B"]) * int(r["H"]) * int(r["L"]) * int(r["S"]) * int(r["E"])
        for b, n in bufs(r["ins"]):
            if b[0] == "W":
                weights[b] = max(weights.get(b, 0), n)
            elif b[0] == "I":
                inputs[b] = max(inputs.get(b, 0), n)
        for b, n in bufs(r["outs"]):
            produced[b] = max(produced.get(b, 0), n)
            largest = max(largest, n)
    out_bytes = sum(produced.get(b, 0) for b in set(outputs))
    w, i = sum(weights.values()), sum(inputs.values())
    return {"gflop": flops / 1e9, "weights_mb": w / 1e6, "compulsory_mb": (w + i + out_bytes) / 1e6,
            "act_mb": largest / 1e6, "tokens": ms.most_common(1)[0][0] if ms else ""}


def main():
    rows = []
    for key, name in MODELS.items():
        meta = json.load(open(WORK / key / "stages.json"))
        for stage, m in meta.items():
            if stage.startswith("_"):
                continue
            s = stage_stats(WORK / key / f"ops_{stage}.csv", m["outputs"])
            rows.append({"model": name, "stage": stage, "system": m.get("system") or SYSTEM[stage],
                         "per_chunk": m["multiplier"], **{k: round(v, 2) if isinstance(v, float) else v
                                                          for k, v in s.items()},
                         "flop_per_byte": round(s["gflop"] * 1e3 / s["compulsory_mb"], 1)})
    with (WORK / "workload_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'model':11s} {'stage':9s} sys  x  {'GFLOP':>8s} {'weights MB':>10s} {'compul. MB':>10s} "
          f"{'FLOP/B':>7s} {'act MB':>7s} tokens")
    for r in rows:
        print(f"{r['model']:11s} {r['stage']:9s} {r['system']:3s} {r['per_chunk']:2d} {r['gflop']:8.1f} "
              f"{r['weights_mb']:10.1f} {r['compulsory_mb']:10.1f} {r['flop_per_byte']:7.1f} {r['act_mb']:7.2f} "
              f"{r['tokens']}")
    print("\nper action chunk (fp32):  GFLOP  compulsory GB   [S2 | S1]")
    for name in MODELS.values():
        tot = {s: [0.0, 0.0] for s in ("S2", "S1")}
        for r in rows:
            if r["model"] == name:
                tot[r["system"]][0] += r["per_chunk"] * r["gflop"]
                tot[r["system"]][1] += r["per_chunk"] * r["compulsory_mb"] / 1e3
        print(f"  {name:11s} S2 {tot['S2'][0]:9.0f} GFLOP {tot['S2'][1]:6.2f} GB | "
              f"S1 {tot['S1'][0]:7.0f} GFLOP {tot['S1'][1]:6.2f} GB")
    print(f"wrote {(WORK / 'workload_summary.csv').relative_to(REPO)}")


if __name__ == "__main__":
    main()
