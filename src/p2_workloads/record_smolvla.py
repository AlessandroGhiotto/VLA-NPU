#!/usr/bin/env python3
"""Op-level data flow of SmolVLA's four stages, exactly the modules the part-1 PyTorchSim runs simulated (container).

Builds each stage with smolvla_e2e.build (real checkpoint weights, fp32, CPU) and records it with
src/common/record_ops.py under npu_context(), so the vision attention is one fused SDPA op as on the NPU.

  python src/p2_workloads/record_smolvla.py
  -> results/p2_workloads/smolvla/ops_<stage>.csv, stages.json (multiplier, output buffers per stage)
"""
import csv
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src" / "p1_profiling"), str(REPO / "src" / "common")]
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402

import record_ops  # noqa: E402
import smolvla_e2e as E  # noqa: E402
import smolvla_phases as P  # noqa: E402

OUT = REPO / "results" / "p2_workloads" / "smolvla"


def main():
    torch.manual_seed(0)
    policy = P.load_policy()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    for stage in E.STAGES:
        mod, args, mult = E.build(stage, policy)
        with P.npu_context():
            rows, outs = record_ops.record(mod.eval(), args)
        with (OUT / f"ops_{stage}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        meta[stage] = {"multiplier": mult, "outputs": outs}
        kinds = {}
        for r in rows:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        print(f"{stage:10s} {len(rows):5d} ops {kinds}")
    (OUT / "stages.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
