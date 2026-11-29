#!/usr/bin/env python3
"""Generator of tests/data/p3b_ref_kernels.json: per-kernel cycles and bytes of the part-3a cost model (cost_model.py
as of commit 6331758, before the part-3b fill / per-buffer changes). Run only against that unmodified cost model:
the fixture is the reference of test_off_reproduces_3a in tests/test_p3_mem_cost.py."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "p3_quant"), str(ROOT / "src" / "p2_dse"), str(ROOT / "src" / "common")]
import cost_model as CM  # noqa: E402
import dse_quant as DQ  # noqa: E402
import stages as ST  # noqa: E402

MODELS = ("pi05", "robodual")
SCHEMES = ("W8A8 static attn-int8 rescale-vector", "bf16")
HW = ((64, 64), (32, 256))      # (N, scratchpad KB)
POLICIES = ("heuristic", "min_traffic")

out = {}
prm = CM.load_params()
for m in MODELS:
    for s in SCHEMES:
        stg = ST.stage_kernels_q(m, s)
        for n, kb in HW:
            for pol in POLICIES:
                hw = CM.Hardware(n, kb << 10, 51.2, 1.0, DQ.elem_bytes(s), pol, {}, False)
                for st, (ks, _) in stg.items():
                    out[f"{m}|{s}|{n}x{kb}|{pol}|{st}"] = [
                        [c["cycles"], c["bytes"]] for c in (CM.kernel_cost(k, hw, prm) for k in ks)]
Path(__file__).with_name("p3b_ref_kernels.json").write_text(json.dumps(out))
print(len(out), "stage entries,", sum(len(v) for v in out.values()), "kernels")
