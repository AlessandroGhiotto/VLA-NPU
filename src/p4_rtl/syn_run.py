"""Run ORFS (OpenROAD-flow-scripts, Docker image openroad/orfs:latest) on the tile RTL for ASAP7 (part 4 Track A,
Task 11).

  syn_run.py --design ws_core rescale_lane --n 4 8 16 [--stop synth|grt|finish] [--synth-only] [--mem-gb 5]
             [--force]

Configs: hw/syn/asap7/<design>/config.mk (slang frontend, clock 1000 ps in constraint.sdc). ws_core keeps the PE,
the array and acc_buf as modules (the synthesis report gives their areas); acc_buf is built from ORFS
fakeregfile_64x64 macros (hw/syn/asap7/acc_buf_regfile.sv), so place and route has a physical memory while its
cost for the DSE comes from CACTI (Task 13). rescale_lane is one lane and does not depend on N (run with n = 1).
Each run: hw/syn/runs/asap7_<design>_n<n>/ (gitignored) = ORFS WORK_HOME (logs/, reports/, results/, objects/)
plus meta.json (return code, seconds, stage). The container runs as the host user with a memory limit, one run at
a time. Then run syn_parse.py.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HW = ROOT / "hw"
RUNS = HW / "syn" / "runs"
IMAGE = "openroad/orfs:latest"


STAGES = ["synth", "grt", "finish"]


def run_one(design: str, n: int, stop: str, gb: float, force: bool = False) -> dict:
    """ORFS up to make target `stop` (synth, grt = global route, finish); make resumes from finished stages."""
    run = RUNS / f"asap7_{design}_n{n}"
    meta_p = run / "meta.json"
    if meta_p.exists() and not force:
        meta = json.loads(meta_p.read_text())
        if meta.get("rc") == 0 and STAGES.index(meta.get("stage", "synth")) >= STAGES.index(stop):
            return meta
    run.mkdir(parents=True, exist_ok=True)
    target = stop
    work = f"/work/hw/syn/runs/{run.name}"
    inner = ("source /OpenROAD-flow-scripts/env.sh > /dev/null && cd /OpenROAD-flow-scripts/flow && "
             f"make DESIGN_CONFIG=/work/hw/syn/asap7/{design}/config.mk WORK_HOME={work} TILE_N={n} "
             f"NUM_CORES=4 {target}")
    cmd = ["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
           f"--memory={gb}g", f"--memory-swap={gb}g", "--cpus=4", "-v", f"{HW}:/work/hw", IMAGE,
           "bash", "-c", inner]
    t0 = time.time()
    with open(run / "flow.log", "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    meta = {"design": design, "n": n, "rc": rc, "seconds": round(time.time() - t0, 1), "stage": stop}
    meta_p.write_text(json.dumps(meta, indent=1))
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", nargs="+", choices=["ws_core", "rescale_lane"], default=["ws_core"])
    ap.add_argument("--n", nargs="+", type=int, default=[4, 8, 16])
    ap.add_argument("--stop", choices=STAGES, default="finish")
    ap.add_argument("--synth-only", action="store_true", help="same as --stop synth")
    ap.add_argument("--mem-gb", type=float, default=5.0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    for d in a.design:
        for n in ([1] if d == "rescale_lane" else a.n):
            print(run_one(d, n, "synth" if a.synth_only else a.stop, a.mem_gb, a.force), flush=True)


if __name__ == "__main__":
    main()
