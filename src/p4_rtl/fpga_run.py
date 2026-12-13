"""Run the open FPGA flow on the tile RTL (part 4 Track A, Task 10).

  fpga_run.py --family ecp5|xilinx --design ws_core ws_tile --n 4 8 16 [--mem-gb 4] [--force]

Yosys (with the slang frontend) reads hw/rtl/*.sv and hw/fpga/fpga_wrap.sv through the template hw/fpga/ws_core.ys.
  ecp5    synth_ecp5, then nextpnr-ecp5 --85k --package CABGA381 --freq 100 (LFE5U-85F, the largest ECP5, a reference
          device; no board), --timing-allow-fail so the report is written when 100 MHz is not met.
  xilinx  synth_xilinx -family xcup, then stat (resource counts only).
Each run goes to hw/fpga/runs/<family>_<design>_n<n>/ (gitignored): synth.ys, yosys.log, stat.txt, report.json,
pnr.log, meta.json (return codes, seconds). Runs are sequential and each tool's address space is capped at --mem-gb
(the laptop has 15 GB). Tools come from external/oss-cad-suite/bin. Then run fpga_parse.py.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "hw" / "fpga" / "runs"
BIN = ROOT / "external" / "oss-cad-suite" / "bin"
DESIGNS = {"ws_core": 0, "ws_tile": 1}


def _limit(gb: float):
    def f():
        b = int(gb * 2 ** 30)
        resource.setrlimit(resource.RLIMIT_AS, (b, b))
    return f


def _run(cmd, cwd: Path, gb: float, log: Path) -> tuple[int, float]:
    env = dict(os.environ, PATH=f"{BIN}:{os.environ.get('PATH', '')}")
    t0 = time.time()
    with open(log, "a") as f:
        rc = subprocess.call(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, preexec_fn=_limit(gb))
    return rc, round(time.time() - t0, 1)


def run_one(family: str, design: str, n: int, gb: float, force: bool = False) -> dict:
    run = RUNS / f"{family}_{design}_n{n}"
    if (run / "meta.json").exists() and not force:
        return json.loads((run / "meta.json").read_text())
    run.mkdir(parents=True, exist_ok=True)
    for f in run.iterdir():
        f.unlink()
    synth = ("synth_ecp5 -top fpga_wrap -json w.json" if family == "ecp5"
             else "synth_xilinx -family xcup -top fpga_wrap")
    ys = (ROOT / "hw" / "fpga" / "ws_core.ys").read_text()
    ys = ys.replace("{N}", str(n)).replace("{DESIGN}", str(DESIGNS[design]))
    ys = ys.replace("{RTL}", str(ROOT / "hw" / "rtl")).replace("{SYNTH}", synth)
    (run / "synth.ys").write_text(ys)
    meta = {"family": family, "design": design, "n": n}
    meta["synth_rc"], meta["synth_s"] = _run(["yosys", "-m", "slang", "-q", "-l", "yosys.log", "synth.ys"],
                                             run, gb, run / "yosys.out")
    if family == "ecp5" and meta["synth_rc"] == 0:
        meta["pnr_rc"], meta["pnr_s"] = _run(
            ["nextpnr-ecp5", "--85k", "--package", "CABGA381", "--freq", "100", "--timing-allow-fail",
             "--lpf-allow-unconstrained", "--seed", "1", "--json", "w.json", "--report", "report.json",
             "-q", "-l", "pnr.log"], run, gb, run / "pnr.out")
        (run / "w.json").unlink(missing_ok=True)          # netlist, large and not needed after place and route
    (run / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["ecp5", "xilinx"], required=True)
    ap.add_argument("--design", nargs="+", choices=list(DESIGNS), default=["ws_core", "ws_tile"])
    ap.add_argument("--n", nargs="+", type=int, default=[4, 8, 16])
    ap.add_argument("--mem-gb", type=float, default=4.0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    for n in a.n:
        for d in a.design:
            print(run_one(a.family, d, n, a.mem_gb, a.force), flush=True)


if __name__ == "__main__":
    main()
