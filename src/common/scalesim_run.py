#!/usr/bin/env python3
"""Run SCALE-Sim v3 (the user's clone in SCALE-Sim/, patched with patches/scalesim_dbws.patch) on a GEMM topology.

SCALE-Sim needs numpy<2: this script re-executes itself with SCALE-Sim/.venv/bin/python (create it with
`python3 -m venv SCALE-Sim/.venv && SCALE-Sim/.venv/bin/pip install "numpy<2" -r SCALE-Sim/requirements.txt`).
The CLI's `-s N` is ignored by scale.py (save_disk_space is hard-coded False, ~2 GB of traces for six GEMMs), so this
calls the Python API with save_disk_space=True. Each GEMM runs in its own process (--jobs in parallel; a large GEMM
holds its demand matrices in memory, ~1 GB for 1024x3072x768 on 64x64) and the reports are merged in topology order.

  python3 src/common/scalesim_run.py -c configs/scalesim/<cfg>.cfg -t <topology.csv> -o <out dir> [--jobs 2]
  -> <out dir>/{COMPUTE,BANDWIDTH,DETAILED_ACCESS}_REPORT.csv (LayerID = row of the topology)
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCALESIM = REPO / "SCALE-Sim"
VENV_PY = SCALESIM / ".venv" / "bin" / "python"
REPORTS = ("COMPUTE_REPORT.csv", "BANDWIDTH_REPORT.csv", "DETAILED_ACCESS_REPORT.csv")


def run_one(cfg, topology, logdir):
    """Worker (inside the venv): one topology file, reports under logdir/<run_name>/."""
    sys.path.insert(0, str(SCALESIM))
    from scalesim.scale_sim import scalesim
    # the layout file is always parsed; scale.py's default, unused with IfmapCustomLayout/FilterCustomLayout False
    s = scalesim(save_disk_space=True, verbose=False, config=cfg, topology=topology,
                 layout=str(SCALESIM / "layouts" / "conv_nets" / "test.csv"), input_type_gemm=True)
    s.run_scale(top_path=logdir)


def read_topology(path):
    with open(path) as f:
        rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
    return rows[0], rows[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("-t", "--topology", required=True)
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        return run_one(str(Path(a.config).resolve()), a.worker[0], a.worker[1])
    if Path(sys.executable).resolve() != VENV_PY.resolve():
        os.execv(str(VENV_PY), [str(VENV_PY), __file__] + sys.argv[1:])

    header, layers = read_topology(a.topology)
    cfg = str(Path(a.config).resolve())                        # the workers run with cwd=SCALE-Sim/
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="scalesim_", dir=out))

    def job(i):
        d = tmp / f"l{i}"
        d.mkdir()
        with open(d / "topo.csv", "w", newline="") as f:
            csv.writer(f).writerows([header, layers[i]])
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "-c", cfg, "-t", "x", "-o", str(out),
                            "--worker", str(d / "topo.csv"), str(d)], cwd=SCALESIM, capture_output=True, text=True)
        report = next(d.glob("*/COMPUTE_REPORT.csv"), None)
        if r.returncode or report is None:                     # SCALE-Sim prints errors and exits 0
            raise RuntimeError(f"SCALE-Sim failed on {layers[i][0]}:\n{(r.stdout + r.stderr)[-2000:]}")
        print(f"  done {layers[i][0].strip()}", flush=True)
        return report.parent

    with ThreadPoolExecutor(a.jobs) as ex:
        dirs = list(ex.map(job, range(len(layers))))

    for name in REPORTS:
        with open(out / name, "w", newline="") as fo:
            for i, d in enumerate(dirs):
                lines = (d / name).read_text().splitlines()
                if i == 0:
                    fo.write(lines[0] + "\n")
                for line in lines[1:]:
                    first, rest = line.split(",", 1)
                    fo.write(f"{i},{rest}\n")
    shutil.rmtree(tmp)
    print(f"wrote {out}/{{{','.join(REPORTS)}}}")


if __name__ == "__main__":
    main()
