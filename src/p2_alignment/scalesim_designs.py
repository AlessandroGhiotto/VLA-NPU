#!/usr/bin/env python3
"""Patched SCALE-Sim vs the closed-form array cycles on the GEMMs of the chosen DSE designs (host).

The DSE (src/p2_dse/dse.py) never calls a simulator: array cycles come from mapping.ws_cycles (double-buffered WS,
physical weight preload). That formula was checked against the patched SCALE-Sim only on 64x64 and fp32 tiles
(align_gemms.py, dataflows.py). The chosen designs use other arrays (32x32 ... 256x256) and int8 / bf16 tiles, so
this script checks the formula on exactly the GEMMs they run: for every design in results/p2_dse/designs.csv, every
GEMM / bmm kernel of its system is tiled with the design's policy, precision and scratchpad, and the per-M-tile
GEMM (streamed rows x N x K) is run on SCALE-Sim with WeightDoubleBuffer on an array of the design's size.
Precision does not enter SCALE-Sim's compute model (it counts words), only the tile choice, which is given here.

SCALE-Sim's run time and memory grow with the folds, so N and K are reduced to at most two full folds plus the
remainder fold (`reduce`): the closed form is a sum over identical folds, so this keeps every distinct fold type
(full, partial in K, partial in N, both) and the first-fold start-up, which is what the check is about.

  python3 src/p2_alignment/scalesim_designs.py topology  -> results/p2_alignment/scalesim_designs/<N>/topology.csv
  python3 src/common/scalesim_run.py -c results/p2_alignment/scalesim_designs/<N>/dbws.cfg \\
          -t results/p2_alignment/scalesim_designs/<N>/topology.csv -o results/p2_alignment/scalesim_designs/<N>
  python3 src/p2_alignment/scalesim_designs.py compare   -> results/p2_alignment/scalesim_designs.csv
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src" / "common"), str(REPO / "src" / "p2_dse")]
import mapping  # noqa: E402

OUT = REPO / "results" / "p2_alignment" / "scalesim_designs"
CFG = REPO / "configs" / "scalesim" / "ws64_check_dbws.cfg"
PREC = {"fp32": 4, "bf16": 2, "int8": 1}
ENGINE = re.compile(r"(\d+)x\d+ (\w+) (\d+(?:\.\d+)?) MB [\d.]+ GB/s (\w+)")
KEYS = {"SmolVLA": "smolvla", "GR00T N1.7": "groot", "π0.7 minimal": "pi07_min", "π0.7 full context": "pi07"}


def reduce(x, r):
    """At most two full folds of r plus the remainder fold."""
    folds = -(-x // r)
    return x if folds <= 3 else 2 * r + (x - (folds - 1) * r)


def engines():
    """{(model key, system, N, precision, scratchpad MB, policy)} of every chosen design."""
    out = set()
    for d in csv.DictReader(open(REPO / "results" / "p2_dse" / "designs.csv")):
        key = KEYS.get(d["model"])
        if key is None or d["feasible"] != "True":
            continue
        for system, col in (("S2", "s2_engine"), ("S1", "s1_engine")):
            spec = d[col] if d[col] != "same" else d["s2_engine"]
            m = ENGINE.match(spec)
            if m:
                out.add((key, system, int(m[1]), m[2], float(m[3]), m[4]))
    return sorted(out)


def shapes():
    """{N: {(rows, N', K'): [designs using it]}} of streamed-row GEMMs, reduced."""
    import realtime as RT
    per = defaultdict(lambda: defaultdict(set))
    for key, system, n, prec, mb, pol in engines():
        spl = int(mb * (1 << 20)) // n
        pick = mapping.min_traffic_tile if pol == "min_traffic" else mapping.heuristic_tile
        for st, (ks, _) in RT.stage_kernels(key).items():
            if (st in RT.S2_STAGES) != (system == "S2"):
                continue
            for k in ks:
                if k.kind not in ("gemm", "bmm"):
                    continue
                M, N, K = k.dims["M"], k.dims["N"], k.dims["K"]
                t = pick(M, N, K, n, spl, PREC[prec])
                rows = mapping.streamed_rows(M, t, n)
                per[n][(rows, reduce(N, n), reduce(K, n))].add(f"{key} {system} {prec} {pol}")
    return per


def topology():
    for n, sh in shapes().items():
        d = OUT / str(n)
        d.mkdir(parents=True, exist_ok=True)
        with (d / "topology.csv").open("w") as f:
            f.write("Layer Name, M, N, K,\n")
            for i, (m, nn, kk) in enumerate(sorted(sh)):
                f.write(f"g{i}_{m}x{nn}x{kk}, {m}, {nn}, {kk},\n")
        cfg = CFG.read_text()
        cfg = re.sub(r"run_name = .*", f"run_name = designs_{n}x{n}_ws_dbws", cfg)
        cfg = re.sub(r"ArrayHeight:\s*\d+", f"ArrayHeight:    {n}", cfg)
        cfg = re.sub(r"ArrayWidth:\s*\d+", f"ArrayWidth:     {n}", cfg)
        (d / "dbws.cfg").write_text(cfg)
        print(f"{n}x{n}: {len(sh)} GEMMs -> {d}/topology.csv")


def compare():
    out = []
    for n, sh in sorted(shapes().items()):
        rep = OUT / str(n) / "COMPUTE_REPORT.csv"
        if not rep.exists():
            print(f"{n}x{n}: no SCALE-Sim report")
            continue
        with rep.open() as f:
            ss = [{k.strip(): v.strip() for k, v in r.items() if k and k.strip()} for r in csv.DictReader(f)]
        for (m, nn, kk), r in zip(sorted(sh), ss):
            model = mapping.ws_cycles(m, nn, kk, n, n)
            out.append({"array": n, "rows": m, "N": nn, "K": kk, "scalesim": int(r["Total Cycles"]),
                        "closed_form": model, "diff": model - int(r["Total Cycles"]),
                        "used_by": "; ".join(sorted(sh[(m, nn, kk)]))})
    with (REPO / "results" / "p2_alignment" / "scalesim_designs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for n in sorted({r["array"] for r in out}):
        rs = [r for r in out if r["array"] == n]
        worst = max(rs, key=lambda r: abs(r["diff"]) / r["scalesim"])
        print(f"{n}x{n}: {len(rs)} GEMMs, max |closed form - SCALE-Sim| = {max(abs(r['diff']) for r in rs)} cycles "
              f"(worst relative {abs(worst['diff']) / worst['scalesim']:.2%} on {worst['rows']}x{worst['N']}x{worst['K']})")
    print("wrote results/p2_alignment/scalesim_designs.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["topology", "compare"])
    {"topology": topology, "compare": compare}[ap.parse_args().cmd]()
