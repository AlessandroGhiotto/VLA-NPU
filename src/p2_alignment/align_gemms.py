#!/usr/bin/env python3
"""PyTorchSim vs SCALE-Sim on the cross-check GEMMs under one shared mapping (host, standard library).

Part 1 found SCALE-Sim up to 3.8x slower than PyTorchSim on thin GEMMs. Two modelling differences explain it:
  1. weight preload: SCALE-Sim's WS model serialises weight load, fill and drain on every fold; PyTorchSim overlaps
     the next block's preload with the current stream (patches/scalesim_dbws.patch adds this to SCALE-Sim as
     `WeightDoubleBuffer: True`);
  2. mapping: SCALE-Sim streams all M rows through each weight block; PyTorchSim tiles M (heuristic tile from
     src/common/mapping.py, identical to the tiles in the run's replay) and reloads every weight block per M tile.
This script separates the two: SCALE-Sim is run untiled and serialised (part 1), tiled and serialised, and tiled
with double-buffered weights, and each is compared with PyTorchSim's total cycles and its array-busy time from the
instruction replay (results/check_64x64_hbm2/gemm/inst_kernels.csv). DRAM traffic of the shared mapping
(mapping.dram_bytes) is compared with the replay's per-tensor bytes (inst_traffic.csv).

  python3 src/p2_alignment/align_gemms.py topology   -> configs/scalesim/gemms_check_tiled.csv
  python3 src/common/scalesim_run.py -c configs/scalesim/ws64_check.cfg      -t configs/scalesim/gemms_check_tiled.csv -o results/p2_alignment/ws_tiled
  python3 src/common/scalesim_run.py -c configs/scalesim/ws64_check_dbws.cfg -t configs/scalesim/gemms_check_tiled.csv -o results/p2_alignment/dbws_tiled
  python3 src/p2_alignment/align_gemms.py compare    -> results/p2_alignment/gemm_alignment.csv
"""
import argparse
import csv
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "common"))
import mapping  # noqa: E402

WORKLOAD = REPO / "configs" / "scalesim" / "gemms_check.csv"
TILED = REPO / "configs" / "scalesim" / "gemms_check_tiled.csv"
RUN = REPO / "results" / "check_64x64_hbm2" / "gemm"
SS_UNTILED = REPO / "results" / "scalesim_check" / "COMPUTE_REPORT.csv"
OUT = REPO / "results" / "p2_alignment"
LANES, SPAD_PER_LANE = 64, 64 << 10                       # configs/pytorchsim/check_64x64_hbm2.yml


def rows(path):
    """csv rows with stripped keys and values (SCALE-Sim writes ', ' separators and a trailing comma)."""
    with path.open() as f:
        return [{k.strip(): v.strip() for k, v in r.items() if k and k.strip()} for r in csv.DictReader(f)]


def gemms():
    out = []
    for r in rows(WORKLOAD):
        M, N, K = int(r["M"]), int(r["N"]), int(r["K"])
        out.append((r["Layer Name"], M, N, K, mapping.heuristic_tile(M, N, K, LANES, SPAD_PER_LANE)))
    return out


def topology():
    with TILED.open("w", newline="") as f:
        f.write("Layer Name, M, N, K,\n")
        for name, M, N, K, t in gemms():
            (m, n, k, count), = mapping.scalesim_rows(M, N, K, t, LANES)
            f.write(f"{name}, {m}, {n}, {k},\n")
            print(f"{name:16s} tile {t.m}x{t.n}x{t.k}: SCALE-Sim {m}x{n}x{k} x {count}")
    print(f"wrote {TILED}")


def compare():
    ts_total = {r["shape"]: int(r["cycles"]) for r in rows(RUN / "gemm_cycles.csv")}
    kernels = rows(RUN / "inst_kernels.csv")                  # one mm kernel per GEMM, in run order
    traffic = rows(RUN / "inst_traffic.csv")
    untiled = rows(SS_UNTILED)
    ws_tiled = rows(OUT / "ws_tiled" / "COMPUTE_REPORT.csv")
    db_tiled = rows(OUT / "dbws_tiled" / "COMPUTE_REPORT.csv")
    out = []
    for i, (name, M, N, K, t) in enumerate(gemms()):
        kern = kernels[i]
        tiles = {r["tensor"]: r for r in traffic if r["kernel"] == kern["kernel"]}
        assert tiles["arg0"]["tile"] == f"{t.m}x{t.k}" and tiles["arg2"]["tile"] == f"{t.m}x{t.n}", \
            f"{name}: mapping.heuristic_tile {t} differs from the replayed tiles"
        count = math.ceil(M / t.m)
        model_mb = mapping.dram_bytes(M, N, K, t)
        sim_mb = {"W": float(tiles["arg1"]["mb"]), "X": float(tiles["arg0"]["mb"]), "Y": float(tiles["arg2"]["mb"])}
        ideal = M * N * K / LANES ** 2
        r = {"gemm": name, "M": M, "N": N, "K": K, "tile_m": t.m, "tile_n": t.n, "tile_k": t.k, "m_tiles": count,
             "ideal_cycles": round(ideal),
             "pytorchsim_cycles": ts_total[f"{M}x{N}x{K}"],
             "pytorchsim_array_busy": int(kern["sa_busy"]),
             "pytorchsim_exposed_mem": int(kern["exposed_mem"]),
             "scalesim_untiled": int(untiled[i]["Total Cycles"]),
             "scalesim_tiled": int(ws_tiled[i]["Total Cycles"]) * count,
             "scalesim_tiled_dbws": int(db_tiled[i]["Total Cycles"]) * count,
             "analytic_tiled_dbws": mapping.ws_cycles(mapping.streamed_rows(M, t, LANES), N, K, LANES, LANES) * count,
             "analytic_preload_free": mapping.ws_cycles(mapping.streamed_rows(M, t, LANES), N, K, LANES, LANES,
                                                        preload_free=True) * count,
             "model_dram_mb": round(sum(model_mb.values()) / 1e6, 3),
             "pytorchsim_dram_mb": round(sum(sim_mb.values()), 3)}
        r["dbws_over_array_busy"] = round(r["scalesim_tiled_dbws"] / r["pytorchsim_array_busy"], 3)
        r["preload_free_over_array_busy"] = round(r["analytic_preload_free"] / r["pytorchsim_array_busy"], 3)
        r["dbws_over_total"] = round(r["scalesim_tiled_dbws"] / r["pytorchsim_cycles"], 3)
        r["untiled_over_total"] = round(r["scalesim_untiled"] / r["pytorchsim_cycles"], 3)
        out.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "gemm_alignment.csv"
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{'gemm':16s} {'tile':>13s} {'PTS total':>9s} {'PTS array':>9s} {'SS orig':>8s} {'SS tiled':>8s} "
          f"{'SS dbws':>8s} {'dbws/arr':>8s} {'free/arr':>8s} {'dbws/tot':>8s} {'MB model/sim':>13s}")
    for r in out:
        print(f"{r['gemm']:16s} {r['tile_m']:>4}x{r['tile_n']}x{r['tile_k']:<4} {r['pytorchsim_cycles']:>9,} "
              f"{r['pytorchsim_array_busy']:>9,} {r['scalesim_untiled']:>8,} {r['scalesim_tiled']:>8,} "
              f"{r['scalesim_tiled_dbws']:>8,} {r['dbws_over_array_busy']:>8.3f} {r['preload_free_over_array_busy']:>8.3f} "
              f"{r['dbws_over_total']:>8.3f} "
              f"{r['model_dram_mb']:>6.1f}/{r['pytorchsim_dram_mb']:<6.1f}")
    print(f"wrote {dest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["topology", "compare"])
    {"topology": topology, "compare": compare}[ap.parse_args().cmd]()
