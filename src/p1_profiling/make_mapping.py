#!/usr/bin/env python3
"""Traffic-minimising GEMM tile sizes for PyTorchSim's external mapping (host, standard library).

PyTorchSim's heuristic (PyTorchSimFrontend/mlir/mlir_template.py gemm_combination_mapping) picks, among the tiles
that fit half the scratchpad, the one using the *most scratchpad*; it ignores DRAM traffic. For the VLM MLP
(241 x 2560 x 960) on a 64x64 NPU it picks TILE_M = 64, so every weight tile is read once per 64-row slice of M
(4x). This script enumerates the same candidates with the same feasibility check (tile multiples of the lane count
dividing the padded dims; double-buffered scratchpad, total and per lane; src/common/mapping.py) and picks, per GEMM
shape, the tile with the least modelled DRAM traffic:
    W * ceil(M / TILE_M) + X * ceil(N / TILE_N) + Y            (output-stationary over K, as the MLIR template)
ties broken by fewer K steps. The epilogue/prologue buffers are not known here, so an extra output-sized buffer is
reserved (n_extra_node = 2, more than the 0-1 of these kernels). Those 2 buffers are too many (review of 2026-12-24):
for 1024x768x768 and 241x960x960 the chosen tile moves more data than the heuristic one. Kept, because the
simulations of part 1 used these tiles; parts 2 and 3 use 0.

The result is the JSON read by mlir_gemm_template.py select_tile under codegen_mapping_strategy
"external-then-heuristic" (keys "M_N_K"; shapes absent from it fall back to the heuristic). Only mm/addmm use it:
the attention bmm and flash-SDPA templates keep their own tiling.

  python3 src/p1_profiling/make_mapping.py configs/pytorchsim/<config>.yml -> configs/pytorchsim/mapping_<stem>.json
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "common"))
import mapping  # noqa: E402

B = 4                                                       # fp32
N_EXTRA = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--shapes", default=str(REPO / "results" / "gemm_shapes.csv"))
    a = ap.parse_args()
    cfg = Path(a.config).read_text()
    lanes = int(re.search(r"^vpu_num_lanes:\s*(\d+)", cfg, re.M).group(1))
    spad_per_lane = int(re.search(r"^vpu_spad_size_kb_per_lane:\s*(\d+)", cfg, re.M).group(1)) << 10
    shapes = sorted({(int(r["M"]), int(r["N"]), int(r["K"])) for r in csv.DictReader(open(a.shapes))
                     if r["op"] in ("mm", "addmm", "conv(im2col)") and int(r["M"]) > 1})
    tiles = {}
    print(f"{lanes} lanes, {spad_per_lane >> 10} KB/lane; tiles (M,N,K) and modelled traffic vs the minimum (W+X+Y)")
    for M, N, K in shapes:
        best = mapping.min_traffic_tile(M, N, K, lanes, spad_per_lane, B, n_extra=N_EXTRA)
        tiles[f"{M}_{N}_{K}"] = best.key()
        ratio = sum(mapping.dram_bytes(M, N, K, best, B).values()) / mapping.compulsory_bytes(M, N, K, B)
        print(f"  {M:5d} x {N:5d} x {K:5d}: {(best.m, best.n, best.k)}  {ratio:.2f}x")
    out = Path(a.config).parent / f"mapping_{Path(a.config).stem}.json"
    out.write_text(json.dumps(tiles, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
