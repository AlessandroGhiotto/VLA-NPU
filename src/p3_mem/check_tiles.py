#!/usr/bin/env python3
"""Part 3b, Task 7: PyTorchSim check of tile size, double buffering and the exposed fill (host).

  python3 src/p3_mem/check_tiles.py gen       # configs/pytorchsim/p3b_tile_*.yml, mapping JSONs, job list
  bash configs/pytorchsim/jobs/p3b_tiles.sh   # runs the lone GEMMs in the container (2 at a time)
  python3 src/p3_mem/check_tiles.py compare   # -> results/p3_mem/check_tiles.csv, median / worst error

Each (shape, tile) is one config (its stem names the results dir and the compile cache) with the tile forced
through codegen_mapping_strategy: external-then-heuristic. Tiles are PyTorchSim-feasible in fp32 (mapping.candidates)
and span the feasible range, from the smallest to the largest scratchpad use.
Model old: configs/p2/cost_params.json (fill off); fill: cost_params_fill_noctile.json (fill, refit); new = fill+c_tile:
configs/p3/cost_params_fill.json (fill and the per-tile term c_tile)."""
import csv
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src" / "p2_dse"), str(REPO / "src" / "common")]
import cost_model as CM  # noqa: E402
import kernels as KM  # noqa: E402
import mapping  # noqa: E402

SHAPES = {"pi05_expert_up": (50, 4096, 1024), "pi05_prefix_mlp_slice": (968, 4096, 2048),
          "ticvla_decode_up": (1, 4864, 896), "siglip_up": (256, 3072, 768)}
NTILES = 4
LANES, SPAD = 64, 65536
CFG = REPO / "configs" / "pytorchsim"
OUT = REPO / "results" / "p3_mem" / "check_tiles.csv"


def stem(shape, i):
    M, N, K = shape
    return f"p3b_tile_{M}x{N}x{K}_{i}"


def pick(M, N, K):
    cand = sorted({(u, t) for u, t in mapping.candidates(M, N, K, LANES, SPAD, elem_bytes=4)},
                  key=lambda x: (x[0], x[1].m, x[1].n, x[1].k))
    idx = sorted({round(j * (len(cand) - 1) / (NTILES - 1)) for j in range(NTILES)})
    return [cand[j][1] for j in idx]


def gen():
    base = (CFG / "edge_64x64_lpddr5.yml").read_text()
    jobs = []
    for name, (M, N, K) in SHAPES.items():
        for i, t in enumerate(pick(M, N, K)):
            s = stem((M, N, K), i)
            mp = CFG / f"mapping_{s}.json"
            mp.write_text(json.dumps({f"{M}_{N}_{K}": t.key()}, indent=1) + "\n")
            txt = base.replace("codegen_mapping_strategy: heuristic", "codegen_mapping_strategy: external-then-heuristic")
            txt = txt.replace("codegen_external_mapping_file: ''",
                              f"codegen_external_mapping_file: /workspace/3-MDP/configs/pytorchsim/mapping_{s}.json")
            txt = ("# p3b tile check: edge_64x64_lpddr5.yml with one forced tile (%s, tile %dx%dx%d)\n" % (name, t.m, t.n, t.k)) + txt
            (CFG / f"{s}.yml").write_text(txt)
            jobs.append(f"gemm {M}x{N}x{K} configs/pytorchsim/{s}.yml")
    (CFG / "jobs" / "p3b_tiles.txt").write_text("# <gemm> <MxNxK> <config>; run by p3b_tiles.sh\n" + "\n".join(jobs) + "\n")
    (CFG / "jobs" / "p3b_tiles.sh").write_text(
        "#!/usr/bin/env bash\n# Lone GEMM jobs of p3b_tiles.txt, 2 at a time, in the torchsim container.\n"
        "cd /home/ghi/Documents/HPC-PoliMi/3-MDP\n"
        "grep -v '^\\s*\\(#\\|$\\)' configs/pytorchsim/jobs/p3b_tiles.txt | "
        "xargs -P 2 -L 1 bash -c 'docker exec torchsim bash -lc \"cd /workspace/3-MDP && python3 "
        "src/p1_profiling/torchsim_gemm.py --config /workspace/3-MDP/$2 $1 > /dev/null 2>&1\"; echo $0 $1 $2 exit $?'\n")
    print(len(jobs), "jobs")


def loops(stm):
    """(tile M, N, K) the compiler used for a run, read from the generated tile-graph generator in the container's
    compile cache (/workspace/PyTorchSim/outputs_<stem>/*/*_tog.py): the steps of the two outer loops and the
    accumulation loop, in the order M, N, K (padded dims: M 50 is 56)."""
    import re
    import subprocess
    txt = subprocess.run(["docker", "exec", "torchsim", "bash", "-c",
                          f"cat /workspace/PyTorchSim/outputs_{stm}/*/*_tog.py"], capture_output=True, text=True,
                         check=True).stdout
    found = re.findall(r'"loop_end": (\d+),\s*"loop_step": (\d+),\s*"loop_type": "(outer_loop|accumulation_loop)"', txt)
    assert len(found) == 3, (stm, found)
    return tuple((int(e), int(st)) for e, st, _ in found)


def applied():
    """results/p3_mem/tile_applied.csv: per run, the forced tile, the compiled loop steps and whether they match."""
    rows = []
    for name, (M, N, K) in SHAPES.items():
        for i, t in enumerate(pick(M, N, K)):
            lp = loops(stem((M, N, K), i))
            got = tuple(st for _, st in lp)
            want = (t.m, t.n, t.k)
            pm = mapping.pad(M, LANES)
            # PyTorchSim pads M to a multiple of 8 when it fits one lane block: the tile M may be the padded M
            ok = got[1:] == want[1:] and (got[0] == want[0] or (got[0] == min(want[0], pm)))
            rows.append({"shape": f"{M}x{N}x{K}", "tile": f"{t.m}x{t.n}x{t.k}", "compiled_steps": "x".join(map(str, got)),
                         "loop_ends": "x".join(str(e) for e, _ in lp),
                         "iterations": -(-lp[0][0] // got[0]) * -(-lp[1][0] // got[1]) * -(-lp[2][0] // got[2]),
                         "expected_iterations": -(-M // t.m) * -(-N // t.n) * -(-K // t.k), "tile_applied": ok})
    with (REPO / "results" / "p3_mem" / "tile_applied.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


def gemm_kernel(M, N, K):
    ops = [KM.Op(0, "mm.default", "gemm", M * N, [("I0", M * K * 4), ("W0", K * N * 4)], [("B0", M * N * 4)],
                 {"M": M, "N": N, "K": K})]
    return KM.group(ops, ("B0",))[0]


def model(M, N, K, t, prm):
    hw = CM.Hardware(LANES, SPAD, 51.2, 1.0, 4, "min_traffic", {f"{M}_{N}_{K}": t.key()}, True)
    return CM.kernel_cost(gemm_kernel(M, N, K), hw, prm)


def compare():
    old = CM.load_params(REPO / "configs" / "p2" / "cost_params.json")
    mid = CM.load_params(REPO / "configs" / "p3" / "cost_params_fill_noctile.json")    # fill, no c_tile
    new = CM.load_params(REPO / "configs" / "p3" / "cost_params_fill.json")            # fill + c_tile
    rows = []
    ap_f = REPO / "results" / "p3_mem" / "tile_applied.csv"
    app = {(r["shape"], r["tile"]): r["tile_applied"] == "True" for r in csv.DictReader(ap_f.open())}
    for name, (M, N, K) in SHAPES.items():
        for i, t in enumerate(pick(M, N, K)):
            f = REPO / "results" / stem((M, N, K), i) / "gemm" / "gemm_cycles.csv"
            if not f.exists():
                print("missing", f)
                continue
            sim = int(next(csv.DictReader(f.open()))["cycles"])
            co, cm, cn = (model(M, N, K, t, p) for p in (old, mid, new))
            tr = sum(mapping.dram_bytes(M, N, K, t, 4).values())
            rows.append({"name": name, "shape": f"{M}x{N}x{K}", "tile": f"{t.m}x{t.n}x{t.k}", "tile_index": i,
                         "tile_applied": app[(f"{M}x{N}x{K}", f"{t.m}x{t.n}x{t.k}")],
                         "dram_bytes": tr, "fill_bytes": cn["fill_bytes"], "model_old": round(co["cycles"]), "model_fill": round(cm["cycles"]),
                         "model_new": round(cn["cycles"]), "torchsim": sim,
                         "err_old": co["cycles"] / sim - 1, "err_fill": cm["cycles"] / sim - 1, "err_new": cn["cycles"] / sim - 1})
    with OUT.open("w", newline="") as fh:   # all rows are written; statistics below use tile_applied rows only
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.4f}" if k.startswith("err") else v) for k, v in r.items()} for r in rows)
    print("rows with the forced tile not applied (excluded from the statistics):",
          sum(not r["tile_applied"] for r in rows))
    rows = [r for r in rows if r["tile_applied"]]
    for r in rows:
        print(f"{r['shape']:>14s} {r['tile']:>12s} old {r['model_old']:>9,} fill {r['model_fill']:>9,} f+ct {r['model_new']:>9,} sim {r["torchsim"]:>9,}"
              f"  err old {r['err_old']:+.1%} fill {r['err_fill']:+.1%} fill+c_tile {r['err_new']:+.1%}")
    for k in ("err_old", "err_fill", "err_new"):
        a = [abs(r[k]) for r in rows]
        print(f"{k}: median |err| {statistics.median(a):.1%}  worst {max(a):.1%}")
    # trend: per shape, relative spread of the cycles across tiles (rank correlation of model with simulator)
    for k in ("model_old", "model_fill", "model_new"):
        ok = tot = 0
        for name in SHAPES:
            rs = [r for r in rows if r["name"] == name]
            for a in range(len(rs)):
                for b in range(a + 1, len(rs)):
                    ds, dm = rs[a]["torchsim"] - rs[b]["torchsim"], rs[a][k] - rs[b][k]
                    tot += 1
                    ok += (ds > 0) == (dm > 0) if ds and dm else 0
        print(f"{k}: tile pairs ordered like the simulator {ok}/{tot}")


if __name__ == "__main__":
    {"gen": gen, "compare": compare, "applied": applied}[sys.argv[1]]()
