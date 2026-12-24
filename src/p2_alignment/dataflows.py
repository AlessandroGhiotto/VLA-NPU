#!/usr/bin/env python3
"""Array dataflows (weight-, output-, input-stationary) on the VLA GEMMs (host, standard library).

A GEMM has three dimensions (M tokens, N outputs, K inputs) and the array two: each dataflow maps two of them on the
array and streams the third (src/common/mapping.py). Two questions:
  1. Do the closed forms of mapping.py equal (os: SCALE-Sim leaves out R cycles per fold, os_cycles_scalesim) SCALE-Sim's three compute models? The six check GEMMs (the tiled
     topology of align_gemms.py) are run with Dataflow ws / os / is:
       python3 src/common/scalesim_run.py -c configs/scalesim/os64_check.cfg -t configs/scalesim/gemms_check_tiled.csv -o results/p2_alignment/os_tiled
       python3 src/common/scalesim_run.py -c configs/scalesim/is64_check.cfg -t configs/scalesim/gemms_check_tiled.csv -o results/p2_alignment/is_tiled
  2. How much does the dataflow change each system of each model? Array cycles of all GEMM / bmm kernels and the
     system latency from the cost model, on the reference NPUs of realtime.py (bf16, 1 GHz, PyTorchSim's tiling).
     The fused flash-attention kernel keeps PyTorchSim's own schedule in every case.
  3. Double-buffered os and is (os_db, is_db), which SCALE-Sim cannot run: closed forms of mapping.py only.

  python3 src/p2_alignment/dataflows.py
  -> results/p2_alignment/dataflow_gemms.csv     check GEMMs: SCALE-Sim vs closed form per dataflow, vs ideal
     results/p2_alignment/dataflow_systems.csv   model x system x NPU: array cycles and latency per dataflow
"""
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src" / "common"), str(REPO / "src" / "p2_dse")]
import cost_model as CM  # noqa: E402
import mapping  # noqa: E402
import realtime as RT  # noqa: E402

OUT = REPO / "results" / "p2_alignment"
TILED = REPO / "configs" / "scalesim" / "gemms_check_tiled.csv"
RUNS = {"ws_serial": "ws_tiled", "ws": "dbws_tiled", "os": "os_tiled", "is": "is_tiled"}
DATAFLOWS = ("ws_serial", "ws", "os", "is")           # SCALE-Sim's models, checked against its runs
DB = ("os_db", "is_db")                                # double-buffered os / is: closed forms only
ALL = DATAFLOWS + DB
OTHERS = ("ws_serial", "os", "is") + DB
LANES = 64


def rows(path):
    with path.open() as f:
        return [{k.strip(): v.strip() for k, v in r.items() if k and k.strip()} for r in csv.DictReader(f)]


def write(name, rs):
    with (OUT / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)


def check_gemms():
    sim = {df: rows(OUT / d / "COMPUTE_REPORT.csv") for df, d in RUNS.items()}
    out = []
    for i, g in enumerate(rows(TILED)):
        M, N, K = int(g["M"]), int(g["N"]), int(g["K"])
        r = {"gemm": g["Layer Name"], "M": M, "N": N, "K": K, "ideal_cycles": round(M * N * K / LANES ** 2)}
        for df in DATAFLOWS:
            s = int(float(sim[df][i]["Total Cycles"]))
            a = mapping.array_cycles(df, M, N, K, LANES, LANES)
            ref = mapping.os_cycles_scalesim(M, N, K, LANES, LANES) if df == "os" else a
            assert abs(s - ref) <= 1, (g, df, s, ref)
            r[f"{df}_scalesim"] = s
            r[f"{df}_over_ideal"] = round((a if df == "os" else s) / r["ideal_cycles"], 2)
        for df in DB:
            a = mapping.array_cycles(df, M, N, K, LANES, LANES)
            r[f"{df}_model"] = a
            r[f"{df}_over_ideal"] = round(a / r["ideal_cycles"], 2)
        out.append(r)
    write("dataflow_gemms.csv", out)
    print(f"{'GEMM (one M tile)':28s} " + " ".join(f"{df:>10s}" for df in ALL) + "   (cycles / ideal)")
    for r in out:
        print(f"{r['gemm']:16s} {r['M']:4d}x{r['N']:4d}x{r['K']:4d} "
              + " ".join(f"{r[df + '_over_ideal']:10.2f}" for df in ALL))


def systems():
    prm = CM.load_params()
    out = []
    for key, m in RT.MODELS.items():
        for npu, (lanes, bw) in RT.NPUS.items():
            res = {}
            for df in ALL:
                hw = CM.Hardware(lanes, 64 << 10, bw, 1.0, 2, dataflow=df)
                tot = {"S2": [0.0, 0.0], "S1": [0.0, 0.0]}                  # [array cycles, total cycles]
                for st, (ks, mult) in RT.stage_kernels(key).items():
                    system = RT.stage_systems(key)[st]
                    reps = mult
                    for k in ks:
                        c = CM.kernel_cost(k, hw, prm)
                        tot[system][1] += reps * c["cycles"]
                        if k.kind in ("gemm", "bmm"):
                            tot[system][0] += reps * c["compute"]
                res[df] = tot
            for system in ("S2", "S1"):
                r = {"model": m["name"], "system": system, "npu": npu}
                for df in ALL:
                    r[f"{df}_array_mcycles"] = round(res[df][system][0] / 1e6, 2)
                    r[f"{df}_ms"] = round(res[df][system][1] / 1e6, 1)       # 1 GHz
                for df in ("ws_serial", "os", "is") + DB:
                    r[f"{df}_array_vs_ws"] = round(res[df][system][0] / res["ws"][system][0], 2)
                    r[f"{df}_ms_vs_ws"] = round(res[df][system][1] / res["ws"][system][1], 3)
                out.append(r)
    write("dataflow_systems.csv", out)
    print(f"\n{'model':11s} {'sys':3s} {'NPU':24s}  array cycles vs double-buffered ws | latency vs ws"
          f"\n{'':41s}" + " ".join(f"{df:>9s}" for df in OTHERS) + " | "
          + " ".join(f"{df:>9s}" for df in OTHERS))
    for r in out:
        print(f"{r['model']:11s} {r['system']:3s} {r['npu']:24s} "
              + " ".join(f"{r[df + '_array_vs_ws']:9.2f}" for df in OTHERS) + " | "
              + " ".join(f"{r[df + '_ms_vs_ws']:9.3f}" for df in OTHERS))


if __name__ == "__main__":
    check_gemms()
    systems()
