#!/usr/bin/env python3
"""Leave-one-out cross-validation of the cost-model fit on the 7 SmolVLA PyTorchSim runs (host, needs scipy).

For each run: fit the six parameters on the other six runs (as validate_stages.py does on its two calibration runs)
and predict the held-out run's action-chunk time. Prints model / simulator with the current parameters (fitted on
2 runs) and with the leave-one-out parameters.

  python3 src/p2_alignment/cross_validate.py
"""
import math, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src/p2_alignment"), str(REPO / "src/p2_dse"), str(REPO / "src/common")]
import validate_stages as V, cost_model as CM, kernels as KM
from scipy.optimize import least_squares
sk = {st: KM.load_stage(V.WORK / f"ops_{st}.csv", V.WORK / "stages.json", st)[0] for st in V.STAGES}
ALL = V.CALIBRATE + V.VALIDATE
P = {c: V.points([c], sk) for c in ALL}
def fit(cfgs):
    tr = [p for c in cfgs for p in P[c]]
    r = lambda x: [math.log(m["cycles"] / s[0]) for m, (*_, s) in zip(V.model(tr, CM.Params(*x)), tr)]
    return CM.Params(*least_squares(r, x0=[0.9, 0.7, 500, 1, 500, 0.5],
                     bounds=([0.1, 0.1, 0, 0.01, 0, 0], [1, 1, 1e5, 100, 1e4, 1])).x)
def chunk(c, prm):
    m = s = 0
    for (cfg, st, cl, hw, ks, sim), mm in zip(P[c], V.model(P[c], prm)):
        m += V.MULT[st] * mm["cycles"]; s += V.MULT[st] * sim[0]
    return m / s
base = fit(V.CALIBRATE)
print("held-out config            fit on 2 (current)   fit on the other 6")
for c in ALL:
    others = [o for o in ALL if o != c]
    prm = fit(others)
    print(f"{c:26s} {chunk(c, base):8.3f}            {chunk(c, prm):8.3f}   params {', '.join(f'{getattr(prm,n):.3g}' for n in V.NAMES)}")
print("current params", ", ".join(f"{getattr(base,n):.3g}" for n in V.NAMES))
