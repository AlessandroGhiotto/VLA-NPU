"""Part 3b: two engines (S1, S2) on one chip share one LPDDR.

m = a system's DRAM-busy time (sum of reps * dram / (eta BW)), t = its time alone.
All functions work on floats and element-wise on numpy arrays.
"""
import numpy as np

RULES = ("fair", "split")
# Provisional until the two-core PyTorchSim check (Task 9).
DEFAULT_RULE = "fair"


def s1_time_shared(t1, m1, t2, m2, k, p1, rule=None, beta=0.5):
    """S1 time while S2 runs on the same LPDDR."""
    rule = DEFAULT_RULE if rule is None else rule
    t1, m1, t2, m2 = (np.asarray(x, dtype=float) for x in (t1, m1, t2, m2))
    if rule == "fair":
        t2s = np.where(t2 > 0, t2, 1.0)
        rho2 = np.where(t2 > 0, m2 / t2s, 0.0)
        u2 = np.minimum(1.0, t2 / (k * p1))
        out = t1 + u2 * rho2 * m1
    elif rule == "split":
        out = t1 + m1 * (1.0 / beta - 1.0)
    else:
        raise ValueError(f"unknown rule {rule!r}, expected one of {RULES}")
    return out if out.ndim else float(out)


def s2_time_split(t2, m2, beta=0.5):
    """S2 time under a static channel split where S1 gets beta of the bandwidth."""
    t2, m2 = np.asarray(t2, dtype=float), np.asarray(m2, dtype=float)
    out = t2 + m2 * (1.0 / (1.0 - beta) - 1.0)
    return out if out.ndim else float(out)
