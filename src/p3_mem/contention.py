"""Part 3b: two engines (S1, S2) on one chip share one LPDDR.

m = a system's DRAM-busy time (sum of reps * dram / (eta BW)), t = its time alone.
All functions work on floats and element-wise on numpy arrays.
"""
import numpy as np

RULES = ("fair", "split")
# Set by the two-core PyTorchSim check (src/p3_mem/check_two_core.py -> results/p3_mem/check_two_core.csv, two
# identical 64x64 engines on one LPDDR5 x4). With S2 busy during 37.5% of S1's window (8 π0.5 expert launches) the
# measured S1 slowdown is x1.26: fair predicts x1.36 (+8%), split x1.98 (+58%). With full overlap (u = 1) the two rules
# coincide (every fp32 layer there has rho ~ 1) and both err by about 15% per system, in opposite directions for the
# two systems (S1 expert +15%, S2 Gemma layer -15%; TOGSim gives the more memory-bound core more than half the DRAM).
# With u computed as the DSE does (from S2's time alone, without the contention stretch) fair errs by -1% on the
# partial window. Limits: the choice rests on one partial-overlap point (u = 0.375), one layer pair, and TOGSim's
# work-conserving DRAM controller (requests of both cores share every channel on demand); a real controller with a
# static QoS split between the engines would behave like "split".
# The design sweep (dse_mem) checks S1's deadline with s1_time_worst and S2's period with s2_time_stretched (both fair
# sharing); s1_time_shared is the average over the runs, kept for the comparison with the simulator.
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


def s1_time_worst(t1, m1, t2, m2):
    """S1 time of a run that S2 overlaps entirely: the deadline holds for every S1 run, so the average overlap of
    s1_time_shared is not enough. S1's DRAM time is stretched by the share of time S2 uses the DRAM (rho2 = m2 / t2),
    never by more than S2's traffic. rho2 is S2's average over its own run: on the chosen designs the busiest window
    as long as one S1 run has nearly the same share (dse_mem.worst_window, column s2_dram_share_worst)."""
    t1, m1, t2, m2 = (np.asarray(x, dtype=float) for x in (t1, m1, t2, m2))
    rho2 = np.where(t2 > 0, m2 / np.where(t2 > 0, t2, 1.0), 0.0)
    out = t1 + np.minimum(rho2 * m1, m2)
    return out if out.ndim else float(out)


def s2_time_stretched(t2, m2, m1, p1):
    """S2 time when S1 takes m1 of DRAM time in every period p1. S2 needs many S1 periods, so the average applies: per
    second it loses rho2 m1 / p1 (rho2 = m2 / t2), also during the time added by S1 itself. At most m2 is added."""
    t2, m2, m1 = (np.asarray(x, dtype=float) for x in (t2, m2, m1))
    lost = np.where(t2 > 0, m2 / np.where(t2 > 0, t2, 1.0), 0.0) * m1 / p1
    out = np.minimum(t2 + m2, np.where(lost < 1, t2 / np.where(lost < 1, 1 - lost, 1.0), np.inf))
    return out if out.ndim else float(out)


def s2_time_split(t2, m2, beta=0.5):
    """S2 time under a static channel split where S1 gets beta of the bandwidth."""
    t2, m2 = np.asarray(t2, dtype=float), np.asarray(m2, dtype=float)
    out = t2 + m2 * (1.0 / (1.0 - beta) - 1.0)
    return out if out.ndim else float(out)
