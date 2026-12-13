"""DSE options shared by the part-2/3 sweeps (part 4a Task 15).

clocks(default)   the clock list (GHz): DSE_CLOCKS="0.5,1.0,1.5" if set, else `default`; DSE_CLOCK_CAP_GHZ removes
                  the clocks above the cap and, when any was removed, adds the cap itself (the fastest clock the
                  synthesized design closes timing at).
count(dims)       per-dimension sizes of a sweep and their product `total`.
size_rows(...)    rows of results/<out>/space_size.csv: script, model, point, system, dimension, count (one row per
                  dimension and one `total` row).
"""
import csv
import math
import os

SIZE_FIELDS = ["script", "model", "point", "system", "dimension", "count"]


def clocks(default):
    raw = os.environ.get("DSE_CLOCKS")
    out = sorted(float(x) for x in raw.split(",") if x.strip()) if raw else list(default)
    cap = os.environ.get("DSE_CLOCK_CAP_GHZ")
    if cap:
        c = float(cap)
        kept = [f for f in out if f <= c]
        if len(kept) < len(out):
            kept = sorted(set(kept) | {c})
        out = kept
    return out


def count(dims):
    return {**dims, "total": math.prod(dims.values())}


def size_rows(script, model, point, system, dims):
    return [{"script": script, "model": model, "point": point, "system": system, "dimension": d, "count": n}
            for d, n in count(dims).items()]


def write_sizes(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SIZE_FIELDS)
        w.writeheader()
        w.writerows(rows)
