"""Fault model of the B1 campaign (part 4 Track B, Task 5): bit flips, fault specs, sampling, classification.

Stages (module-name rules, names relative to policy.model, attention sites as named in quant.py):
  vision   the vision encoder (`vision_model`) and the connector;
  prefix   the VLM text layers (`text_model`), `state_proj` and the prefix attention (`attn.prefix.*`);
  expert   the action expert (`lm_expert`), the action / time projections and the expert attention (`attn.expert.*`);
           split by denoising step as `expert_1` ... `expert_10`.
Sites: `weight` (an int8 weight element), `acc` (an int32 accumulator element of one GEMM / attention call),
`kv` (an element of the prefix KV cache: int8 with attn-int8, bf16 otherwise).
Modes: `transient` = one call (an expert weight or KV entry: one denoising step; the on-chip case); `persistent` =
every call of the run (unprotected DRAM; stage `expert` = all ten steps).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

STEPS = 10
STAGES = ("vision", "prefix") + tuple(f"expert_{j}" for j in range(1, STEPS + 1))
SITE_BITS = {"weight": 8, "acc": 32}
EXPERT_PROJ = ("action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out")
FIXED_REL = 0.05             # fixed threshold: 5 % of an action dimension's range


def flip_bit_int8(v: int, bit: int) -> int:
    u = (int(v) & 0xFF) ^ (1 << bit)
    return u - 256 if u >= 128 else u


def flip_bit_int32(v: int, bit: int) -> int:
    u = (int(v) & 0xFFFFFFFF) ^ (1 << bit)
    return u - 2 ** 32 if u >= 2 ** 31 else u


def flip_bit_bf16(bits: int, bit: int) -> int:
    return (int(bits) & 0xFFFF) ^ (1 << bit)


def stage_of(name: str) -> str:
    """vision / prefix / expert for a Linear name or an attention-matmul name (`attn.<phase>.<layer>.qk|pv...`)."""
    if "vision_model" in name or "connector" in name:
        return "vision"
    if "text_model" in name or name == "state_proj" or name.startswith("attn.prefix."):
        return "prefix"
    if "lm_expert" in name or name in EXPERT_PROJ or name.startswith("attn.expert."):
        return "expert"
    raise ValueError(f"no stage for {name}")


def system_of(stage: str, site: str) -> str:
    if site == "kv":
        return "KV (S2 -> S1)"
    return "S2" if stage in ("vision", "prefix") else "S1"


@dataclass(frozen=True)
class FaultSpec:
    site: str                  # weight | acc | kv
    stage: str                 # vision | prefix | expert_j | expert (persistent)
    mode: str                  # transient | persistent
    layer: str                 # Linear / attention-matmul name, or `kv.<layer>.k|v`
    index: tuple               # element index in the weight / accumulator / cache tensor
    bit: int
    step: int | None           # denoising step for expert_j (None: the prefix, or every step)
    call: int = 0              # which call of `layer` in its stage (vision Linear layers run once per image)


def step_of(stage: str) -> int | None:
    return int(stage.split("_")[1]) if stage.startswith("expert_") else None


def sample_fault(stage: str, site: str, mode: str, rng, shapes: dict, kv_bits: int = 8) -> FaultSpec:
    """One fault uniform over the bits of `site` in `stage`: shapes = {name: [shape of call 0, call 1, ...]} for the
    names of that stage and site (weights: one shape each). Elements are drawn in proportion to their count."""
    items = [(name, c, tuple(shp)) for name, calls in sorted(shapes.items()) for c, shp in enumerate(calls)]
    sizes = np.array([math.prod(shp) for _, _, shp in items], dtype=np.float64)
    name, call, shp = items[int(rng.choice(len(items), p=sizes / sizes.sum()))]
    index = tuple(int(rng.integers(0, d)) for d in shp)
    bits = kv_bits if site == "kv" else SITE_BITS[site]
    return FaultSpec(site, stage, mode, name, index, int(rng.integers(0, bits)), step_of(stage), call)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval of a binomial proportion k / n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


TINY_FLOOR = 1e-6          # harness.TINY_FLOOR


def classify(dist: float, floor: float, nonfinite: bool, max_rel: float) -> tuple[str, bool]:
    """(class against the noise floor, critical against the fixed threshold). masked < 1 % of the floor <= tolerable
    < floor <= critical; a non-finite output is critical for both. An observation whose floor is tiny
    (harness.tiny_floor) gets no floor class ("excluded"); the fixed threshold still applies."""
    if nonfinite or not math.isfinite(dist):
        return "critical", True
    if floor < TINY_FLOOR:
        return "excluded", bool(max_rel > FIXED_REL)
    cls = "masked" if dist < 0.01 * floor else "tolerable" if dist < floor else "critical"
    return cls, bool(max_rel > FIXED_REL)


def cell_row(cell: tuple, rs: list[dict]) -> dict:
    """One fault_rates.csv row for cell (site, stage, mode) from its records. The floor classes and their rate and
    Wilson interval are counted over the records with a floor class (n - excluded); the fixed-threshold rate over
    all n."""
    n = len(rs)
    cnt = {c: sum(r["cls"] == c for r in rs) for c in ("masked", "tolerable", "critical", "excluded")}
    nf = n - cnt["excluded"]
    cf = sum(bool(r["crit_fixed"]) for r in rs)
    lo, hi = wilson(cnt["critical"], nf)
    flo, fhi = wilson(cf, n)
    return {"site": cell[0], "stage": cell[1], "mode": cell[2], "system": system_of(cell[1], cell[0]),
            "n": n, **cnt, "crit_fixed": cf, "rate": round(cnt["critical"] / nf, 5) if nf else float("nan"),
            "ci_lo": round(lo, 5), "ci_hi": round(hi, 5), "rate_fixed": round(cf / n, 5),
            "ci_fixed_lo": round(flo, 5), "ci_fixed_hi": round(fhi, 5),
            "nonfinite": sum(bool(r["nonfinite"]) for r in rs),
            "median_dist": round(float(np.median([r["dist"] if r["dist"] is not None else math.inf
                                                  for r in rs])), 6)}


def bit_table(records: list[dict]) -> list[dict]:
    """Campaign records pooled over stages -> one row per (site, mode, bit) with n, critical (noise floor),
    crit_fixed, nonfinite and the two rates. Sites in the order weight, acc, kv; transient before persistent."""
    site_order = {"weight": 0, "acc": 1, "kv": 2}
    mode_order = {"transient": 0, "persistent": 1}
    cnt = {}
    for r in records:
        c = cnt.setdefault((r["site"], r["mode"], int(r["bit"])), [0, 0, 0, 0])
        c[0] += 1
        c[1] += r["cls"] == "critical"
        c[2] += bool(r["crit_fixed"])
        c[3] += bool(r["nonfinite"])
    keys = sorted(cnt, key=lambda k: (site_order.get(k[0], 9), mode_order.get(k[1], 9), k[2]))
    return [{"site": s, "mode": m, "bit": b, "n": n, "critical": c, "crit_fixed": cf, "nonfinite": nf,
             "rate": round(c / n, 5), "rate_fixed": round(cf / n, 5)}
            for (s, m, b), (n, c, cf, nf) in ((k, cnt[k]) for k in keys)]


class FaultHook:
    """The `fault` callable given to quant.QuantSim. `spec` = None disables it. The campaign sets `step` (0 during
    the prefix, j during denoising step j) and clears `calls` at each stage boundary. `value`, if set, replaces the
    element instead of flipping a bit (used by tests)."""

    def __init__(self):
        self.spec: FaultSpec | None = None
        self.step = 0
        self.calls: dict = {}
        self.value = None
        self.hits = 0

    def reset(self, spec: FaultSpec | None, value=None):
        self.spec, self.value, self.hits, self.calls, self.step = spec, value, 0, {}, 0

    def _active(self) -> bool:
        sp = self.spec
        if sp.stage in ("vision", "prefix"):
            return self.step == 0
        if sp.mode == "persistent":
            return self.step >= 1
        return self.step == sp.step

    def __call__(self, site: str, name: str, t):
        sp = self.spec
        if sp is None or site != sp.site or name != sp.layer:
            return t
        c = self.calls.get(name, 0)
        self.calls[name] = c + 1
        if not self._active() or (sp.mode == "transient" and c != sp.call):
            return t
        t = t.clone()
        if self.value is not None:
            t[sp.index] = self.value
        elif site == "weight":
            t[sp.index] = flip_bit_int8(int(t[sp.index]), sp.bit)
        else:
            t[sp.index] = flip_bit_int32(int(t[sp.index]), sp.bit)
        self.hits += 1
        return t
