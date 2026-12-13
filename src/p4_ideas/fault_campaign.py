"""B1 fault-injection campaign on SmolVLA's int8 emulation (part 4 Track B, Task 5).

  fault_campaign.py run [--cells main|persistent|all|<site:stage:mode>,...] [--n 2000] [--workers 3] [--threads 4]
  fault_campaign.py summarize          -> results/p4_ideas/fault_rates.csv, fault_bits.csv
  fault_campaign.py extend             cells with a critical rate below 5 %: more injections (spec rule, up to 20,000)

Every injection: one observation (injection i uses observation i mod 20), noise seed 0, one fault (faults.py),
compared with the fault-free int8 run of the same observation and seed. The scheme and scales come from the
accuracy gate (results/p4_ideas/accuracy_gate.csv, raw/scales.pkl). Per observation the fault-free prefix (KV
cache, prefix embeddings) and the ten clean velocities are computed once: a System-1 fault at step j replays the
clean velocities of steps 1..j-1 and runs only steps j..10; a fault in the VLM prefix reuses the clean
embeddings (unless it hits state_proj). Raw records go to results/p4_ideas/raw/faults_w<worker>.jsonl (resumable).
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faults as F  # noqa: E402
import harness as H  # noqa: E402

RAW = H.RESULTS / "raw"
N_OBS = 20
SEED = 0
MAIN_CELLS = ([("weight", s, "transient") for s in F.STAGES] + [("acc", s, "transient") for s in F.STAGES]
              + [("kv", s, "transient") for s in F.STAGES if s.startswith("expert_")])
PERSISTENT_CELLS = [("weight", "vision", "persistent"), ("weight", "expert", "persistent"),
                    ("kv", "expert", "persistent")]


def chosen_scheme() -> str:
    lines = (H.RESULTS / "accuracy_gate.csv").read_text().splitlines()
    tag = lines[-1].split("chosen:")[1].strip()
    if tag == "None":
        raise SystemExit("the accuracy gate chose no scheme")
    return tag


def action_ranges(repo: str = H.DEFAULT_REPO, dims: int = H.ACTION_DIM) -> np.ndarray:
    """Range of each action dimension in normalized (mean / std) units: (max - min) / std."""
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    st = LeRobotDatasetMetadata(repo).stats["action"]
    return ((np.asarray(st["max"]) - np.asarray(st["min"])) / np.asarray(st["std"]))[:dims]


@dataclass
class ObsState:
    obs: dict
    embs: object
    pad: object
    att: object
    cache: object
    velocities: list
    clean: np.ndarray           # executed actions of the fault-free int8 run
    floor: float
    cache_snap: list = None     # copies of the prefix K/V per layer, to check that no injection leaves a change


def cache_tensors(cache) -> list:
    return [(lay.keys, lay.values) for lay in cache.past_key_values.layers]


class Context:
    """The policy inside one QuantSim with a FaultHook, the floors and the action ranges."""

    def __init__(self, policy, scales, scheme, floors, ranges):
        import quant as Q
        self.policy, self.scales, self.scheme, self.floors, self.ranges = policy, scales, scheme, floors, ranges
        self.hook = F.FaultHook()
        self.qs = Q.QuantSim(policy, scales, scheme, fault=self.hook)
        self.qs.__enter__()
        self.kv_bits = 8 if "attn-int8" in scheme else 16

    @classmethod
    def build(cls, policy, observations, floors: dict, scheme: str, scales=None):
        import quant as Q
        if scales is None:
            path = RAW / "scales.pkl"
            scales = Q.load_scales(path) if path.exists() else Q.calibrate(policy, observations)
        return cls(policy, scales, scheme, floors, action_ranges())

    def close(self):
        self.qs.__exit__(None, None, None)

    def _step(self, j):
        self.hook.step = j
        self.hook.calls = {}

    def prepare(self, obs) -> ObsState:
        self.hook.reset(None)
        embs, pad, att = H.prefix_embed(self.policy, obs)
        cache = H.prefix_vlm(self.policy, embs, pad, att)
        vs = []
        chunk = H.denoise(self.policy, cache, H.noise_for(self.policy, SEED), step_hook=self._step, record=vs)
        snap = [(k.clone(), v.clone()) for k, v in cache_tensors(cache)]
        return ObsState(obs, embs, pad, att, cache, vs, H.executed(chunk.numpy()), self.floors[obs["obs_id"]], snap)

    # ---- shapes of every fault site, from one clean run
    def shapes(self, st: ObsState) -> dict:
        """{(site, stage group): {name: [shape per call]}} with stage group vision / prefix / expert."""
        import torch
        out: dict = {}
        for name, mod in self.policy.model.named_modules():
            if isinstance(mod, torch.nn.Linear) and not name.endswith("lm_head"):
                out.setdefault(("weight", F.stage_of(name)), {})[name] = [tuple(mod.weight.shape)]
        rec: dict = {}
        hook = self.hook

        class Rec:
            def __call__(self, site, name, t):
                if site == "acc" and hook.step in (0, 1):
                    rec.setdefault((hook.step, name), []).append(tuple(t.shape))
                return t
        saved = self.qs.inst.fault
        self.qs.inst.fault = Rec()
        try:
            self.hook.reset(None)
            cache = H.prefix_vlm(self.policy, *H.prefix_embed(self.policy, st.obs))
            H.denoise(self.policy, cache, H.noise_for(self.policy, SEED), step_hook=self._step)
        finally:
            self.qs.inst.fault = saved
        for (step, name), calls in rec.items():
            g = F.stage_of(name)
            if (step == 0) == (g != "expert"):
                out.setdefault(("acc", g), {})[name] = calls
        for li, layer in enumerate(st.cache.past_key_values.layers):
            out.setdefault(("kv", "expert"), {})[f"kv.{li}.k"] = [tuple(layer.keys.shape)]
            out.setdefault(("kv", "expert"), {})[f"kv.{li}.v"] = [tuple(layer.values.shape)]
        return out

    # ---- KV faults act on the cache tensors
    def _kv_flip(self, st: ObsState, spec: F.FaultSpec):
        """Corrupt one cache element; returns a function that restores it. The expert's self-attention layers
        replace their cache tensors at every step (torch.cat with the suffix K/V, then crop to the prefix), so the
        restore writes into the layer's current tensor, not the one corrupted here (the corrupted value was copied
        into the current one)."""
        import torch
        _, li, kind = spec.layer.split(".")
        layer = st.cache.past_key_values.layers[int(li)]

        def cur():
            return layer.keys if kind == "k" else layer.values
        t = cur()
        old = t[spec.index].clone()
        if self.kv_bits == 8:
            segs = self.qs.kv_scale(int(li))
            pos = spec.index[2]
            s = next(seg[2] if kind == "k" else seg[3] for seg in segs if seg[0] <= pos < seg[1])
            q = int(torch.round(old.float() / s))
            t[spec.index] = F.flip_bit_int8(q, spec.bit) * s
        else:
            bits = int(old.to(torch.bfloat16).view(torch.int16)) & 0xFFFF
            nb = F.flip_bit_bf16(bits, spec.bit)
            nb = nb - 65536 if nb >= 32768 else nb
            t[spec.index] = torch.tensor(nb, dtype=torch.int16).view(torch.bfloat16).to(t.dtype)

        def restore():
            cur()[spec.index] = old
        return restore

    def inject(self, st: ObsState, spec: F.FaultSpec, value=None) -> dict:
        """One injection; returns the raw record."""
        noise = H.noise_for(self.policy, SEED)
        restore = None
        self.hook.reset(spec if spec.site != "kv" else None, value)
        t0 = time.perf_counter()
        try:
            if spec.stage in ("vision", "prefix"):
                if spec.stage == "prefix" and spec.layer != "state_proj":
                    cache = H.prefix_vlm(self.policy, st.embs, st.pad, st.att)
                else:
                    cache = H.prefix_vlm(self.policy, *H.prefix_embed(self.policy, st.obs))
                chunk = H.denoise(self.policy, cache, noise, step_hook=self._step)
            else:
                start = spec.step if spec.mode == "transient" else 1
                if spec.site == "kv":
                    state = {}

                    def step_hook(j):
                        self._step(j)
                        if j == start:
                            state["restore"] = self._kv_flip(st, spec)
                        elif spec.mode == "transient" and j == start + 1:
                            state.pop("restore")()
                    chunk = H.denoise(self.policy, st.cache, noise, step_hook=step_hook, replay=st.velocities,
                                      start=start)
                    restore = state.pop("restore", None)
                else:
                    chunk = H.denoise(self.policy, st.cache, noise, step_hook=self._step, replay=st.velocities,
                                      start=start)
        finally:
            if restore is not None:
                restore()
            hits = self.hook.hits
            self.hook.reset(None)
        if spec.site == "kv" and st.cache_snap is not None:
            import torch
            for (k0, v0), (k, v) in zip(st.cache_snap, cache_tensors(st.cache)):
                if not (torch.equal(k, k0) and torch.equal(v, v0)):
                    raise RuntimeError(f"KV injection {spec} left the prefix cache changed")
        y = H.executed(chunk.float().numpy())
        nonfinite = not bool(np.isfinite(y).all())
        if nonfinite:
            dist, max_rel = math.inf, math.inf
        else:
            dist = H.action_distance(y, st.clean)
            max_rel = float(np.max(np.abs(y - st.clean) / self.ranges[None, :]))
        cls, crit_fixed = F.classify(dist, st.floor, nonfinite, max_rel)
        rec = {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(spec).items()}
        rec.update(obs_id=st.obs["obs_id"], seed=SEED, dist=dist if math.isfinite(dist) else None,
                   floor=st.floor, cls=cls, crit_fixed=crit_fixed, nonfinite=nonfinite,
                   max_rel=max_rel if math.isfinite(max_rel) else None,
                   hits=hits if spec.site != "kv" else 1, seconds=round(time.perf_counter() - t0, 3))
        return rec


# ---------------------------------------------------------------- campaign driver

def cell_key(cell) -> str:
    return ":".join(cell)


def spec_for(cell, i: int, shapes: dict, kv_bits: int) -> F.FaultSpec:
    """The i-th fault of a cell, reproducible: rng seeded by (cell, i)."""
    site, stage, mode = cell
    group = "expert" if stage.startswith("expert") else stage
    rng = np.random.default_rng([zlib.crc32(cell_key(cell).encode()), i])
    return F.sample_fault(stage, site, mode, rng, shapes[(site, group)], kv_bits)


def done_keys(paths) -> set:
    keys = set()
    for p in paths:
        if p.exists():
            for line in p.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                keys.add((r["site"], r["stage"], r["mode"], r["i"]))
    return keys


def worker(w: int, n_workers: int, cells: list, n: int, threads: int, lo: int = 0):
    """Worker w handles the observations with obs_id % n_workers == w, for every cell, injections lo..n-1."""
    H.THREADS = threads
    policy = H.load_policy()
    obs_all = H.load_observations(n=N_OBS)
    floors = {int(r["obs_id"]): float(r["floor"]) for r in csv.DictReader((H.RESULTS / "noise_floor.csv").open())}
    ctx = Context.build(policy, obs_all, floors, chosen_scheme())
    mine = [o for o in obs_all if o["obs_id"] % n_workers == w]
    out = RAW / f"faults_w{w}.jsonl"
    done = done_keys(RAW.glob("faults_w*.jsonl"))
    states = {}
    shapes = None
    with out.open("a") as f:
        for i in range(lo, n):
            o_id = i % N_OBS
            if o_id % n_workers != w:
                continue
            todo = [c for c in cells if (c[0], c[1], c[2], i) not in done]
            if not todo:
                continue
            if o_id not in states:
                states[o_id] = ctx.prepare(next(o for o in mine if o["obs_id"] == o_id))
                if shapes is None:
                    shapes = ctx.shapes(states[o_id])
            st = states[o_id]
            for cell in todo:
                rec = ctx.inject(st, spec_for(cell, i, shapes, ctx.kv_bits))
                rec["i"] = i
                f.write(json.dumps(rec) + "\n")
                f.flush()
    ctx.close()


def run(cells: list, n: int, n_workers: int, threads: int, lo: int = 0):
    import multiprocessing as mp
    RAW.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(w, n_workers, cells, n, threads, lo)) for w in range(n_workers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()


def load_records() -> list[dict]:
    recs = []
    for p in sorted(RAW.glob("faults_w*.jsonl")):
        for line in p.read_text().splitlines():
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return recs


def summarize():
    """-> results/p4_ideas/fault_rates.csv, one row per cell, and fault_bits.csv, one row per (site, mode, bit)."""
    from collections import defaultdict
    by = defaultdict(list)
    recs = load_records()
    for r in recs:
        by[(r["site"], r["stage"], r["mode"])].append(r)
    order = {c: k for k, c in enumerate(MAIN_CELLS + PERSISTENT_CELLS)}
    rows = []
    for cell in sorted(by, key=lambda c: order.get(c, 999)):
        rs = by[cell]
        n = len(rs)
        cnt = {c: sum(r["cls"] == c for r in rs) for c in ("masked", "tolerable", "critical")}
        cf = sum(bool(r["crit_fixed"]) for r in rs)
        lo, hi = F.wilson(cnt["critical"], n)
        flo, fhi = F.wilson(cf, n)
        rows.append({"site": cell[0], "stage": cell[1], "mode": cell[2], "system": F.system_of(cell[1], cell[0]),
                     "n": n, **cnt, "crit_fixed": cf, "rate": round(cnt["critical"] / n, 5),
                     "ci_lo": round(lo, 5), "ci_hi": round(hi, 5), "rate_fixed": round(cf / n, 5),
                     "ci_fixed_lo": round(flo, 5), "ci_fixed_hi": round(fhi, 5),
                     "nonfinite": sum(bool(r["nonfinite"]) for r in rs),
                     "median_dist": round(float(np.median([r["dist"] if r["dist"] is not None else math.inf
                                                           for r in rs])), 6)})
    out = H.RESULTS / "fault_rates.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bits = F.bit_table(recs)
    with (H.RESULTS / "fault_bits.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bits[0]))
        w.writeheader()
        w.writerows(bits)
    return rows


def parse_cells(arg: str) -> list:
    if arg == "main":
        return MAIN_CELLS
    if arg == "persistent":
        return PERSISTENT_CELLS
    if arg == "all":
        return MAIN_CELLS + PERSISTENT_CELLS
    return [tuple(c.split(":")) for c in arg.split(",")]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summarize"])
    ap.add_argument("--cells", default="main")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "run":
        run(parse_cells(a.cells), a.n, a.workers, a.threads, a.lo)
    else:
        for r in summarize():
            print(r)
