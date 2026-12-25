"""SmolVLA on CPU for the part-4 feasibility tests (spec internal/archive/superpowers/specs/2026-12-12-part4-revised-design.md,
Track B). Run with external/venv-p4/bin/python (lerobot 0.7.1, torch 2.15.0+cpu, transformers 5.22.2, installed
2026-12-12 with `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` and
`pip install "lerobot[smolvla,dataset]"`).

One inference is split as the dual-rate model splits it:
  prefix(policy, obs)              System 2: vision encoder, connector, VLM prefix -> KV cache (PrefixCache)
  denoise(policy, cache, noise)    System 1: the 10 flow-matching steps of the action expert -> chunk (50 x 6)
The two calls repeat lerobot's VLAFlowMatching.sample_actions step by step (checked against it by
tests/test_p4_ideas_torch.py). The chunk is in the policy's normalized action space (before the unnormalizer).

Observations come from a public LeRobot dataset close to SmolVLA's pretraining data: lerobot/svla_so100_pickplace
(SO-100 arm, 50 episodes, 30 fps, cameras `top` and `wrist` at 640 x 480, one task). Camera mapping:
top -> observation.images.camera1, wrist -> observation.images.camera2. The checkpoint has three camera inputs and
`empty_cameras = 0`, so camera3 is absent and SmolVLA runs on two images (as the dataset has).

The NumPy functions (executed, action_distance, floor_from_runs) import no torch, so the host python3 can test them.
"""
import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPO = "lerobot/svla_so100_pickplace"
RENAME = {"observation.images.top": "observation.images.camera1",
          "observation.images.wrist": "observation.images.camera2"}
EXECUTED = 15            # realtime.MODELS["smolvla"]["s"]: actions executed per chunk
ACTION_DIM = 6
THREADS = int(os.environ.get("P4_THREADS", "4"))


# ---------------------------------------------------------------- NumPy part (no torch)

def executed(chunk) -> np.ndarray:
    """The executed part of a chunk: its first EXECUTED rows."""
    return np.asarray(chunk)[:EXECUTED]


def action_distance(a, b) -> float:
    """RMS difference over every element of two (executed) action arrays."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.sqrt(np.mean(d * d)))


def chunk_distance(a, b) -> float:
    """action_distance over the executed parts of two full chunks."""
    return action_distance(executed(a), executed(b))


TINY_FLOOR = 1e-6


def floor_from_runs(chunks) -> float:
    """Noise floor of one observation: median action_distance over all pairs of the executed parts of
    fault-free chunks that differ only in the flow-matching noise seed."""
    ex = [executed(c) for c in chunks]
    return float(np.median([action_distance(a, b) for a, b in combinations(ex, 2)]))


def pair_max_rel(chunks, ranges) -> list[float]:
    """Seed spread: for every pair of fault-free chunks, the largest |a - b| / range over the executed actions
    (the quantity the fixed threshold faults.FIXED_REL is compared with)."""
    ex = [executed(c) for c in chunks]
    r = np.asarray(ranges, dtype=np.float64)[None, :]
    return [float(np.max(np.abs(np.asarray(a, np.float64) - b) / r)) for a, b in combinations(ex, 2)]


def tiny_floor(floor: float) -> bool:
    """True when the floor is too small to use as a yardstick (such observations use the fixed threshold only)."""
    return floor < TINY_FLOOR


# ---------------------------------------------------------------- torch part

@dataclass
class PrefixCache:
    past_key_values: object          # transformers cache filled by the VLM prefix
    prefix_pad_masks: object         # (1, prefix_len) bool


def load_policy(path: str = "external/smolvla_base", repo_id: str = DEFAULT_REPO):
    """SmolVLA in eval mode on CPU, fp32, with its pre / post processors attached as policy.pre / policy.post.

    smolvla_base stores its normalizer stats only under robot-specific names (`so100-blue.buffer.action.*`, ...),
    so lerobot's normalizer finds no stats for `observation.state` or `action` and would pass both through
    unchanged. The state and action are normalized with the dataset's mean / std instead, as lerobot's own
    fine-tuning does for a pretrained checkpoint (lerobot_train.py: normalizer / unnormalizer overrides with
    dataset.meta.stats)."""
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    torch.set_num_threads(THREADS)
    p = ROOT / path if not Path(path).is_absolute() else Path(path)
    policy = SmolVLAPolicy.from_pretrained(str(p)).eval()
    policy.config.device = "cpu"
    stats = LeRobotDatasetMetadata(repo_id).stats
    cfg = policy.config
    pre_ov = {"device_processor": {"device": "cpu"},
              "normalizer_processor": {"stats": stats, "features": {**cfg.input_features, **cfg.output_features},
                                       "norm_map": cfg.normalization_mapping}}
    post_ov = {"device_processor": {"device": "cpu"},
               "unnormalizer_processor": {"stats": stats, "features": cfg.output_features,
                                          "norm_map": cfg.normalization_mapping}}
    policy.pre, policy.post = make_pre_post_processors(cfg, pretrained_path=str(p),
                                                       preprocessor_overrides=pre_ov, postprocessor_overrides=post_ov)
    return policy


def load_observations(repo_id: str = DEFAULT_REPO, n: int = 20, seed: int = 0, episodes: int = 5,
                      exclude=()) -> list[dict]:
    """n frames spread evenly over `episodes` episodes picked at random (seeded) from the dataset, never from the
    episodes in `exclude` (e.g. calibration data disjoint from the test observations). Each item: the dataset frame
    with cameras renamed (RENAME), plus `obs_id`, `episode`, `frame`."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    meta = LeRobotDatasetMetadata(repo_id)
    rng = np.random.default_rng(seed)
    if exclude:
        pool = [e for e in range(meta.total_episodes) if e not in set(exclude)]
        eps = sorted(rng.choice(pool, size=min(episodes, len(pool)), replace=False).tolist())
    else:
        eps = sorted(rng.choice(meta.total_episodes, size=min(episodes, meta.total_episodes),
                                replace=False).tolist())
    ds = LeRobotDataset(repo_id, episodes=eps)
    starts = {}
    for i in range(len(ds.hf_dataset)):
        e = int(ds.hf_dataset[i]["episode_index"])
        starts.setdefault(e, [i, i])[1] = i
    per = [n // len(eps) + (1 if j < n % len(eps) else 0) for j in range(len(eps))]
    out = []
    for e, k in zip(eps, per):
        lo, hi = starts[e]
        for idx in np.linspace(lo, hi, k + 2)[1:-1].astype(int):
            item = ds[int(idx)]
            obs = {RENAME.get(key, key): v for key, v in item.items() if key != "action"}
            obs.update(obs_id=len(out), episode=e, frame=int(item["frame_index"]))
            out.append(obs)
    return out


def _batch(policy, obs: dict) -> dict:
    keep = {k: v for k, v in obs.items() if k.startswith("observation.") or k == "task"}
    return policy.pre(keep)


def prefix_embed(policy, obs: dict):
    """First part of System 2: images through the vision encoder and connector, language embeddings, state
    projection -> (embeddings, pad mask, attention mask)."""
    import torch
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    m = policy.model
    with torch.no_grad():
        batch = _batch(policy, obs)
        images, img_masks = policy.prepare_images(batch)
        state = policy.prepare_state(batch)
        return m.embed_prefix(images, img_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK],
                              state=state)


def prefix_vlm(policy, embs, pad, att) -> PrefixCache:
    """Second part of System 2: the VLM layers over the prefix embeddings, filling the KV cache."""
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    m = policy.model
    with torch.no_grad():
        att2d = make_att_2d_masks(pad, att)
        pos = torch.cumsum(pad, dim=1) - 1
        _, pkv = m.vlm_with_expert.forward(attention_mask=att2d, position_ids=pos, past_key_values=None,
                                           inputs_embeds=[embs, None], use_cache=m.config.use_cache)
    return PrefixCache(pkv, pad)


def prefix(policy, obs: dict) -> PrefixCache:
    """System 2: the part of VLAFlowMatching.sample_actions up to the KV-cache fill."""
    return prefix_vlm(policy, *prefix_embed(policy, obs))


def noise_for(policy, seed: int):
    """The flow-matching start noise for one chunk, from a seeded generator: (1, chunk_size, max_action_dim)."""
    import torch
    g = torch.Generator().manual_seed(seed)
    c = policy.config
    return torch.randn((1, c.chunk_size, c.max_action_dim), generator=g, dtype=torch.float32)


def denoise(policy, cache: PrefixCache, noise, step_hook=None, record=None, replay=None, start: int = 1):
    """System 1: the num_steps Euler steps of the action expert. step_hook(j), j = 1..num_steps, is called before
    step j. record: list that receives each step's velocity. replay + start: steps before `start` return the
    velocities in `replay` instead of running the expert (the fault campaign restarts at the faulty step; the
    result equals a full run when the replayed velocities are the clean ones). Returns the normalized chunk
    (chunk_size x action dim), unpadded."""
    import torch
    from lerobot.policies.common.flow_matching import euler_integrate
    m = policy.model
    step = [0]

    def fn(x_t, t):
        step[0] += 1
        if replay is not None and step[0] < start:
            return replay[step[0] - 1]
        if step_hook is not None:
            step_hook(step[0])
        v = m.denoise_step(x_t=x_t, prefix_pad_masks=cache.prefix_pad_masks,
                           past_key_values=cache.past_key_values, timestep=t)
        if record is not None:
            record.append(v)
        return v

    with torch.no_grad():
        x = euler_integrate(fn, noise.clone(), m.config.num_steps)
    return x[0, :, :policy.config.action_feature.shape[0]]


def sample(policy, obs: dict, seed: int):
    return denoise(policy, prefix(policy, obs), noise_for(policy, seed))


def noise_floor(policy, obs: dict, n_seeds: int = 10) -> tuple[float, list[np.ndarray]]:
    """(floor, fault-free chunks for seeds 0..n_seeds-1); the prefix is computed once."""
    cache = prefix(policy, obs)
    chunks = [denoise(policy, cache, noise_for(policy, s)).numpy() for s in range(n_seeds)]
    return floor_from_runs(chunks), chunks


def reference_chunk(policy, obs: dict, noise):
    """lerobot's own predict_action_chunk with the given noise (normalized actions), for the split check."""
    import torch
    policy.reset()
    with torch.no_grad():
        return policy.predict_action_chunk(_batch(policy, obs), noise=noise)[0]


# ---------------------------------------------------------------- CLI

RESULTS = ROOT / "results" / "p4_ideas"


def _write_csv(path: Path, rows: list[dict]):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _timing():
    """Median of 5 prefix and 5 denoise calls on the first observation, and the process's peak RSS."""
    import resource
    import time
    policy = load_policy()
    obs = load_observations(n=1, episodes=1)[0]
    rows = []
    cache = prefix(policy, obs)
    for part, fn in (("prefix", lambda: prefix(policy, obs)),
                     ("denoise", lambda: denoise(policy, cache, noise_for(policy, 0)))):
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
        rows.append({"part": part, "seconds": round(float(np.median(ts)), 3), "torch_threads": THREADS})
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    for r in rows:
        r["peak_rss_gb"] = round(rss, 2)
    _write_csv(RESULTS / "harness_timing.csv", rows)
    print(rows)


def _floor(n_obs: int = 20):
    """Noise floor of n_obs observations -> results/p4_ideas/noise_floor.csv."""
    policy = load_policy()
    rows = []
    for obs in load_observations(n=n_obs):
        f, chunks = noise_floor(policy, obs)
        pairs = [action_distance(executed(a), executed(b)) for a, b in combinations(chunks, 2)]
        rows.append({"obs_id": obs["obs_id"], "episode": obs["episode"], "frame": obs["frame"],
                     "floor": round(f, 6), "p95_pair": round(float(np.percentile(pairs, 95)), 6),
                     "tiny_floor": tiny_floor(f)})
        print(rows[-1], flush=True)
    _write_csv(RESULTS / "noise_floor.csv", rows)
    fl = [r["floor"] for r in rows if not r["tiny_floor"]]
    print("pooled median", np.median(fl), "p95", np.percentile(fl, 95))


def _spread(n_obs: int = 20, n_seeds: int = 10):
    """Seed spread of the fault-free model on the floor's observations -> results/p4_ideas/seed_spread.csv: per
    observation, the median and p95 over seed pairs of max |a - b| / range and the share of pairs above the fixed
    threshold. It tells whether faults.FIXED_REL lies inside the model's own sampling spread."""
    import faults as F
    import fault_campaign as FC
    policy, ranges = load_policy(), FC.action_ranges()
    rows, pooled = [], []
    for obs in load_observations(n=n_obs):
        _, chunks = noise_floor(policy, obs, n_seeds=n_seeds)
        rel = pair_max_rel(chunks, ranges)
        pooled += rel
        rows.append({"obs_id": obs["obs_id"], "episode": obs["episode"], "frame": obs["frame"],
                     "median_max_rel": round(float(np.median(rel)), 5),
                     "p95_max_rel": round(float(np.percentile(rel, 95)), 5),
                     "share_over_fixed": round(float(np.mean(np.asarray(rel) > F.FIXED_REL)), 4)})
        print(rows[-1], flush=True)
    _write_csv(RESULTS / "seed_spread.csv", rows)
    print("pooled median", np.median(pooled), "share over fixed", np.mean(np.asarray(pooled) > F.FIXED_REL))


if __name__ == "__main__":
    import sys
    cmd = sys.argv[1]
    if cmd in ("floor", "spread"):
        {"floor": _floor, "spread": _spread}[cmd](int(sys.argv[2]) if len(sys.argv) > 2 else 20)
    else:
        {"timing": _timing}[cmd]()
