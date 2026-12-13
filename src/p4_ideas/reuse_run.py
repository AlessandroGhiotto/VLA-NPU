"""B2 step 2 (spec Track B2, idea 5): what token reuse does to SmolVLA's actions.

reuse_chunk(policy, obs_prev, obs_cur, static, seed): the chunk SmolVLA produces for obs_cur when the image tokens
marked static are not recomputed but taken from the run on obs_prev (VLA-Cache style):
  - the connector output (the image token embedding) of every static token comes from obs_prev's run;
  - the VLM prefix runs over these mixed embeddings, then, in every layer, the K and V entries at the static token
    positions are overwritten by obs_prev's cache entries;
  - every other token (dynamic image tokens, text, state) comes from obs_cur; denoising uses the same noise.
Stated approximation: the recomputed tokens attended, inside this prefix pass, to K/V of the reused tokens computed
from the mixed embeddings, not to obs_prev's cached K/V that a real partial recompute would read. The reused tokens'
own K/V are obs_prev's, as in a real reuse. The result is optimistic (closer to the full run than a real partial
recompute would be).

Static masks come from static_patches.static_mask with the SmolVLA layout (512 px, 16 px patches, 4 x 4 patches
per token, 8 x 8 tokens per camera) on the two raw frames.

`--fractions`: the static token fraction of every encoder layout on the same frames (gaps FRACTION_GAPS) ->
results/p4_ideas/reuse_layout_fractions.csv; reuse_cost.py uses these for the verdict, so the fraction and the
action effect come from the same frames (static_fraction.csv averages whole episodes, incl. the still start and end).

CLI (external/venv-p4/bin/python; background): SO-100 pairs (t, t + gap) at gaps 0.1, 0.27, 0.5, 1, 2 s and change
thresholds 2, 4, 8, 16 -> results/p4_ideas/reuse_actions.csv:
  gap_s, threshold, frac_tokens (static over valid image tokens, both cameras), dist_reuse (harness.chunk_distance:
  the executed actions of the reused and the full chunk, same noise), floor (noise floor of obs_cur, 10 seeds), below_floor,
  crit_fixed (some executed action moves by more than faults.FIXED_REL of its dimension's range), plus episode,
  frame, gap_frames, n_static, n_valid.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faults as F  # noqa: E402
import harness as H  # noqa: E402
import static_patches as SP  # noqa: E402

CAMERAS = ["observation.images.camera1", "observation.images.camera2"]      # order of policy.prepare_images
TOKENS = 64                      # image tokens per camera (8 x 8 after pixel shuffle)
GAPS = [0.1, 0.27, 0.5, 1.0, 2.0]
THRESHOLDS = SP.THRESHOLDS
OUT = H.RESULTS / "reuse_actions.csv"


def static_positions(policy, static: dict) -> np.ndarray:
    """Prefix positions of the static image tokens: camera c starts at c x (64 + 2 s) + s (s = 1 when the model adds
    image start / end tokens); token (i, j) of the 8 x 8 grid is at + 8 i + j (row-major, as the pixel shuffle
    groups patches)."""
    s = 1 if policy.model.add_image_special_tokens else 0
    pos = []
    for c, cam in enumerate(CAMERAS):
        base = c * (TOKENS + 2 * s) + s
        pos.extend(base + np.flatnonzero(np.asarray(static[cam]).reshape(-1)))
    return np.asarray(pos, dtype=np.int64)


class Prepared:
    """The parts of a reuse run that do not depend on the mask: obs_prev's embeddings and cache, obs_cur's
    embeddings and masks."""

    def __init__(self, policy, obs_prev, obs_cur):
        self.policy = policy
        ep, pp, ap = H.prefix_embed(policy, obs_prev)
        self.embs_p = ep
        self.cache_p = H.prefix_vlm(policy, ep, pp, ap)
        self.embs_c, self.pad_c, self.att_c = H.prefix_embed(policy, obs_cur)
        n_img = len(CAMERAS) * (TOKENS + 2 * (1 if policy.model.add_image_special_tokens else 0))
        assert self.embs_c.shape[1] > n_img, "prefix shorter than the two cameras' image tokens"

    def chunk(self, static: dict, seed: int):
        import torch
        idx = torch.as_tensor(static_positions(self.policy, static))
        embs = self.embs_c.clone()
        if len(idx):
            embs[:, idx] = self.embs_p[:, idx]
        cache = H.prefix_vlm(self.policy, embs, self.pad_c, self.att_c)
        if len(idx):
            for lay, lay_p in zip(cache.past_key_values.layers, self.cache_p.past_key_values.layers):
                lay.keys[:, :, idx] = lay_p.keys[:, :, idx]
                lay.values[:, :, idx] = lay_p.values[:, :, idx]
        return H.denoise(self.policy, cache, H.noise_for(self.policy, seed))


def reuse_chunk(policy, obs_prev, obs_cur, static: dict, seed: int):
    """The chunk for obs_cur with the static tokens reused from obs_prev (see the module docstring)."""
    return Prepared(policy, obs_prev, obs_cur).chunk(static, seed)


def frame_u8(obs: dict, cam: str) -> np.ndarray:
    """HxWx3 uint8 frame of one camera from a dataset item (C x H x W float in [0, 1])."""
    t = obs[cam]
    return (t.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)


def pair_masks(pair: dict, layout, thr: float) -> dict:
    """{camera: static_patches.Mask} between the pair's two frames."""
    return {c: SP.static_mask(frame_u8(pair["prev"], c), frame_u8(pair["cur"], c), layout, thr) for c in CAMERAS}


def pair_fraction(pair: dict, layout, thr: float) -> tuple[int, int]:
    """(static tokens, valid tokens) over both cameras of one pair, in one encoder layout."""
    m = pair_masks(pair, layout, thr)
    return int(sum(x.token_static.sum() for x in m.values())), int(sum(x.token_valid.sum() for x in m.values()))


def load_pairs(gap_s: float, n_pairs: int, seed: int = 0, repo: str = H.DEFAULT_REPO, episodes: int = 6) -> list:
    """n_pairs (prev, cur) observations gap_s apart (whole frames) inside one episode, from `episodes` episodes
    picked at random (seeded); frames evenly spread over each episode."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    meta = LeRobotDatasetMetadata(repo)
    gf, real = SP.gap_frames(meta.fps, gap_s)
    rng = np.random.default_rng(seed)
    eps = sorted(rng.choice(meta.total_episodes, size=min(episodes, meta.total_episodes), replace=False).tolist())
    ds = LeRobotDataset(repo, episodes=eps)
    bounds = {}
    for i in range(len(ds.hf_dataset)):
        e = int(ds.hf_dataset[i]["episode_index"])
        bounds.setdefault(e, [i, i])[1] = i
    per = [n_pairs // len(eps) + (1 if j < n_pairs % len(eps) else 0) for j in range(len(eps))]
    out = []

    def item(i):
        it = ds[int(i)]
        obs = {H.RENAME.get(k, k): v for k, v in it.items() if k != "action"}
        obs.update(episode=int(it["episode_index"]), frame=int(it["frame_index"]))
        return obs
    for e, k in zip(eps, per):
        lo, hi = bounds[e]
        if k == 0 or hi - gf <= lo:
            continue
        for i in np.linspace(lo, hi - gf, k + 2)[1:-1].astype(int):
            out.append({"prev": item(i), "cur": item(i + gf), "episode": e, "gap_frames": gf, "gap_s": real})
    return out


def run(n_pairs: int = 6, seed: int = 0, gaps=GAPS, thresholds=THRESHOLDS, out: Path = OUT):
    import fault_campaign as FC
    policy = H.load_policy()
    ranges = FC.action_ranges()
    layout = SP.LAYOUTS["smolvla"]
    rows = []
    for gap in gaps:
        for p in load_pairs(gap, n_pairs, seed):
            floor, chunks = H.noise_floor(policy, p["cur"], n_seeds=10)
            full = chunks[0]                                          # seed 0
            prep = Prepared(policy, p["prev"], p["cur"])
            for thr in thresholds:
                masks = pair_masks(p, layout, thr)
                n_st = int(sum(m.token_static.sum() for m in masks.values()))
                n_va = int(sum(m.token_valid.sum() for m in masks.values()))
                y = prep.chunk({c: m.token_static for c, m in masks.items()}, seed=0).numpy()
                dist = H.chunk_distance(y, full)
                ex = H.executed(y) - H.executed(full)
                max_rel = float(np.max(np.abs(ex) / ranges[None, :]))
                rows.append({"gap_s": round(p["gap_s"], 4), "threshold": thr,
                             "frac_tokens": round(n_st / n_va, 4) if n_va else 0.0,
                             "dist_reuse": round(dist, 5), "floor": round(floor, 5),
                             "below_floor": bool(dist < floor), "crit_fixed": bool(max_rel > F.FIXED_REL),
                             "max_rel": round(max_rel, 5), "episode": p["episode"],
                             "frame": p["cur"]["frame"], "gap_frames": p["gap_frames"],
                             "n_static": n_st, "n_valid": n_va})
            H._write_csv(out, rows)
            print(f"gap {gap}: episode {p['episode']} frame {p['cur']['frame']}: "
                  + ", ".join(f"thr {r['threshold']} frac {r['frac_tokens']:.2f} d {r['dist_reuse']:.3f}"
                              for r in rows[-len(thresholds):]) + f" (floor {floor:.3f})", flush=True)
    return rows


FRACTION_GAPS = [0.033, 0.05, 0.1, 0.27, 0.4, 0.5, 1.0, 2.0, 4.0]
FRACTIONS_OUT = H.RESULTS / "reuse_layout_fractions.csv"


def layout_fractions(n_pairs: int = 6, seed: int = 0, gaps=FRACTION_GAPS, out: Path = FRACTIONS_OUT):
    """Static token fraction of every encoder layout on the frames the action test samples (load_pairs, same seed
    and pairs per gap; extra gaps sampled the same way) -> reuse_layout_fractions.csv: gap_s, layout, threshold,
    frac_tokens (static over valid tokens summed over the pairs and both cameras), n_pairs."""
    rows = []
    for gap in gaps:
        pairs = load_pairs(gap, n_pairs, seed)
        for name, layout in SP.LAYOUTS.items():
            for thr in THRESHOLDS:
                st = va = 0
                for p in pairs:
                    a, b = pair_fraction(p, layout, thr)
                    st, va = st + a, va + b
                rows.append({"gap_s": round(pairs[0]["gap_s"], 4), "layout": name, "threshold": thr,
                             "frac_tokens": round(st / va, 4), "n_pairs": len(pairs)})
        H._write_csv(out, rows)
        print(f"gap {gap}: " + ", ".join(f"{r['layout']} {r['frac_tokens']:.2f}" for r in rows
                                         if r["threshold"] == 16 and r["gap_s"] == rows[-1]["gap_s"]), flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=6, help="pairs per gap")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fractions", action="store_true",
                    help="only the static fractions of every layout on the action test's frames (no model run)")
    a = ap.parse_args(argv)
    if a.fractions:
        layout_fractions(a.pairs, a.seed)
    else:
        run(a.pairs, a.seed)


if __name__ == "__main__":
    main(sys.argv[1:])
