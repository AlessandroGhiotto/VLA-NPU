"""B2 step 1 (spec Track B2, idea 5): how many image patches and encoder tokens stay unchanged between two runs of a
vision encoder, on real robot video, as a function of the gap between the two runs and of a change threshold.

Change measure (Claude's call, stated in the memo): mean absolute pixel difference (0-255, averaged over the patch's
pixels and the three colour channels) between the two frames after each frame is resized the way the model's
preprocessing resizes it. A patch is static when that mean is below the threshold. A token is static when every
valid patch in its group is static (a token made by pixel shuffle / patch merging from g x g patches changes when any
of them changes). Patches that are entirely padding are excluded from every count (`padded_share` reports them).

Encoder layouts (image side after resizing, patch side, patches per token side, resize rule), from
configs/p2/models/*.json and the part-2 recorders:
  smolvla      512, 16, 4   pad top-left (lerobot resize_with_pad)   -> 32 x 32 patches, 64 tokens per image
  pi05         224, 14, 1   pad centred (openpi resize_with_pad)     -> 256 tokens
  groot        256, 16, 2   centre crop to square, resize (shortest_image_edge 256) -> 256 patches, 64 tokens
  robodual_gen 224, 14, 1   stretch (OpenVLA resize-naive)           -> 256 tokens (DINOv2 and SigLIP same grid)
  robodual_spec 224, 16, 1  stretch (specialist DINO ViT, 197 = 196 + CLS) -> 196 tokens; System-1 encoder, 15 Hz (20 Hz in the committed results)
  ticvla       448, 14, 2   stretch (InternVL, one 448 tile)         -> 1024 patches, 256 tokens; S2 and the
                                                                         System-1 `policy_encode` (10 Hz) use it
CLI (external/venv-p4/bin/python, needs video decoding): writes results/p4_ideas/static_fraction.csv.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
GAPS = [0.033, 0.05, 0.1, 0.27, 0.5, 1.0, 2.0, 4.0]
THRESHOLDS = [2, 4, 8, 16]


@dataclass(frozen=True)
class Layout:
    name: str
    image_px: int
    patch_px: int
    group: int
    fit: str            # stretch | pad_tl | pad_center | crop


LAYOUTS = {
    "smolvla": Layout("smolvla", 512, 16, 4, "pad_tl"),
    "pi05": Layout("pi05", 224, 14, 1, "pad_center"),
    "groot": Layout("groot", 256, 16, 2, "crop"),
    "robodual_gen": Layout("robodual_gen", 224, 14, 1, "stretch"),
    "robodual_spec": Layout("robodual_spec", 224, 16, 1, "stretch"),
    "ticvla": Layout("ticvla", 448, 14, 2, "stretch"),
}


@dataclass
class Mask:
    patch_static: np.ndarray      # (P, P) bool
    patch_valid: np.ndarray       # (P, P) bool: not entirely padding
    token_static: np.ndarray      # (T, T) bool, T = P / group
    token_valid: np.ndarray       # (T, T) bool: at least one valid patch


def gap_frames(fps: float, gap_s: float) -> tuple[int, float]:
    """Whole frames for a requested gap (nearest, at least 1) and the gap in seconds that this really is."""
    n = max(1, int(round(gap_s * fps)))
    return n, n / fps


def prepare(frame: np.ndarray, layout: Layout) -> tuple[np.ndarray, np.ndarray]:
    """(image_px x image_px x 3 float32 image, (P, P) bool valid-patch grid) for one uint8 HxWx3 frame."""
    h, w = frame.shape[:2]
    s = layout.image_px
    p = s // layout.patch_px
    valid_px = np.ones((s, s), dtype=bool)
    if layout.fit == "stretch":
        img = np.asarray(Image.fromarray(frame).resize((s, s), Image.BILINEAR), dtype=np.float32)
    elif layout.fit == "crop":
        c = min(h, w)
        y0, x0 = (h - c) // 2, (w - c) // 2
        img = np.asarray(Image.fromarray(frame[y0:y0 + c, x0:x0 + c]).resize((s, s), Image.BILINEAR),
                         dtype=np.float32)
    else:
        r = min(s / h, s / w)
        nh, nw = int(h * r), int(w * r)
        small = np.asarray(Image.fromarray(frame).resize((nw, nh), Image.BILINEAR), dtype=np.float32)
        img = np.zeros((s, s, 3), dtype=np.float32)
        if layout.fit == "pad_tl":
            y0, x0 = s - nh, s - nw
        else:
            y0, x0 = (s - nh) // 2, (s - nw) // 2
        img[y0:y0 + nh, x0:x0 + nw] = small
        valid_px[:] = False
        valid_px[y0:y0 + nh, x0:x0 + nw] = True
    valid = valid_px.reshape(p, layout.patch_px, p, layout.patch_px).any(axis=(1, 3))
    return img, valid


def _patch_change(a: np.ndarray, b: np.ndarray, patch: int) -> np.ndarray:
    p = a.shape[0] // patch
    d = np.abs(a - b).reshape(p, patch, p, patch, -1)
    return d.mean(axis=(1, 3, 4))


def _tokens(patch_static, patch_valid, g):
    p = patch_static.shape[0]
    t = p // g
    st = (patch_static | ~patch_valid).reshape(t, g, t, g).all(axis=(1, 3))
    tv = patch_valid.reshape(t, g, t, g).any(axis=(1, 3))
    return st & tv, tv


def static_mask(prev: np.ndarray, cur: np.ndarray, layout: Layout, thr: float,
                valid: np.ndarray | None = None) -> Mask:
    """Static patches and tokens between two uint8 frames. `valid` (P x P bool) overrides the layout's own padding
    grid (used by tests)."""
    a, v = prepare(prev, layout)
    b, _ = prepare(cur, layout)
    if valid is not None:
        v = valid
    ps = (_patch_change(a, b, layout.patch_px) < thr) & v
    ts, tv = _tokens(ps, v, layout.group)
    return Mask(ps, v, ts, tv)


def static_fraction(frames: np.ndarray, fps: float, gap_s: float, layout: Layout, thresholds,
                    valid: np.ndarray | None = None, stride: int = 1) -> list[dict]:
    """Mean static fractions over all frame pairs (t, t + gap) of one camera's frames (T x H x W x 3 uint8), pairs
    starting every `stride` frames. One dict per threshold."""
    n, actual = gap_frames(fps, gap_s)
    starts = list(range(0, len(frames) - n, stride))
    prepared = {}

    def prep(i):
        if i not in prepared:
            prepared[i] = prepare(frames[i], layout)
        return prepared[i]

    out = []
    sums = {t: [0.0, 0.0] for t in thresholds}
    pad = 0.0
    for i in starts:
        a, v = prep(i)
        b, _ = prep(i + n)
        if valid is not None:
            v = valid
        ch = _patch_change(a, b, layout.patch_px)
        for t in thresholds:
            ps = (ch < t) & v
            ts, tv = _tokens(ps, v, layout.group)
            sums[t][0] += ps.sum() / v.sum()
            sums[t][1] += ts.sum() / tv.sum()
        pad += 1.0 - v.mean()
        prepared.pop(i, None)
    k = max(len(starts), 1)
    for t in thresholds:
        out.append({"gap_s_requested": gap_s, "gap_frames": n, "gap_s_actual": round(actual, 4), "threshold": t,
                    "frac_patches": float(sums[t][0] / k) if starts else float("nan"),
                    "frac_tokens": float(sums[t][1] / k) if starts else float("nan"),
                    "padded_share": float(pad / k) if starts else float("nan"), "n_pairs": len(starts)})
    return out


# ---------------------------------------------------------------- CLI

DATASETS = {   # repo id -> loader and {camera key: moving camera?}
    "lerobot/svla_so100_pickplace": {"loader": "lerobot",
                                     "cameras": {"observation.images.top": False, "observation.images.wrist": True}},
    # LeRobot v2.0 format, images as PNG in the parquet files (HuggingFaceVLA/libero's episode metadata does not
    # match its data files, so it cannot be loaded by episode)
    "physical-intelligence/libero": {"loader": "parquet_v2", "cameras": {"image": False, "wrist_image": True}},
}
RAW = ROOT / "results" / "p4_ideas" / "raw"


def frames_lerobot(ds, episode: int, cameras) -> dict:
    """{camera: T x H x W x 3 uint8} for one episode of a LeRobotDataset (decoded frame by frame)."""
    idx = [i for i in range(len(ds.hf_dataset)) if int(ds.hf_dataset[i]["episode_index"]) == episode]
    out = {c: [] for c in cameras}
    for i in idx:
        item = ds[i]
        for c in cameras:
            out[c].append((item[c].permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8))
    return {c: np.stack(v) for c, v in out.items()}


def frames_parquet_v2(repo: str, info: dict, episode: int, cameras) -> dict:
    """{camera: T x H x W x 3 uint8} for one episode of a LeRobot v2.0 dataset with images stored in the parquet."""
    import io
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image
    name = info["data_path"].format(episode_chunk=episode // info["chunks_size"], episode_index=episode)
    t = pq.read_table(hf_hub_download(repo, name, repo_type="dataset"), columns=list(cameras))
    return {c: np.stack([np.asarray(Image.open(io.BytesIO(v["bytes"])).convert("RGB"))
                         for v in t.column(c).to_pylist()]) for c in cameras}


def run_dataset(repo: str, n_episodes: int = 6, seed: int = 0) -> Path:
    """Static fractions of n_episodes random episodes of one dataset -> results/p4_ideas/raw/static_<repo>.csv."""
    import csv
    import json
    spec = DATASETS[repo]
    cams = spec["cameras"]
    if spec["loader"] == "lerobot":
        from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
        meta = LeRobotDatasetMetadata(repo)
        fps, total = meta.fps, meta.total_episodes
    else:
        from huggingface_hub import hf_hub_download
        info = json.load(open(hf_hub_download(repo, "meta/info.json", repo_type="dataset")))
        fps, total = info["fps"], info["total_episodes"]
    eps = sorted(np.random.default_rng(seed).choice(total, n_episodes, replace=False).tolist())
    if spec["loader"] == "lerobot":
        ds = LeRobotDataset(repo, episodes=eps)
    rows = []
    stride = max(1, int(round(fps / 10)))                       # pairs start every 0.1 s
    for e in eps:
        frames = frames_lerobot(ds, e, list(cams)) if spec["loader"] == "lerobot" else \
            frames_parquet_v2(repo, info, e, list(cams))
        for cam, moving in cams.items():
            for lay in LAYOUTS.values():
                for gap in GAPS:
                    for r in static_fraction(frames[cam], fps, gap, lay, THRESHOLDS, stride=stride):
                        rows.append({"dataset": repo, "episode": e, "camera": cam.split(".")[-1],
                                     "moving_camera": moving, "layout": lay.name, **r})
        print(repo, e, len(frames[cam]), "frames", flush=True)
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f"static_{repo.replace('/', '__')}.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return out


def main(argv=None):
    """static_patches.py [--force] [repo ...]: runs the datasets whose raw file is missing (all with --force), then
    joins every raw file into results/p4_ideas/static_fraction_episodes.csv and summarizes it."""
    import sys
    args = sys.argv[1:] if argv is None else argv
    force = "--force" in args
    repos = [a for a in args if a != "--force"] or list(DATASETS)
    for repo in repos:
        if force or not (RAW / f"static_{repo.replace('/', '__')}.csv").exists():
            run_dataset(repo)
    out = ROOT / "results" / "p4_ideas" / "static_fraction_episodes.csv"
    lines = []
    for repo in DATASETS:
        raw = RAW / f"static_{repo.replace('/', '__')}.csv"
        if raw.exists():
            part = raw.read_text().splitlines()
            lines += part if not lines else part[1:]
    out.write_text("\n".join(lines) + "\n")
    summarize(out)


def summarize(path: Path):
    """Mean over episodes -> results/p4_ideas/static_fraction.csv (one row per dataset, camera, layout, gap,
    threshold)."""
    import csv
    from collections import defaultdict
    acc = defaultdict(list)
    meta = {}
    for r in csv.DictReader(path.open()):
        if int(r["n_pairs"]) == 0:
            continue
        k = (r["dataset"], r["camera"], r["moving_camera"], r["layout"], r["gap_s_requested"], r["threshold"])
        acc[k].append((float(r["frac_patches"]), float(r["frac_tokens"]), float(r["padded_share"]), int(r["n_pairs"])))
        meta[k] = (r["gap_frames"], r["gap_s_actual"])
    rows = []
    for k, v in acc.items():
        a = np.array(v)
        rows.append({"dataset": k[0], "camera": k[1], "moving_camera": k[2], "layout": k[3],
                     "gap_s_requested": k[4], "gap_frames": meta[k][0], "gap_s_actual": meta[k][1],
                     "threshold": k[5], "frac_patches": round(a[:, 0].mean(), 4),
                     "frac_tokens": round(a[:, 1].mean(), 4), "frac_tokens_min_episode": round(a[:, 1].min(), 4),
                     "frac_tokens_max_episode": round(a[:, 1].max(), 4), "padded_share": round(a[:, 2].mean(), 4),
                     "episodes": len(v), "n_pairs": int(a[:, 3].sum())})
    out = path.parent / "static_fraction.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
