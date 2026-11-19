#!/usr/bin/env python3
"""Op-level data flow of π0.7 per stage, on meta tensors (host venv). No code or weights are released, so the model
is assembled from the paper (papers/3.6-pi07.pdf, §IV and §VI-B), Gemma3-4B's public config
(configs/p2/models/gemma3_4b.json) and the π0/π0.5 action-expert design of openpi (external/openpi,
src/openpi/models/gemma.py, pi0.py).

  external/venv-p2/bin/python src/p2_workloads/record_pi07.py [--context full|min]
  -> results/p2_workloads/pi07/ops_<stage>.csv, stages.json          (full: history frames and subgoal images)
     results/p2_workloads/pi07_min/...                               (min: 3 cameras, no history, no subgoals)

Two contexts, the two ends the paper gives latencies for (appendix D: 38 ms for the minimal variant with 3 camera
inputs, 127 ms in the worst case with the MEM encoder and subgoal images, on one H100):
  min   3 cameras, current frame only, no subgoal images: 3 frames, 3x256 + 64 text + 1 state = 833 prefix tokens
  full  3 cameras x 6 frames (5 past + current) + 3 subgoal images: 21 frames, 1606 prefix tokens

From the paper: a 4B VLM backbone initialised from Gemma3-4B with a 400M vision encoder (Gemma3's SigLIP), an
860M flow-matching action expert with adaptive RMSNorm, 50 action tokens that attend bidirectionally to each other
and to the backbone, 5 denoising steps, 50 Hz control, 15-25 actions executed per chunk. Inputs: up to 4 cameras
(front, two wrists, optional rear), each with up to 6 history frames (stride 1 s) that the MEM-style encoder
compresses to one frame's tokens, up to 3 subgoal images (no rear), all resized to 448x448; text (task, subtask,
episode metadata, control mode); one state token per history frame; block-causal mask.

Stages and assumptions (each a parameter below):
  vision   SigLIP-So400m (27 layers, 1152 wide, 16 heads, MLP 4304, GELU-tanh) on one 448x448 frame = 32x32
           patches of 14; Gemma3 projector (2x2 average pool -> 256 tokens, RMSNorm, 1152x2560). x (3 cameras x 6
           history frames + 3 subgoal images) = 21 frames per inference (full context). Every frame goes through
           the whole encoder at every inference. This is an upper bound: the MEM encoder compresses the history
           in time and space (the MEM paper drops the tokens of past frames in the upper ViT layers, at a depth
           that is not published), and subgoal features could be reused until the subgoals change (every 4 s).
           256 tokens per image is the Gemma3 projector's output at 448 px with a 2x2 pool; the paper gives only
           the resolution.
  prefix   Gemma3-4B text decoder (34 layers, 2560 wide, 8 query / 4 KV heads of 256, MLP 10240 GELU-tanh gated,
           RMSNorm, q/k norm) over 3x256 observation + 3x256 subgoal + 64 text + 6 state tokens = 1606 tokens with
           a block-causal mask; it outputs the K/V of every layer for the expert (no LM head).
  denoise  the action expert, one step. The paper gives only its size; the π0 recipe (openpi's gemma_300m:
           width 1024, MLP 4096, attention layout of the backbone, one expert layer per backbone layer) with π0.5's
           adaptive RMSNorm (a width x 3*width modulation per norm) at Gemma3-4B's 34 layers gives 856M, i.e.
           860M with the action and time projections. 50 action tokens (action dim 32); each layer attends to
           the 1606 prefix K/V + its own 50 (concatenated, as in openpi), no mask. x5 steps.
Not modelled: classifier-free guidance on the episode metadata (optional at runtime; it duplicates the text and the
action tokens, about 2x the FLOPs of a denoising step at the same weight bytes), the high-level policy and the
world model (separate models that run asynchronously).
"""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src" / "common"), str(Path(__file__).resolve().parent)]

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402
from transformers import Gemma3Config  # noqa: E402
from transformers.models.gemma3.modeling_gemma3 import (Gemma3MultiModalProjector, Gemma3TextModel,  # noqa: E402
                                                        rotate_half)
from transformers.models.siglip.modeling_siglip import SiglipVisionModel  # noqa: E402

import record_common as RC  # noqa: E402
import record_ops  # noqa: E402

_ap = argparse.ArgumentParser()
_ap.add_argument("--context", choices=("full", "min"), default="full")
CONTEXT = _ap.parse_args().context
OUT = REPO / "results" / "p2_workloads" / ("pi07" if CONTEXT == "full" else "pi07_min")
CFG = json.loads((REPO / "configs" / "p2" / "models" / "gemma3_4b.json").read_text())

IMG = 448
CAMERAS, HISTORY, SUBGOALS = (3, 6, 3) if CONTEXT == "full" else (3, 1, 0)
TEXT_TOKENS, STATE_DIM, ACTION_DIM = 64, 32, 32
TOKENS_PER_IMAGE = CFG["mm_tokens_per_image"]                        # 256
L = (CAMERAS + SUBGOALS) * TOKENS_PER_IMAGE + TEXT_TOKENS + HISTORY  # 1606 (full) / 833 (min)
H, STEPS = 50, 5
EXPERT_WIDTH, EXPERT_MLP = 1024, 4096


class Vision(nn.Module):
    def __init__(self, tower, projector):
        super().__init__()
        self.tower, self.projector = tower, projector

    def forward(self, pixels):
        return self.projector(self.tower(pixel_values=pixels).last_hidden_state)


class Prefix(nn.Module):
    def __init__(self, lm, state_dim):
        super().__init__()
        self.layers, self.state_proj = lm.layers, nn.Linear(state_dim, lm.config.hidden_size, device="meta")

    def forward(self, tokens, state, cos_g, sin_g, cos_l, sin_l, mask):
        h = torch.cat((tokens, self.state_proj(state)), dim=1)
        kv = []
        for layer in self.layers:
            a = layer.self_attn
            x = layer.input_layernorm(h)                            # Gemma3DecoderLayer, keeping K/V for the expert
            shape = (*x.shape[:-1], -1, a.head_dim)
            q = a.q_norm(a.q_proj(x).view(shape)).transpose(1, 2)
            k = a.k_norm(a.k_proj(x).view(shape)).transpose(1, 2)
            v = a.v_proj(x).view(shape).transpose(1, 2)
            cos, sin = (cos_l, sin_l) if a.is_sliding else (cos_g, sin_g)
            q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=a.scaling)
            o = a.o_proj(o.transpose(1, 2).reshape(*x.shape[:-1], -1))
            h = h + layer.post_attention_layernorm(o)
            h = h + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
            kv += [k, v]
        return tuple(kv)


class AdaRMSNorm(nn.Module):
    """π0.5 adaptive RMSNorm: normalise, then scale / shift / gate from the time conditioning."""

    def __init__(self, w):
        super().__init__()
        self.mod = nn.Linear(w, 3 * w)

    def forward(self, x, cond):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        scale, shift, gate = self.mod(cond)[:, None].chunk(3, dim=-1)
        return x * (1 + scale) + shift, gate


class ExpertLayer(nn.Module):
    def __init__(self, w, mlp, heads, kv_heads, head_dim):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim
        self.q = nn.Linear(w, heads * head_dim, bias=False)
        self.k = nn.Linear(w, kv_heads * head_dim, bias=False)
        self.v = nn.Linear(w, kv_heads * head_dim, bias=False)
        self.o = nn.Linear(heads * head_dim, w, bias=False)
        self.gate = nn.Linear(w, mlp, bias=False)
        self.up = nn.Linear(w, mlp, bias=False)
        self.down = nn.Linear(mlp, w, bias=False)
        self.n1, self.n2 = AdaRMSNorm(w), AdaRMSNorm(w)

    def forward(self, x, cond, pk, pv, cos, sin):
        B, T, _ = x.shape
        h, g = self.n1(x, cond)
        q = self.q(h).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(h).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v(h).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        k, v = torch.cat((pk, k), dim=2), torch.cat((pv, v), dim=2)
        o = F.scaled_dot_product_attention(q, k, v)
        x = x + g * self.o(o.transpose(1, 2).reshape(B, T, -1))
        h, g = self.n2(x, cond)
        return x + g * self.down(F.gelu(self.gate(h), approximate="tanh") * self.up(h))


class Denoise(nn.Module):
    def __init__(self, tc, depth):
        super().__init__()
        w = EXPERT_WIDTH
        self.w = w
        self.action_in = nn.Linear(ACTION_DIM, w)
        self.time_in, self.time_out = nn.Linear(w, w), nn.Linear(w, w)
        self.layers = nn.ModuleList(ExpertLayer(w, EXPERT_MLP, tc["num_attention_heads"],
                                                tc["num_key_value_heads"], tc["head_dim"]) for _ in range(depth))
        self.norm = AdaRMSNorm(w)
        self.action_out = nn.Linear(w, ACTION_DIM)

    def forward(self, x_t, t, cos, sin, *kv):
        half = self.w // 2                                          # sinusoidal time embedding (openpi pi0.py)
        freq = torch.exp(-math.log(1e4) * torch.arange(half, device=t.device) / half)
        temb = torch.cat((torch.sin(t[:, None] * freq), torch.cos(t[:, None] * freq)), dim=-1)
        cond = F.silu(self.time_out(F.silu(self.time_in(temb))))
        h = self.action_in(x_t)
        for i, layer in enumerate(self.layers):
            h = layer(h, cond, kv[2 * i], kv[2 * i + 1], cos, sin)
        h, _ = self.norm(h, cond)
        return x_t - self.action_out(h) / STEPS


def build():
    cfg = Gemma3Config.from_dict(CFG)
    cfg.vision_config.image_size = IMG                               # 448: 32x32 patches, pooled 2x2 to 256 tokens
    tc = cfg.text_config
    with torch.device("meta"):
        tower = SiglipVisionModel._from_config(cfg.vision_config, attn_implementation="sdpa",
                                               dtype=torch.float32)
        projector = Gemma3MultiModalProjector(cfg)
        lm = Gemma3TextModel._from_config(tc, attn_implementation="sdpa", dtype=torch.float32)
        expert = Denoise(CFG["text_config"], tc.num_hidden_layers)
    return tower.eval(), projector.eval(), lm.eval(), expert.eval()


def main():
    tower, projector, lm, expert = build()
    tc = lm.config
    m = RC.meta
    kv_heads, hd = tc.num_key_value_heads, tc.head_dim
    stages = {
        "vision": (Vision(tower, projector), (m(1, 3, IMG, IMG),), CAMERAS * HISTORY + SUBGOALS, "S2"),
        "prefix": (Prefix(lm, STATE_DIM),
                   (m(1, L - HISTORY, tc.hidden_size), m(1, HISTORY, STATE_DIM), m(1, 1, L, hd), m(1, 1, L, hd),
                    m(1, 1, L, hd), m(1, 1, L, hd), torch.empty(1, 1, L, L, device="meta", dtype=torch.bool)),
                   1, "S2"),
        "denoise": (expert, (m(1, H, ACTION_DIM), m(1), m(1, 1, H, hd), m(1, 1, H, hd),
                             *[m(1, kv_heads, L, hd) for _ in range(2 * tc.num_hidden_layers)]), STEPS, "S1"),
    }
    meta = {"_model": {"name": "π0.7 (~5B)", "context": CONTEXT, "action_horizon": H, "steps": STEPS, "cameras": CAMERAS,
                       "history_frames": HISTORY, "subgoal_images": SUBGOALS, "image": IMG, "prefix_tokens": L,
                       "expert": {"width": EXPERT_WIDTH, "mlp": EXPERT_MLP, "depth": tc.num_hidden_layers}}}
    for stage, (mod, args, mult, system) in stages.items():
        with RC.sdpa_policy():
            rows, outs = record_ops.record(mod.eval(), args, device="meta")
        RC.write_stage(OUT, stage, rows)
        meta[stage] = {"multiplier": mult, "system": system, "outputs": outs, "params": RC.n_params(mod)}
        kinds = {}
        for r in rows:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        print(f"{stage:8s} x{mult:<2d} {system}  {len(rows):5d} ops  {RC.summarize(rows):9.2f} GFLOP  "
              f"{RC.n_params(mod) / 1e6:7.1f} M params  {kinds}")
    RC.write_meta(OUT, meta)
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
