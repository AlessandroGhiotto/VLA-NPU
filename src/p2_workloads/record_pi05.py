#!/usr/bin/env python3
"""Op-level data flow of π0.5 per stage, on meta tensors (host venv). π0.5 is released (openpi), so every shape
comes from its code, not from assumptions: external/openpi/src/openpi/models_pytorch/{pi0_pytorch,gemma_pytorch}.py
(the PyTorch port of the inference path), models/gemma.py (variants), models/pi0_config.py (Pi0Config(pi05=True)),
models/tokenizer.py (prompt format). The numbers are collected in configs/p2/models/pi05.json.

  external/venv-p2/bin/python src/p2_workloads/record_pi05.py [--horizon 50] [--text-tokens 200]
  -> results/p2_workloads/pi05/ops_<stage>.csv, stages.json

Inference (PI0Pytorch.sample_actions):
  vision   SigLIP-So400m/14 (27 layers, 1152 wide, 16 heads of 72, MLP 4304, GELU-tanh, no pooling head) on one
           224x224 image = 16x16 = 256 patches, then the PaliGemma projector (Linear 1152 -> 2048). x3 images
           (base, left wrist, right wrist). A missing camera is fed as a masked image: it is still encoded.
  prefix   Gemma-2B (18 layers, 2048 wide, 8 query heads / 1 KV head of 256, gated MLP 16384, GELU-tanh, RMSNorm,
           no q/k norm) over 3x256 image tokens + 200 text tokens = 968 tokens. The text is padded to
           max_token_len = 200 (tokenizer.py), and π0.5's discretised state is part of it ("Task: ..., State:
           <one token per dimension>;\nAction: "). Attention is bidirectional over the whole prefix with a padding
           mask, so it is a masked attention. The prefix pass keeps the K/V of every layer for the expert (KV
           cache); openpi also computes the last layer's MLP and the final norm, whose output is not used.
  denoise  the action expert (Gemma-300M: 18 layers, 1024 wide, 8 query heads / 1 KV head of 256, MLP 4096), one
           step. π0.5 conditions on the flow time with adaptive RMSNorm: each of the 2 norms per layer and the
           final norm has a Linear(1024 -> 3x1024) giving scale, shift and a gate on the residual. H = 50 action
           tokens (pi05_base; pi05_droid uses 15, pi05_libero 10) attend to the 968 prefix K/V (padding mask) and
           to each other (bidirectional). x5 steps, as in the RTC
           paper's π0.5 experiment, which also gives the control settings (openpi's default num_steps is 10).
           The state is not an input of the expert (it is in the prefix).
Not modelled: the token embedding lookup (a gather) and the sqrt(width) scale of the text embeddings, the
sinusoidal time embedding (elementwise, 1 x 1024), image resizing on the host.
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
from transformers import GemmaConfig, SiglipVisionConfig  # noqa: E402
from transformers.models.gemma.modeling_gemma import GemmaModel, rotate_half  # noqa: E402
from transformers.models.siglip.modeling_siglip import SiglipVisionModel  # noqa: E402

import record_common as RC  # noqa: E402
import record_ops  # noqa: E402

CFG = json.loads((REPO / "configs" / "p2" / "models" / "pi05.json").read_text())
_ap = argparse.ArgumentParser()
_ap.add_argument("--horizon", type=int, default=CFG["action_horizon"]["pi05_base"])
_ap.add_argument("--text-tokens", type=int, default=CFG["max_token_len"])
_ap.add_argument("--out", default="pi05")
ARGS = _ap.parse_args()
OUT = REPO / "results" / "p2_workloads" / ARGS.out

V, G, E = CFG["vision"], CFG["vlm"], CFG["expert"]
IMG, CAMERAS = V["image_size"], CFG["cameras"]
TOKENS_PER_IMAGE = (IMG // V["patch_size"]) ** 2                    # 256
TEXT_TOKENS = ARGS.text_tokens                                      # 200, padded (state included)
L = CAMERAS * TOKENS_PER_IMAGE + TEXT_TOKENS                        # 968
H, STEPS, ACTION_DIM = ARGS.horizon, CFG["num_steps"], CFG["action_dim"]
NEG = -2.3819763e38                                                 # openpi's additive mask value


class Vision(nn.Module):
    """PaliGemma get_image_features: SigLIP last hidden state -> multi_modal_projector (one Linear)."""

    def __init__(self, tower):
        super().__init__()
        self.tower, self.projector = tower, nn.Linear(V["hidden_size"], V["projection_dim"])

    def forward(self, pixels):
        return self.projector(self.tower(pixel_values=pixels).last_hidden_state)


class Prefix(nn.Module):
    """Gemma-2B over the prefix, returning every layer's K/V (openpi: language_model.forward(use_cache=True))."""

    def __init__(self, lm):
        super().__init__()
        self.layers, self.norm = lm.layers, lm.norm

    def forward(self, h, cos, sin, mask):
        kv = []
        for layer in self.layers:
            a = layer.self_attn
            x = layer.input_layernorm(h)
            shape = (*x.shape[:-1], -1, a.head_dim)
            q = a.q_proj(x).view(shape).transpose(1, 2)
            k = a.k_proj(x).view(shape).transpose(1, 2)
            v = a.v_proj(x).view(shape).transpose(1, 2)
            q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=a.scaling)
            h = h + a.o_proj(o.transpose(1, 2).reshape(*x.shape[:-1], -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            kv += [k, v]
        return (self.norm(h), *kv)


class AdaRMSNorm(nn.Module):
    """openpi transformers_replace GemmaRMSNorm with cond: normalise, then Linear(cond) -> scale, shift, gate."""

    def __init__(self, w):
        super().__init__()
        self.dense = nn.Linear(w, 3 * w)

    def forward(self, x, cond):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        scale, shift, gate = self.dense(cond)[:, None].chunk(3, dim=-1)
        return x * (1 + scale) + shift, gate


class ExpertLayer(nn.Module):
    """One Gemma-300M layer of the expert as in gemma_pytorch.compute_layer_complete with only the suffix:
    adaRMS -> attention over [prefix K/V, own K/V] -> gated residual -> adaRMS -> gated MLP -> gated residual."""

    def __init__(self):
        super().__init__()
        w, hd = E["width"], E["head_dim"]
        self.heads, self.kv_heads, self.head_dim = E["num_heads"], E["num_kv_heads"], hd
        self.q = nn.Linear(w, self.heads * hd, bias=False)
        self.k = nn.Linear(w, self.kv_heads * hd, bias=False)
        self.v = nn.Linear(w, self.kv_heads * hd, bias=False)
        self.o = nn.Linear(self.heads * hd, w, bias=False)
        self.gate = nn.Linear(w, E["mlp_dim"], bias=False)
        self.up = nn.Linear(w, E["mlp_dim"], bias=False)
        self.down = nn.Linear(E["mlp_dim"], w, bias=False)
        self.n1, self.n2 = AdaRMSNorm(w), AdaRMSNorm(w)

    def forward(self, x, cond, pk, pv, cos, sin, mask):
        B, T, _ = x.shape
        h, g = self.n1(x, cond)
        q = self.q(h).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(h).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v(h).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        k, v = torch.cat((pk, k), dim=2), torch.cat((pv, v), dim=2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.head_dim ** -0.5)
        x = x + g * self.o(o.transpose(1, 2).reshape(B, T, -1))
        h, g = self.n2(x, cond)
        return x + g * self.down(F.gelu(self.gate(h), approximate="tanh") * self.up(h))


class Denoise(nn.Module):
    """PI0Pytorch.denoise_step for π0.5 plus the Euler update."""

    def __init__(self):
        super().__init__()
        w = E["width"]
        self.w = w
        self.action_in_proj = nn.Linear(ACTION_DIM, w)
        self.time_mlp_in, self.time_mlp_out = nn.Linear(w, w), nn.Linear(w, w)
        self.layers = nn.ModuleList(ExpertLayer() for _ in range(E["depth"]))
        self.norm = AdaRMSNorm(w)
        self.action_out_proj = nn.Linear(w, ACTION_DIM)

    def forward(self, x_t, t, cos, sin, mask, *kv):
        half = self.w // 2                       # create_sinusoidal_pos_embedding(min_period 4e-3, max_period 4)
        frac = torch.arange(half, device=t.device) / (half - 1)
        period = 4e-3 * (4.0 / 4e-3) ** frac
        arg = (2 * math.pi / period)[None] * t[:, None]
        temb = torch.cat((torch.sin(arg), torch.cos(arg)), dim=-1)
        cond = F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(temb))))
        h = self.action_in_proj(x_t)
        for i, layer in enumerate(self.layers):
            h = layer(h, cond, kv[2 * i], kv[2 * i + 1], cos, sin, mask)
        h, _ = self.norm(h, cond)
        return x_t - self.action_out_proj(h) / STEPS


def build():
    vc = SiglipVisionConfig(image_size=IMG, patch_size=V["patch_size"], hidden_size=V["hidden_size"],
                            intermediate_size=V["intermediate_size"], num_hidden_layers=V["num_hidden_layers"],
                            num_attention_heads=V["num_attention_heads"], hidden_act=V["hidden_act"],
                            layer_norm_eps=V["layer_norm_eps"], vision_use_head=False)
    gc = GemmaConfig(hidden_size=G["width"], intermediate_size=G["mlp_dim"], num_hidden_layers=G["depth"],
                     num_attention_heads=G["num_heads"], num_key_value_heads=G["num_kv_heads"],
                     head_dim=G["head_dim"], hidden_activation=G["hidden_activation"], vocab_size=8,
                     rope_theta=G["rope_theta"])
    with torch.device("meta"):
        tower = SiglipVisionModel._from_config(vc, attn_implementation="sdpa", dtype=torch.float32)
        vision = Vision(tower)
        lm = GemmaModel._from_config(gc, attn_implementation="sdpa", dtype=torch.float32)
        lm.embed_tokens = None                    # the embedding table (257152 x 2048) is a lookup, not a GEMM
        expert = Denoise()
    return vision.eval(), Prefix(lm).eval(), expert.eval()


def main():
    vision, prefix, expert = build()
    m = RC.meta
    hd = G["head_dim"]
    S = L + H
    stages = {
        "vision": (vision, (m(1, 3, IMG, IMG),), CAMERAS, "S2"),
        "prefix": (prefix, (m(1, L, G["width"]), m(1, 1, L, hd), m(1, 1, L, hd), m(1, 1, L, L)), 1, "S2"),
        "denoise": (expert, (m(1, H, ACTION_DIM), m(1), m(1, 1, H, hd), m(1, 1, H, hd), m(1, 1, H, S),
                             *[m(1, G["num_kv_heads"], L, hd) for _ in range(2 * G["depth"])]), STEPS, "S1"),
    }
    kv_bytes_bf16 = 2 * G["depth"] * G["num_kv_heads"] * L * hd * 2
    meta = {"_model": {"name": "π0.5 (~3.3B)", "action_horizon": H, "steps": STEPS, "cameras": CAMERAS,
                       "image": IMG, "prefix_tokens": L, "text_tokens": TEXT_TOKENS,
                       "state_in": "prefix (discretised text tokens)", "kv_cache_bytes_bf16": kv_bytes_bf16,
                       "expert": {"width": E["width"], "mlp": E["mlp_dim"], "depth": E["depth"]},
                       "source": "openpi (external/openpi), configs/p2/models/pi05.json"}}
    total = 0
    for stage, (mod, args, mult, system) in stages.items():
        with RC.sdpa_policy():
            rows, outs = record_ops.record(mod.eval(), args, device="meta")
        RC.write_stage(OUT, stage, rows)
        meta[stage] = {"multiplier": mult, "system": system, "outputs": outs, "params": RC.n_params(mod)}
        total += RC.n_params(mod)
        kinds = {}
        for r in rows:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        print(f"{stage:8s} x{mult:<2d} {system}  {len(rows):5d} ops  {RC.summarize(rows):9.2f} GFLOP  "
              f"{RC.n_params(mod) / 1e6:7.1f} M params  {kinds}")
    RC.write_meta(OUT, meta)
    print(f"{total / 1e6:.0f} M params without the token embedding; KV cache {kv_bytes_bf16 / 2**20:.1f} MiB in bf16")
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
