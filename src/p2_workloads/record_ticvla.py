#!/usr/bin/env python3
"""Op-level data flow of TIC-VLA per stage, on meta tensors (host venv). TIC-VLA (UCLA, arXiv 2602.02459) is
released: the shapes come from its code (external/TIC-VLA) and from the InternVL3-1B config and code
(external/internvl3-1b), listed with file and line in configs/p2/models/ticvla.json.

  external/venv-p2/bin/python src/p2_workloads/record_ticvla.py [--cot-tokens N] [--no-kv-forward] [--out NAME]
  -> results/p2_workloads/<NAME>/ops_<stage>.csv, stages.json   (default NAME = ticvla)
Sensitivity variant (annotation length instead of the 200-token cap, K/V taken from the generation pass):
  external/venv-p2/bin/python src/p2_workloads/record_ticvla.py --cot-tokens 130 --no-kv-forward --out ticvla_lean

System S2 = InternVL3-1B (InternViT-300M + Qwen2.5-0.5B), run asynchronously once per k_trained = 20 policy steps
(10 Hz policy, 0.5 Hz VLM):
  vision   InternViT-300M (24 blocks, 448x448, 1024 patch tokens + class token, explicit matmul + softmax attention)
           and the pixel-shuffle projector (4096 -> 896) on one 448 tile: 256 tokens. x4 frames (3 history frames and
           the delayed frame itself; policy_data.py:337-347).
  prefix   Qwen2.5-0.5B (24 layers, 14 heads, 2 KV heads, causal mask) over 4 x 256 image tokens + 397 text tokens
           = 1421 positions, plus the LM head on the last position (it gives generated token 1).
  decode   one greedy decode step, x199: the chat() call generates up to max_new_tokens = 200 (ticvla.py:579). M = 1,
           no mask, attention over 1421 + 100 positions (mean), LM head included.
  kv_forward  the second full VLM forward that the released code runs after generation to obtain the K/V cache
           (ticvla.py:636-644, self.vlm(pixel_values, input_ids, attention_mask, use_cache=True)): InternVLChatModel.
           forward (modeling_internvl_chat.py:89-146) runs the vision tower and projector again on the 4 tiles, then
           the LLM over the whole sequence (prompt 1421 + response 200 = 1621 positions, causal mask, eager attention)
           and the LM head on every position (logits = outputs.logits, :143). Keeping the K/V from the generation
           pass would avoid this stage.
System S1 = action policy, run every step (10 Hz):
  policy_encode  the same InternViT-300M and projector on the current frame (1 tile, 256 tokens x 896;
                 ticvla.py:659-662), so the vision encoder runs again at every policy step.
  policy         ActionExpert (ticvla.py:25-209): down_proj 896 -> 512 on the 256 image tokens, kv_cache_proj
                 128 -> 512 on the VALUES of the last VLM layer's cache (1621 positions; the keys are not used), the
                 state encoder on 6 scalar tokens, 3 cross-attention blocks (30 queries over 1621 + 256 + 6 = 1883
                 context tokens, 8 heads, FFN 2048, post-norm), and the output MLP 512 -> 256 -> 2. One forward
                 pass: the policy is a regression head, there is no denoising loop.
The decode stage and the kv_forward stage both exist in the released code; the K/V of the generation pass would
be enough, so kv_forward is the one avoidable stage.
Not modelled: embedding lookups (token, state position, chunk), rotary tables, image preprocessing, the bicubic
resize of the position embedding (same size as the stored one at 448), the averaging of attention weights over
heads that nn.MultiheadAttention returns with need_weights = True.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src" / "common"), str(Path(__file__).resolve().parent)]

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402
from transformers import Qwen2Config  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import Qwen2Model, rotate_half  # noqa: E402

import record_common as RC  # noqa: E402
import record_ops  # noqa: E402

CFG = json.loads((REPO / "configs" / "p2" / "models" / "ticvla.json").read_text())
_ap = argparse.ArgumentParser()
_ap.add_argument("--cot-tokens", type=int, default=CFG["vlm"]["generated_tokens"])
_ap.add_argument("--no-kv-forward", action="store_true", help="take the K/V from the generation pass: no kv_forward stage")
_ap.add_argument("--out", default="ticvla")
ARGS = _ap.parse_args()
OUT = REPO / "results" / "p2_workloads" / ARGS.out
V, PJ, LM, POL, IF = CFG["vlm"]["vit"], CFG["vlm"]["projector"], CFG["vlm"]["llm"], CFG["policy"], CFG["interface"]
IMG = CFG["vlm"]["image_size"]
FRAMES, TOK, TEXT = CFG["vlm"]["frames"], CFG["vlm"]["tokens_per_frame"], CFG["vlm"]["text_tokens"]
PREFIX = FRAMES * TOK + TEXT                                       # 1421
NGEN = ARGS.cot_tokens                                             # 200 (the cap) unless --cot-tokens
NDEC = NGEN - 1                                                    # 199 (token 1 comes from the prefill)
# mean number of generated tokens in the context during decode: 100 for 200 tokens (config), NGEN // 2 otherwise
CTX = PREFIX + (CFG["vlm"]["decode_mean_extra_context"] if NGEN == CFG["vlm"]["generated_tokens"] else NGEN // 2)
KV = PREFIX + NGEN                                                 # 1621 positions in the passed cache (default)
assert NGEN != CFG["vlm"]["generated_tokens"] or KV == IF["positions"]
GRID = IMG // V["patch_size"]                                      # 32


def attn_math(q, k, v, scale):
    return torch.matmul(torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * scale, dim=-1), v)


# ---------------------------------------------------------------- S2 / S1 vision
class Vision(nn.Module):
    """InternVisionModel (modeling_intern_vit.py) + extract_feature (modeling_internvl_chat.py:184-202)."""

    def __init__(self):
        super().__init__()
        d, ff, h = V["hidden_size"], V["intermediate_size"], V["num_attention_heads"]
        self.h = h
        self.patch = nn.Conv2d(3, d, V["patch_size"], V["patch_size"])
        self.cls = nn.Parameter(torch.empty(1, 1, d))
        self.pos = nn.Parameter(torch.empty(1, GRID * GRID + 1, d))
        self.blocks = nn.ModuleList(nn.ModuleDict({
            "n1": nn.LayerNorm(d, eps=V["layer_norm_eps"]), "qkv": nn.Linear(d, 3 * d), "proj": nn.Linear(d, d),
            "n2": nn.LayerNorm(d, eps=V["layer_norm_eps"]), "fc1": nn.Linear(d, ff), "fc2": nn.Linear(ff, d)})
            for _ in range(V["num_hidden_layers"]))
        self.ls = nn.ParameterList(nn.Parameter(torch.empty(d)) for _ in range(2 * V["num_hidden_layers"]))
        c = PJ["input_width"]
        w = LM["width"]
        self.mlp1 = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, w), nn.GELU(), nn.Linear(w, w))

    def forward(self, pixels):
        B, d = pixels.shape[0], V["hidden_size"]
        x = self.patch(pixels).flatten(2).transpose(1, 2)
        x = torch.cat((self.cls.expand(B, -1, -1), x), dim=1) + self.pos
        for i, b in enumerate(self.blocks):
            q, k, v = b["qkv"](b["n1"](x)).reshape(B, -1, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4).unbind(0)
            o = attn_math(q, k, v, (d // self.h) ** -0.5).transpose(1, 2).reshape(B, -1, d)
            x = x + b["proj"](o) * self.ls[2 * i]
            x = x + b["fc2"](F.gelu(b["fc1"](b["n2"](x)))) * self.ls[2 * i + 1]
        x = x[:, 1:].reshape(B, GRID, GRID, d)
        # pixel_shuffle, scale 0.5, ps_version v2 (modeling_internvl_chat.py:168-182)
        n, w, h, c = x.shape
        x = x.view(n, w, h // 2, c * 2).permute(0, 2, 1, 3).contiguous()
        x = x.view(n, h // 2, w // 2, c * 4).permute(0, 2, 1, 3).contiguous()
        return self.mlp1(x.reshape(n, -1, c * 4))


# ---------------------------------------------------------------- S2 LLM
class Qwen(nn.Module):
    """Qwen2.5-0.5B layers with an explicit K/V input for the decode step (see record_robodual.Llama). cache_len 0 =
    prefill with a causal mask passed in; otherwise the cached K/V (without the new token) are concatenated and there
    is no mask. Returns the LM-head output of the last position and the K/V of every layer; the values of the last
    layer are what the policy reads."""

    def __init__(self, last_only=True):
        super().__init__()
        self.last_only = last_only
        cfg = Qwen2Config(hidden_size=LM["width"], intermediate_size=LM["mlp_dim"], num_hidden_layers=LM["depth"],
                          num_attention_heads=LM["num_heads"], num_key_value_heads=LM["num_kv_heads"],
                          rms_norm_eps=LM["rms_norm_eps"], vocab_size=8, rope_theta=LM["rope_theta"],
                          max_window_layers=LM["depth"], use_sliding_window=False)
        m = Qwen2Model._from_config(cfg, attn_implementation="sdpa", dtype=torch.float32)
        self.layers, self.norm = m.layers, m.norm
        self.lm_head = nn.Linear(LM["width"], LM["vocab_size"], bias=False)

    def forward(self, h, cos, sin, mask=None, *kv):
        hd = LM["head_dim"]
        out = []
        for i, layer in enumerate(self.layers):
            a = layer.self_attn
            x = layer.input_layernorm(h)
            q = a.q_proj(x).view(*x.shape[:-1], -1, hd).transpose(1, 2)
            k = a.k_proj(x).view(*x.shape[:-1], -1, hd).transpose(1, 2)
            v = a.v_proj(x).view(*x.shape[:-1], -1, hd).transpose(1, 2)
            q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
            if kv:
                k, v = torch.cat((kv[2 * i], k), dim=2), torch.cat((kv[2 * i + 1], v), dim=2)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=hd ** -0.5)
            h = h + a.o_proj(o.transpose(1, 2).reshape(*x.shape[:-1], -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            out += [k, v]
        h = self.norm(h)
        return (self.lm_head(h[:, -1:] if self.last_only else h), *out)


class KvForward(nn.Module):
    """InternVLChatModel.forward as called at ticvla.py:636-644: vision tower + projector on every tile, then the LLM
    over all positions with the LM head on every position."""

    def __init__(self):
        super().__init__()
        self.vision, self.llm = Vision(), Qwen(last_only=False)

    def forward(self, pixels, h, cos, sin, mask):
        feats = self.vision(pixels)                                # (4, 256, 896), replace the image-context rows of h
        h = torch.cat((feats.reshape(1, -1, LM["width"]), h[:, FRAMES * TOK:]), dim=1)
        return self.llm(h, cos, sin, mask)


# ---------------------------------------------------------------- S1 policy
class CrossBlock(nn.Module):
    """CrossAttentionTransformer (ticvla/utils/vision.py:80-105): nn.MultiheadAttention with need_weights = True
    (explicit matmul + softmax), post-norm residuals, GELU FFN."""

    def __init__(self):
        super().__init__()
        d, ff, self.h = POL["hidden_size"], POL["ffn_dim"], POL["num_heads"]
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.f1, self.f2 = nn.Linear(d, ff), nn.Linear(ff, d)

    def forward(self, x, ctx):
        B, T, d = x.shape
        q = self.q(x).view(B, T, self.h, -1).transpose(1, 2)
        k = self.k(ctx).view(B, ctx.shape[1], self.h, -1).transpose(1, 2)
        v = self.v(ctx).view(B, ctx.shape[1], self.h, -1).transpose(1, 2)
        o = attn_math(q, k, v, (d // self.h) ** -0.5).transpose(1, 2).reshape(B, T, d)
        x = self.n1(x + self.o(o))
        return self.n2(x + self.f2(F.gelu(self.f1(x))))


class Policy(nn.Module):
    """ActionExpert.forward (ticvla/models/ticvla.py:149-209) from the current-frame tokens, the 6 state scalars and
    the values of the last VLM layer's cache (B, 2, L, 64)."""

    def __init__(self):
        super().__init__()
        d = POL["hidden_size"]
        self.down_proj = nn.Linear(POL["image_width"], d)
        self.kv_proj = nn.Linear(IF["kv_width"], d)
        self.state_encoder = nn.Sequential(nn.Linear(1, d // 2), nn.ReLU(), nn.Linear(d // 2, d))
        self.state_pos = nn.Parameter(torch.empty(1, POL["state_tokens"], d))
        self.chunk_embed = nn.Parameter(torch.empty(1, POL["queries"], d))
        self.layers = nn.ModuleList(CrossBlock() for _ in range(POL["num_layers"]))
        self.mlp = nn.Sequential(nn.Linear(d, d // 2), nn.ELU(), nn.Linear(d // 2, POL["action_dim"]))

    def forward(self, image_embeds, state, kv_values):
        B, H, L, E = kv_values.shape
        kv = self.kv_proj(kv_values.permute(0, 2, 1, 3).contiguous().view(B, L, H * E))
        ctx = torch.cat([kv, self.down_proj(image_embeds), self.state_encoder(state) + self.state_pos], dim=1)
        x = self.chunk_embed.expand(B, -1, -1)
        for layer in self.layers:
            x = layer(x, ctx)
        return self.mlp(x)


def main():
    m = RC.meta
    hd = LM["head_dim"]
    with torch.device("meta"):
        vision, qwen, policy, kvf = Vision().eval(), Qwen().eval(), Policy().eval(), KvForward().eval()
    pix = (m(1, 3, IMG, IMG),)
    stages = {
        "vision": (vision, pix, FRAMES, "S2"),
        "prefix": (qwen, (m(1, PREFIX, LM["width"]), m(1, 1, PREFIX, hd), m(1, 1, PREFIX, hd), m(1, 1, PREFIX, PREFIX)), 1, "S2"),
        "decode": (qwen, (m(1, 1, LM["width"]), m(1, 1, 1, hd), m(1, 1, 1, hd), None,
                          *[m(1, LM["num_kv_heads"], CTX - 1, hd) for _ in range(2 * LM["depth"])]), NDEC, "S2"),
        "kv_forward": (kvf, (m(FRAMES, 3, IMG, IMG), m(1, KV, LM["width"]), m(1, 1, KV, hd), m(1, 1, KV, hd), m(1, 1, KV, KV)), 1, "S2"),
        "policy_encode": (vision, pix, 1, "S1"),
        "policy": (policy, (m(1, POL["image_tokens"], POL["image_width"]), m(1, POL["state_tokens"], 1),
                            m(1, LM["num_kv_heads"], KV, hd)), 1, "S1"),
    }
    if ARGS.no_kv_forward:
        del stages["kv_forward"]
    meta = {"_model": {"name": "TIC-VLA", "k_trained": POL["k_trained"], "generated_tokens": NGEN,
                       "interface_elems": KV * IF["kv_width"],
                       "interface_note": "values of the last Qwen2 layer's cache (2 KV heads x 64) over the 1024 image tokens, the 397 text tokens and the 200 generated tokens; the keys are not used (ticvla/models/ticvla.py:107-120); per VLM call",
                       "frames": FRAMES, "prefix_tokens": PREFIX, "decode_context": CTX, "cache_positions": KV,
                       "source": "external/TIC-VLA (ticvla/models/ticvla.py, ticvla/utils/vision.py, ticvla/data/policy_data.py, configs/train_action.yaml), external/internvl3-1b, configs/p2/models/ticvla.json"}}
    for stage, (mod, args, mult, system) in stages.items():
        with RC.sdpa_policy():
            rows, outs = record_ops.record(mod.eval(), args, device="meta")
        RC.write_stage(OUT, stage, rows)
        meta[stage] = {"multiplier": mult, "system": system, "outputs": outs, "params": RC.n_params(mod)}
        kinds = {}
        for r in rows:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        print(f"{stage:13s} x{mult:<3d} {system}  {len(rows):5d} ops  {RC.summarize(rows):9.2f} GFLOP  "
              f"{RC.n_params(mod) / 1e6:8.1f} M params  {kinds}")
    RC.write_meta(OUT, meta)
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
