#!/usr/bin/env python3
"""Op-level data flow of RoboDual per stage, on meta tensors (host venv). RoboDual (OpenDriveLab) is released: the
shapes come from its code (external/RoboDual) and from the OpenVLA-7B config (external/openvla-7b), both listed with
file and line in configs/p2/models/robodual.json.

  external/venv-p2/bin/python src/p2_workloads/record_robodual.py
  -> results/p2_workloads/robodual/ops_<stage>.csv, stages.json

System S2 = generalist OpenVLA-7B, run once per k_trained = 8 specialist steps. Real-robot setting of the paper (Sec. 4.4):
the generalist outputs one action (8 generated tokens); the CALVIN evaluation code generates 8 actions (64 tokens) and
is not recorded (see configs/p2/models/robodual.json).
  gen_vision   DINOv2 ViT-L/14 with 4 registers (261 tokens, 24 blocks) and SigLIP So400m/14 (256 tokens, 27 blocks)
               on the 224x224 image; the 256 patch tokens of each are concatenated (2176) and passed through the
               fused MLP projector (Linear 2176 -> 8704 -> 4096 -> 4096, GELU between). The code takes the features
               of the second-to-last block; timm 0.9 still runs every block, so all blocks are recorded.
  gen_prefix   LLaMA-2-7B over 256 image tokens + 24 prompt tokens (assumed count) + token 29871 (appended by
               predict_action) = 281 tokens, causal mask, plus the LM head on the last position only (it gives
               generated token 1). Source: external/robodual-generalist/modeling_prismatic.py:519-523.
  gen_decode   one greedy decode step, x7 (tokens 2..8 of the 8 generated: min_length = max_new_tokens =
               7*1 + 1 = 8 for one action, modeling_prismatic.py:519-523). M = 1, no mask, attention over 281 + 4 =
               285 positions (mean of 281 + j, j = 1..7), including the LM head (4096 -> 32064). The latents passed
               to the specialist are the last-layer states of all positions after the first 256 (:527-530):
               24 + 1 + 7 = 32 positions.
System S1 = specialist (DiT_Tiny_STA with DINO ViT-S and depth ViTs), run every step:
  spec_encode  DINO ViT-S/16 on three RGB images (static current + history, gripper), the shared depth ViT on two
               depth images (static, gripper); run once per replan.
  spec_denoise one DiT forward x10 (5 DDIM steps, the paper's inference setting, x 2 classifier-free-guidance passes). In the code the
               Perceiver resamplers, MAP blocks, the context adapter (Linear 4096 -> 256 on the generalist hidden
               states), the proprio MLP and the timestep MLP are part of the DiT forward, so they run in every
               pass and are recorded here, not in spec_encode.
Not modelled: token embedding lookup, rotary tables, image preprocessing, the DDIM update (elementwise on 8 x 7).
The depth ViT's attention (explicit matmul + softmax in the code) and the DiT's (attention_mode 'math') are
recorded as matmul + softmax. Tactile input is not used.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src" / "common"), str(Path(__file__).resolve().parent)]

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402
from transformers import (Dinov2WithRegistersConfig, LlamaConfig, SiglipVisionConfig, ViTConfig)  # noqa: E402
from transformers.models.dinov2_with_registers.modeling_dinov2_with_registers import Dinov2WithRegistersModel  # noqa: E402
from transformers.models.llama.modeling_llama import LlamaModel, rotate_half  # noqa: E402
from transformers.models.siglip.modeling_siglip import SiglipVisionModel  # noqa: E402
from transformers.models.vit.modeling_vit import ViTModel  # noqa: E402

import record_common as RC  # noqa: E402
import record_ops  # noqa: E402

CFG = json.loads((REPO / "configs" / "p2" / "models" / "robodual.json").read_text())
OUT = REPO / "results" / "p2_workloads" / "robodual"
GEN, SPEC = CFG["generalist"], CFG["specialist"]
D, S, SG = GEN["dino"], GEN["siglip"], GEN["siglip"]
LM = GEN["llm"]
IMG = GEN["image_size"]
PATCHES = (IMG // D["patch_size"]) ** 2                            # 256 tokens per image
TEXT = GEN["prompt_text_tokens"]
PREFIX = PATCHES + TEXT + GEN["extra_prompt_token"]                # 281
NGEN = GEN["generated_tokens"]                                     # 8
NDEC = NGEN - 1                                                    # 7 decode steps (token 1 comes from the prefill)
CTX = PREFIX + GEN["decode_mean_extra_context"]                    # 285
LATENTS = TEXT + GEN["extra_prompt_token"] + NDEC                  # 32 positions after the image tokens
H = SPEC["hidden_size"]
NA, AD, NL = SPEC["num_actions"], SPEC["action_dim"], SPEC["num_obs_latents"]
HEADS = SPEC["num_heads"]
RDIM = 16                                                          # RotaryEmbedding(dim = head_dim // 2) rotates 16 of 32


# ---------------------------------------------------------------- generalist
class Vision(nn.Module):
    """PrismaticVisionBackbone (fused) + PrismaticProjector (modeling_prismatic.py:127-158)."""

    def __init__(self):
        super().__init__()
        dc = Dinov2WithRegistersConfig(image_size=IMG, patch_size=D["patch_size"], hidden_size=D["hidden_size"],
                                       num_hidden_layers=D["num_hidden_layers"], num_attention_heads=D["num_attention_heads"],
                                       mlp_ratio=D["intermediate_size"] // D["hidden_size"],
                                       num_register_tokens=D["num_register_tokens"])
        sc = SiglipVisionConfig(image_size=IMG, patch_size=S["patch_size"], hidden_size=S["hidden_size"],
                                intermediate_size=S["intermediate_size"], num_hidden_layers=S["num_hidden_layers"],
                                num_attention_heads=S["num_attention_heads"], hidden_act=S["hidden_act"],
                                layer_norm_eps=1e-6, vision_use_head=False)
        self.dino = Dinov2WithRegistersModel._from_config(dc, attn_implementation="sdpa", dtype=torch.float32)
        self.siglip = SiglipVisionModel._from_config(sc, attn_implementation="sdpa", dtype=torch.float32)
        vd = D["hidden_size"] + S["hidden_size"]                   # 2176
        f = GEN["projector_hidden_factor"]
        self.fc1, self.fc2 = nn.Linear(vd, f * vd), nn.Linear(f * vd, LM["width"])
        self.fc3 = nn.Linear(LM["width"], LM["width"])

    def forward(self, pix_dino, pix_siglip):
        a = self.dino(pixel_values=pix_dino).last_hidden_state[:, D["prefix_tokens_dropped"]:]
        b = self.siglip(pixel_values=pix_siglip).last_hidden_state
        x = torch.cat((a, b), dim=-1)
        return self.fc3(F.gelu(self.fc2(F.gelu(self.fc1(x)))))


class Llama(nn.Module):
    """LLaMA-2-7B layers with an explicit K/V input for the decode step. cache_len 0 = prefill (causal mask
    passed in); otherwise the cached K/V (without the new token) are concatenated and there is no mask."""

    def __init__(self, with_head=False, last_only=False):
        super().__init__()
        cfg = LlamaConfig(hidden_size=LM["width"], intermediate_size=LM["mlp_dim"], num_hidden_layers=LM["depth"],
                          num_attention_heads=LM["num_heads"], num_key_value_heads=LM["num_heads"],
                          rms_norm_eps=LM["rms_norm_eps"], vocab_size=8, rope_theta=LM["rope_theta"])
        m = LlamaModel._from_config(cfg, attn_implementation="sdpa", dtype=torch.float32)
        m.embed_tokens = None                                      # lookup, not a GEMM
        self.layers, self.norm = m.layers, m.norm
        self.last_only = last_only
        self.lm_head = nn.Linear(LM["width"], LM["vocab_size"], bias=False) if with_head else None

    def forward(self, h, cos, sin, mask=None, *kv):
        hd = LM["head_dim"]
        out = []
        for i, layer in enumerate(self.layers):
            a = layer.self_attn
            x = layer.input_layernorm(h)
            shape = (*x.shape[:-1], -1, hd)
            q = a.q_proj(x).view(shape).transpose(1, 2)
            k = a.k_proj(x).view(shape).transpose(1, 2)
            v = a.v_proj(x).view(shape).transpose(1, 2)
            q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
            if kv:
                k, v = torch.cat((kv[2 * i], k), dim=2), torch.cat((kv[2 * i + 1], v), dim=2)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=hd ** -0.5)
            h = h + a.o_proj(o.transpose(1, 2).reshape(*x.shape[:-1], -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            out += [k, v]
        h = self.norm(h)
        if self.lm_head is not None:
            return (self.lm_head(h[:, -1:] if self.last_only else h), *out)
        return (h, *out)


# ---------------------------------------------------------------- specialist
class DinoS(nn.Module):
    """timm vit_small_patch16_224.dino forward_features: 197 tokens (cls + 196 patches) x 384."""

    def __init__(self):
        super().__init__()
        c = SPEC["dino_vit"]
        cfg = ViTConfig(image_size=IMG, patch_size=c["patch_size"], hidden_size=c["hidden_size"],
                        num_hidden_layers=c["num_hidden_layers"], num_attention_heads=c["num_attention_heads"],
                        intermediate_size=c["intermediate_size"], qkv_bias=True)
        self.vit = ViTModel._from_config(cfg, attn_implementation="sdpa", add_pooling_layer=False, dtype=torch.float32)

    def forward(self, pixels):
        return self.vit(pixel_values=pixels).last_hidden_state


def attn_math(q, k, v, scale):
    return torch.matmul(torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * scale, dim=-1), v)


class DepthViT(nn.Module):
    """prismatic/models/policy/vit.py: ViT(image 224, patch 16, dim 256, depth 6, heads 8, dim_head 64, mlp 1024,
    channels 1); returns all 197 tokens."""

    def __init__(self):
        super().__init__()
        c = SPEC["depth_vit"]
        d, hd, inner = c["dim"], 64, 64 * c["heads"]
        pd = c["channels"] * c["patch_size"] ** 2
        self.p, self.heads = c["patch_size"], c["heads"]
        self.pe = nn.Sequential(nn.LayerNorm(pd), nn.Linear(pd, d), nn.LayerNorm(d))
        self.cls = nn.Parameter(torch.empty(1, 1, d))
        self.pos = nn.Parameter(torch.empty(1, 197, d))
        self.blocks = nn.ModuleList(nn.ModuleDict({
            "n1": nn.LayerNorm(d), "qkv": nn.Linear(d, 3 * inner, bias=False), "out": nn.Linear(inner, d),
            "n2": nn.LayerNorm(d), "f1": nn.Linear(d, c["mlp_dim"]), "f2": nn.Linear(c["mlp_dim"], d)})
            for _ in range(c["depth"]))
        self.norm = nn.LayerNorm(d)

    def forward(self, img):
        B, p = img.shape[0], self.p
        x = img.unflatten(2, (-1, p)).unflatten(4, (-1, p))        # b c h p1 w p2
        x = x.permute(0, 2, 4, 3, 5, 1).flatten(3).flatten(1, 2)   # b (h w) (p1 p2 c)
        x = self.pe(x)
        x = torch.cat((self.cls.expand(B, -1, -1), x), dim=1) + self.pos
        for b in self.blocks:
            q, k, v = (t.view(B, -1, self.heads, 64).transpose(1, 2) for t in b["qkv"](b["n1"](x)).chunk(3, dim=-1))
            o = attn_math(q, k, v, 64 ** -0.5).transpose(1, 2).reshape(B, -1, self.heads * 64)
            x = b["out"](o) + x
            x = b["f2"](F.gelu(b["f1"](b["n2"](x)))) + x
        return self.norm(x)


class MapBlock(nn.Module):
    """transformer_utils.py MAPBlock (vis_dim 256, 8 latents, RMS norm, SwishGLU)."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(256, H)
        self.latents = nn.Parameter(torch.empty(NL, H))
        self.q, self.kv, self.o = nn.Linear(H, H, bias=False), nn.Linear(H, 2 * H, bias=False), nn.Linear(H, H)
        self.glu, self.down = nn.Linear(H, 2 * 4 * H), nn.Linear(4 * H, H)

    @staticmethod
    def rms(x):
        return x / (torch.norm(x, dim=-1, keepdim=True) * H ** -0.5).clamp(min=1e-8)

    def forward(self, x):
        B = x.shape[0]
        lat = self.latents.expand(B, -1, -1)
        q = self.q(lat).view(B, NL, HEADS, -1).transpose(1, 2)
        k, v = (t.view(B, -1, HEADS, H // HEADS).transpose(1, 2) for t in self.kv(self.proj(x)).chunk(2, dim=-1))
        o = attn_math(q, k, v, (H // HEADS) ** -0.5).transpose(1, 2).reshape(B, NL, H)
        lat = self.rms(lat + self.o(o))
        a, g = self.glu(lat).chunk(2, dim=-1)
        return self.rms(lat + self.down(a * F.silu(g)))


class Perceiver(nn.Module):
    """transformer_utils.py PerceiverResampler (depth 1, dim 256, vis_dim 384, 8 latents, dim_head 32)."""

    def __init__(self, media):
        super().__init__()
        self.media = media
        self.latents = nn.Parameter(torch.empty(NL, H))
        self.pos = nn.Parameter(torch.empty(media, 1, 384))
        self.proj = nn.Linear(384, H)
        self.nm, self.nl = nn.LayerNorm(H), nn.LayerNorm(H)
        self.q, self.kv, self.o = nn.Linear(H, H, bias=False), nn.Linear(H, 2 * H, bias=False), nn.Linear(H, H, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, 4 * H, bias=False), nn.GELU(), nn.Linear(4 * H, H, bias=False))
        self.norm = nn.LayerNorm(H)

    def forward(self, x):                                           # x: b, media, 197, 384
        B, m = x.shape[:2]
        x = self.nm(self.proj(x + self.pos))
        lat = self.latents.expand(B, m, -1, -1)
        ln = self.nl(lat)
        q = self.q(ln)
        k, v = self.kv(torch.cat((x, ln), dim=-2)).chunk(2, dim=-1)
        q, k, v = (t.view(B, m, -1, HEADS, H // HEADS).permute(0, 3, 1, 2, 4) for t in (q, k, v))
        o = attn_math(q * (H // HEADS) ** -0.5, k, v, 1.0).permute(0, 2, 3, 1, 4).reshape(B, m, NL, H)
        lat = self.o(o) + lat
        lat = self.ff(lat) + lat
        return self.norm(lat)


def rope(t, cos, sin):
    """Rotary on the first RDIM channels of each head (rotary_embedding_torch, dim 16)."""
    r, rest = t[..., :RDIM], t[..., RDIM:]
    return torch.cat((r * cos + rotate_half(r) * sin, rest), dim=-1)


class DiTBlock(nn.Module):
    """DiffusionTransformerBlock (diffusion_transformer.py:146-179) with CrossAttentionBlock (transformer_utils.py:303)."""

    def __init__(self):
        super().__init__()
        self.ada = nn.Linear(H, 6 * H)
        self.n1, self.n3 = nn.LayerNorm(H, elementwise_affine=False), nn.LayerNorm(H, elementwise_affine=False)
        self.qkv, self.proj = nn.Linear(H, 3 * H), nn.Linear(H, H)
        self.mlp1, self.mlp2 = nn.Linear(H, 4 * H), nn.Linear(4 * H, H)
        self.ln_v, self.ln_l = nn.LayerNorm(H), nn.LayerNorm(H)
        self.cq, self.ck, self.cv, self.co = (nn.Linear(H, H) for _ in range(4))
        self.gamma = nn.Parameter(torch.empty(H))

    def forward(self, x, c, ctx, cos, sin):
        B, T, _ = x.shape
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(F.silu(c)).chunk(6, dim=1)
        mod = lambda t, sh, sc: t * (1 + sc.unsqueeze(1)) + sh.unsqueeze(1)  # noqa: E731
        q, k, v = (t.view(B, T, HEADS, -1).transpose(1, 2) for t in self.qkv(mod(self.n1(x), sh1, sc1)).chunk(3, dim=-1))
        o = attn_math(rope(q, cos, sin), rope(k, cos, sin), v, (H // HEADS) ** -0.5)
        x = x + g1.unsqueeze(1) * self.proj(o.transpose(1, 2).reshape(B, T, H))
        v_in, l_in = self.ln_v(x), self.ln_l(ctx)
        cq = (self.cq(v_in) * (H // HEADS) ** -0.5).view(B, T, HEADS, -1).transpose(1, 2)
        ck = self.ck(l_in).view(B, ctx.shape[1], HEADS, -1).transpose(1, 2)
        cv = self.cv(l_in).view(B, ctx.shape[1], HEADS, -1).transpose(1, 2)
        w = torch.matmul(cq, ck.transpose(-1, -2))
        w = torch.clamp(torch.clamp(w - w.max(), min=-50000), max=50000)
        o = torch.matmul(torch.softmax(w, dim=-1), cv).transpose(1, 2).reshape(B, T, H)
        x = x + self.gamma * self.co(o)
        return x + g2.unsqueeze(1) * self.mlp2(F.gelu(self.mlp1(mod(self.n3(x), sh2, sc2)), approximate="tanh"))


class Denoise(nn.Module):
    """DiT_SingleTokenAction.forward with with_depth, with_gripper, with_proprio (diffusion_transformer.py:338-434)."""

    def __init__(self):
        super().__init__()
        self.x_embedder = nn.Linear(2 * AD, H)
        self.t_mlp = nn.Sequential(nn.Linear(256, H), nn.SiLU(), nn.Linear(H, H))
        self.proprio = nn.Sequential(nn.Linear(AD, H), nn.SiLU(), nn.Linear(H, H))
        self.context_adapter = nn.Linear(GEN["llm"]["width"], H)
        self.visual_adapter, self.gripper_visual_adapter = Perceiver(SPEC["static_frames"]), Perceiver(SPEC["gripper_frames"])
        self.depth_adapter, self.gripper_depth_adapter = MapBlock(), MapBlock()
        self.blocks = nn.ModuleList(DiTBlock() for _ in range(SPEC["depth"]))
        self.final_ada, self.final = nn.Linear(H, 2 * H), nn.Linear(H, AD)
        self.nf = nn.LayerNorm(H, elementwise_affine=False)

    def forward(self, x_t, ref, t, vis, vis_g, depth, depth_g, context, proprio, cos, sin):
        B = x_t.shape[0]
        x = self.x_embedder(torch.cat((ref, x_t), dim=-1))
        freqs = torch.exp(-9.2103 * torch.arange(128, dtype=torch.float32, device=t.device) / 128)
        arg = t[:, None] * freqs[None]
        temb = self.t_mlp(torch.cat((torch.cos(arg), torch.sin(arg)), dim=-1))
        v = self.visual_adapter(vis).flatten(1, 2)
        pr = self.proprio(proprio)
        vg = self.gripper_visual_adapter(vis_g).flatten(1, 2)
        v = torch.cat((v, self.depth_adapter(depth), vg, self.gripper_depth_adapter(depth_g)), dim=1)
        ctx = self.context_adapter(context)
        c = pr + ctx.mean(dim=1) + temb
        ctx_all = torch.cat((v, ctx), dim=1)
        for b in self.blocks:
            x = b(x, c, ctx_all, cos, sin)
        sh, sc = self.final_ada(F.silu(c)).chunk(2, dim=1)
        return self.final(self.nf(x) * (1 + sc.unsqueeze(1)) + sh.unsqueeze(1))


class Encode(nn.Module):
    """Frozen DINO ViT-S on 3 RGB images and the depth ViT on the 2 depth images (once per replan)."""

    def __init__(self):
        super().__init__()
        self.dino, self.depth = DinoS(), DepthViT()

    def forward(self, rgb, depth):
        return self.dino(rgb), self.depth(depth)


def main():
    m = RC.meta
    hd = LM["head_dim"]
    with torch.device("meta"):
        vision = Vision().eval()
        prefix, decode = Llama(with_head=True, last_only=True).eval(), Llama(with_head=True).eval()
        encode, denoise = Encode().eval(), Denoise().eval()
    # decode shares its layers with prefix in the real model; count the head on top of the layers
    stages = {
        "gen_vision": (vision, (m(1, 3, IMG, IMG), m(1, 3, IMG, IMG)), 1, "S2"),
        "gen_prefix": (prefix, (m(1, PREFIX, LM["width"]), m(1, 1, PREFIX, hd), m(1, 1, PREFIX, hd), m(1, 1, PREFIX, PREFIX)), 1, "S2"),
        "gen_decode": (decode, (m(1, 1, LM["width"]), m(1, 1, 1, hd), m(1, 1, 1, hd), None,
                                *[m(1, LM["num_heads"], CTX - 1, hd) for _ in range(2 * LM["depth"])]), NDEC, "S2"),
        "spec_encode": (encode, (m(3, 3, IMG, IMG), m(2, 1, IMG, IMG)), 1, "S1"),
        "spec_denoise": (denoise, (m(1, NA, AD), m(1, NA, AD), m(1), m(1, SPEC["static_frames"], 197, 384),
                                   m(1, SPEC["gripper_frames"], 197, 384), m(1, 197, 256), m(1, 197, 256),
                                   m(1, LATENTS, LM["width"]), m(1, AD), m(1, 1, NA, RDIM), m(1, 1, NA, RDIM)),
                         SPEC["num_inference_steps"] * SPEC["cfg_passes"], "S1"),
    }
    meta = {"_model": {"name": "RoboDual", "k_trained": SPEC["k_trained"], "generated_tokens": NGEN,
                       "interface_elems": LATENTS * LM["width"],
                       "interface_note": "generalist last-layer hidden states of the prompt, token 29871 and generated tokens 1..7 (positions after the 256 image tokens, modeling_prismatic.py:527-530), 4096 wide, per generalist call",
                       "prompt_text_tokens": TEXT, "prefix_tokens": PREFIX, "decode_context": CTX,
                       "ddim_steps": SPEC["num_inference_steps"], "cfg_passes": SPEC["cfg_passes"],
                       "source": "external/RoboDual (prismatic/models/policy/*.py, vla-scripts/evaluate_calvin.py), external/openvla-7b/config.json, configs/p2/models/robodual.json"}}
    for stage, (mod, args, mult, system) in stages.items():
        with RC.sdpa_policy():
            rows, outs = record_ops.record(mod.eval(), args, device="meta")
        RC.write_stage(OUT, stage, rows)
        meta[stage] = {"multiplier": mult, "system": system, "outputs": outs, "params": RC.n_params(mod)}
        kinds = {}
        for r in rows:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        print(f"{stage:13s} x{mult:<2d} {system}  {len(rows):5d} ops  {RC.summarize(rows):9.2f} GFLOP  "
              f"{RC.n_params(mod) / 1e6:8.1f} M params  {kinds}")
    RC.write_meta(OUT, meta)
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
