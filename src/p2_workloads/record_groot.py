#!/usr/bin/env python3
"""Op-level data flow of GR00T N1.7 (nvidia/GR00T-N1.7-3B) per stage, on meta tensors (host venv).

  external/venv-p2/bin/python src/p2_workloads/record_groot.py
  -> results/p2_workloads/groot/ops_<stage>.csv, stages.json

Model, from NVIDIA's code (external/Isaac-GR00T, gr00t/model/gr00t_n1d7, modules/dit.py) and configs
(configs/p2/models/gr00t_n1d7_3b.json; backbone nvidia/Cosmos-Reason2-2B = Qwen3-VL-2B architecture,
configs/p2/models/qwen3_vl_2b.json, the public config of its base model since Cosmos-Reason2 is gated):
  System 2, once per action chunk
    vision     Qwen3-VL ViT for one 256x256 camera image: Conv3d patch embedding (2 copies of the image as the
               temporal patch, 16x16 patches -> 256 patches), 24 blocks (1024 wide, 16 heads, MLP 4096, GELU-tanh,
               LayerNorm, 2-D RoPE), 2x2 patch merger -> 64 tokens of 2048, plus 3 DeepStack mergers (blocks 5, 11,
               17) whose features are added to the LLM's first 3 layers. x2 cameras (LIBERO benchmark setup).
    prefix     the LLM, truncated to its first select_layer = 16 of 28 layers (2048 wide, 16 query / 8 KV heads of
               128, MLP 6144 SiLU-gated, RMSNorm, q/k norm, causal mask) over 149 tokens: 2 x 64 image tokens + 21
               text tokens (chat template + a LIBERO-10 instruction, counted with the real Qwen3-VL processor).
               The reference PyTorch code also runs the LM head (151936 x 2048) on every token and throws the
               logits away; deployment (TensorRT) does not, so it is left out.
    adapter    action head side, once per chunk: LayerNorm + 4 self-attention transformer blocks over the 149
               backbone tokens (2048 wide, 32 heads of 64), and the state encoder.
  System 1
    denoise    one flow-matching step: action encoder (3 embodiment-specific linears on 40 action tokens + time
               encoding), AlternateVLDiT: 32 blocks of 1536 (32 heads of 48, MLP 6144 GELU-tanh, AdaLayerNorm
               conditioned on the timestep); even blocks cross-attend to the backbone tokens (K/V projected from
               2048 every step, masked to image or text tokens), odd blocks self-attend over state + 40 actions;
               action decoder. x4 steps.
Embodiment-specific weights are selected by index (a view, as an engine would address them), not gathered.
"""
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src" / "common"), str(Path(__file__).resolve().parent)]
GR00T = REPO / "external" / "Isaac-GR00T" / "gr00t" / "model" / "modules"

import torch  # noqa: E402
from torch import nn  # noqa: E402
from transformers import Qwen3VLConfig  # noqa: E402
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel  # noqa: E402

import record_common as RC  # noqa: E402
import record_ops  # noqa: E402

OUT = REPO / "results" / "p2_workloads" / "groot"
CFG = json.loads((REPO / "configs" / "p2" / "models" / "gr00t_n1d7_3b.json").read_text())
VLM_CFG = json.loads((REPO / "configs" / "p2" / "models" / "qwen3_vl_2b.json").read_text())

CAMERAS = 2
IMG = 256
TEXT_TOKENS = 21
# token layout of the chat template: <|im_start|> user \n, then per image <|vision_start|> 64 x pad <|vision_end|>
IMG_TOKENS = (IMG // 16 // 2) ** 2                                   # 64 after the 2x2 merge
IMG_SPANS = [(3 + 1 + i * (IMG_TOKENS + 2), IMG_TOKENS) for i in range(CAMERAS)]
L = CAMERAS * IMG_TOKENS + TEXT_TOKENS                               # 149
H = CFG["action_horizon"]


def load(name):
    spec = importlib.util.spec_from_file_location(name, GR00T / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                                          # importable by name (torch.compile re-imports)
    spec.loader.exec_module(mod)
    return mod


dit = load("dit")
emb = load("embodiment_conditioned_mlp")


def _static_linear(self, x, cat_ids):                                # embodiment 0, selected by view
    return x @ self.W[0] + self.b[0]


emb.CategorySpecificLinear.forward = _static_linear


class Vision(nn.Module):
    def __init__(self, visual):
        super().__init__()
        self.v = visual

    def forward(self, pixels, pos, cos, sin):
        v = self.v
        x = v.patch_embed(pixels) + pos
        cu = torch.tensor([0, x.shape[0]], dtype=torch.int32)         # one image (host-side)
        deep = []
        for i, blk in enumerate(v.blocks):
            x = blk(x, cu_seqlens=cu, position_embeddings=(cos, sin))
            if i in v.deepstack_visual_indexes:
                deep.append(v.deepstack_merger_list[v.deepstack_visual_indexes.index(i)](x))
        return (v.merger(x), *deep)


class Prefix(nn.Module):
    def __init__(self, lm, n_layers):
        super().__init__()
        self.layers = nn.ModuleList(lm.layers[:n_layers])
        self.norm = lm.norm

    def forward(self, h, cos, sin, mask, *deep):
        for i, layer in enumerate(self.layers):
            h = layer(h, position_embeddings=(cos, sin), attention_mask=mask)
            if i < len(deep) // CAMERAS:                              # DeepStack: add visual features
                for c, (a, n) in enumerate(IMG_SPANS):
                    h[:, a:a + n] = h[:, a:a + n] + deep[i * CAMERAS + c]
        return self.norm(h)


class Adapter(nn.Module):
    def __init__(self, vlln, vl_sa, state_encoder):
        super().__init__()
        self.vlln, self.vl_sa, self.state_encoder = vlln, vl_sa, state_encoder

    def forward(self, backbone, state):
        return self.vl_sa(self.vlln(backbone)), self.state_encoder(state, None)


class Denoise(nn.Module):
    def __init__(self, action_encoder, pos_emb, model, action_decoder, dt):
        super().__init__()
        self.action_encoder, self.pos_emb, self.model, self.action_decoder = (action_encoder, pos_emb, model,
                                                                              action_decoder)
        self.dt = dt

    def forward(self, actions, state_features, vl, image_mask, bb_mask, t):
        a = self.action_encoder(actions, t, None)
        a = a + self.pos_emb(torch.arange(a.shape[1], device=a.device)).unsqueeze(0)
        sa = torch.cat((state_features, a), dim=1)
        out = self.model(hidden_states=sa, encoder_hidden_states=vl, timestep=t, image_mask=image_mask,
                         backbone_attention_mask=bb_mask)
        pred = self.action_decoder(out, None)
        return actions + self.dt * pred[:, -H:]


def build():
    vcfg = Qwen3VLConfig.from_dict(VLM_CFG)
    for c in (vcfg, vcfg.text_config, vcfg.vision_config):
        c.dtype = torch.float32                                       # all recordings are fp32
    with torch.device("meta"):
        vlm = Qwen3VLModel._from_config(vcfg, attn_implementation="sdpa", dtype=torch.float32)
        D = CFG["backbone_embedding_dim"]
        model = dit.AlternateVLDiT(**CFG["diffusion_model_cfg"], cross_attention_dim=D,
                                   attend_text_every_n_blocks=2)
        vl_sa = dit.SelfAttentionTransformer(**CFG["vl_self_attention_cfg"])
        hs, ie = CFG["hidden_size"], 1536                              # input_embedding_dim (code default)
        state_encoder = emb.CategorySpecificMLP(CFG["max_num_embodiments"], CFG["max_state_dim"], hs, ie)
        action_encoder = emb.MultiEmbodimentActionEncoder(CFG["max_action_dim"], ie, CFG["max_num_embodiments"])
        action_decoder = emb.CategorySpecificMLP(CFG["max_num_embodiments"], hs, hs, CFG["max_action_dim"])
        vlln = nn.LayerNorm(D)
        pos_emb = nn.Embedding(1024, ie)
    vlm.eval(), model.eval(), vl_sa.eval()
    return vlm, model, vl_sa, state_encoder, action_encoder, action_decoder, vlln, pos_emb


def main():
    vlm, model, vl_sa, state_encoder, action_encoder, action_decoder, vlln, pos_emb = build()
    v = vlm.visual
    n_patch = (IMG // 16) ** 2
    head = v.config.hidden_size // v.config.num_heads
    tc = vlm.language_model.config
    D = CFG["backbone_embedding_dim"]
    m = RC.meta
    bool_mask = lambda *s: torch.empty(*s, device="meta", dtype=torch.bool)  # noqa: E731
    stages = {
        "vision": (Vision(v), (m(n_patch, 3 * 2 * 16 * 16), m(n_patch, v.config.hidden_size), m(n_patch, head),
                               m(n_patch, head)), CAMERAS, "S2"),
        "prefix": (Prefix(vlm.language_model, CFG["select_layer"]),
                   (m(1, L, tc.hidden_size), m(1, L, tc.head_dim), m(1, L, tc.head_dim), bool_mask(1, 1, L, L),
                    *[m(IMG_TOKENS, D) for _ in range(3 * CAMERAS)]), 1, "S2"),
        "adapter": (Adapter(vlln, vl_sa, state_encoder), (m(1, L, D), m(1, 1, CFG["max_state_dim"])), 1, "S2"),
        "denoise": (Denoise(action_encoder, pos_emb, model, action_decoder, 1 / CFG["num_inference_timesteps"]),
                    (m(1, H, CFG["max_action_dim"]), m(1, 1, 1536), m(1, L, D), bool_mask(1, L), bool_mask(1, L),
                     torch.empty(1, device="meta", dtype=torch.long)), CFG["num_inference_timesteps"], "S1"),
    }
    meta = {"_model": {"name": "GR00T N1.7 (3B)", "action_horizon": H, "steps": CFG["num_inference_timesteps"],
                       "cameras": CAMERAS, "image": IMG, "prefix_tokens": L}}
    for stage, (mod, args, mult, system) in stages.items():
        with RC.sdpa_policy():
            rows, outs = record_ops.record(mod.eval(), args, device="meta")
        RC.write_stage(OUT, stage, rows)
        meta[stage] = {"multiplier": mult, "system": system, "outputs": outs, "params": RC.n_params(mod)}
        kinds = {}
        for r in rows:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        print(f"{stage:8s} x{mult} {system}  {len(rows):5d} ops  {RC.summarize(rows):8.2f} GFLOP  "
              f"{RC.n_params(mod) / 1e6:7.1f} M params  {kinds}")
    RC.write_meta(OUT, meta)
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
