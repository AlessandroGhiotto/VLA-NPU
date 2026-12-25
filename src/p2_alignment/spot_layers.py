#!/usr/bin/env python3
"""PyTorchSim spot check of the cost model on layers of the new models (container, fp32, random weights).

  python src/p2_alignment/spot_layers.py <layer> [--config configs/pytorchsim/edge_64x64_lpddr5.yml] [--dtype fp16]
  python src/p2_alignment/spot_layers.py tiles --config <yml>   (host: min-traffic tiles of every recorded spot GEMM
                                                                  -> configs/pytorchsim/mapping_<stem>.json)
  python src/p2_alignment/spot_layers.py compare          (host or container: cost model vs every finished run in
                                                           results/*/p2_spot/, hardware read from each run's log)

Layers (built from the same modules as src/p2_workloads/record_{groot,pi07}.py):
  groot_dit   GR00T N1.7 DiT: one cross-attention block (41 queries, 149 VL keys of width 2048, no mask) + one
              self-attention block, width 1536; the timestep embedding is an input
  pi07_expert one π0.7 action-expert layer (width 1024, 50 tokens, attending to 1606 prefix K/V + its own)
  pi07_expert_fold  the same with Q pre-scaled (record_common._math): Inductor otherwise moves the softmax scale
              onto the expanded, transposed K and PyTorchSim stores that copy element by element (43% of the layer)
  groot_vit   one Qwen3-VL vision block of GR00T (256 patches, width 1024, 2-D RoPE)
  pi07_vlm    one Gemma3-4B decoder layer of π0.7's prefix, minimal context (832 tokens: see build(), block-causal mask as an
              additive float mask, GQA 8/4 heads of 256, q/k norm, MLP 10240)
  pi07_vlm_768  the same at 768 tokens (on 256 lanes PyTorchSim's cat template also fails at 832 rows)
  pi07_vit    one SigLIP-So400m encoder layer of π0.7 (1024 patches of a 448x448 frame, width 1152, 16 heads of 72)
  groot_vlm   one Qwen3-VL text decoder layer of GR00T's prefix (149 tokens, width 2048, GQA 16/8 heads of 128, MLP
              6144, causal mask as an additive float mask)
  Part 2b (src/p2_workloads/record_{robodual,ticvla}.py, one layer of each with the recorders' own modules):
  robodual_llama         one LLaMA-2-7B layer of RoboDual's generalist prefill (281 tokens, width 4096, 32 heads of
                         128, MLP 11008, causal mask as an additive float mask)
  robodual_llama_256     the same at 256 tokens (at 281 PyTorchSim's cat template fails, as for pi07_vlm at 833)
  robodual_llama_decode  the same layer in one decode step: 1 query token, K/V cache of 312 positions concatenated
                         with the new token (313, the mean decode context of the first recording; today 285), no mask: matrix-vector products
  robodual_denoise       one whole forward of RoboDual's DiT specialist (resamplers, adapters, 8 DiT blocks): one
                         of the 10 spec_denoise runs (fails in PyTorchSim's template fusion: "Index names
                         length mismatch")
  robodual_dit           one DiT block of the specialist (8 action tokens, width 256, 8 heads of 32, RoPE on 16
                         channels, cross-attention to 40 resampled observation latents + 88 generalist latents)
  ticvla_qwen            one Qwen2.5-0.5B layer of TIC-VLA's prefix (1421 tokens, width 896, GQA 14/2 heads of 64,
                         MLP 4864, causal mask)
  ticvla_qwen_decode     the same layer in one decode step (K/V cache of 1520 positions, mean context 1521)
  ticvla_vit             one InternViT-300M block (1024 tokens of a 448x448 frame; the model has 1025 with the class token, which fails in PyTorchSim's MLIR lowering; width 1024,
                         16 heads of 64, layer scale)
  Part 3a (quantization; src/p2_workloads/record_pi05.py's modules):
  pi05_expert            one π0.5 action-expert layer (record_pi05.ExpertLayer: adaRMS norms, width 1024, 8/1 heads
                         of 256, MLP 4096; 50 action tokens attending to 968 prefix K/V + their own, padding mask)
  pi05_gemma_768         one Gemma-2B layer of π0.5's prefix (record_pi05.Prefix with one layer: width 2048, 8/1
                         heads of 256, MLP 16384) at 768 tokens (the prefix has 968; as for pi07_vlm_768, PyTorchSim's
                         cat template fails at row counts that are not a multiple of the array), bidirectional
                         additive float mask
  <layer>:q=<scheme>     the layer wrapped by src/p3_quant/fakequant.wrap (W8A8 static schemes, spaces written as
                         "_", e.g. pi05_expert:q=W8A8_static_attn-int8_rescale-vector): its conversions run as fp32
                         mul / round / clamp / add ops; ops.csv gets a column `fq` marking them. Output dir: the spec
                         with ":" -> "_" and "=" -> "-". These runs and the two pi05 layers are part 3 (meta "part":
                         3): spot_runs() leaves them out of the part-2 comparison and fit (validate_all.py), compare()
                         reports them in results/p3_quant/spot_conversions.csv.
  *_attn      the attention block of a layer without its norms (q/k/v/o projections, RoPE, softmax attention), and
  *_mlp       the MLP block without its norm: these have no norm, so they also run in fp16 (--dtype fp16; norms
              fail in PyTorchSim's fp16 lowering, internal/archive/progress.md section 6). Ops are recorded in fp32 (the cost
              model scales bytes by the element size).
Each run records the module's ops on CPU (record_ops, the attention routing of record_common) into
results/<config stem>/p2_spot/<layer>/ops.csv and then times it on PyTorchSim (TOGSim stats in stdout.log). The
comparison groups the ops into kernels (src/p2_dse/kernels.py) and costs them with the calibrated parameters on
the config's hardware with PyTorchSim's heuristic tiling and free preload, exactly as validate_stages.py does.
"""
import argparse
import contextlib
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "src" / "common"), str(REPO / "src" / "p2_workloads"),
                str(REPO / "src" / "p2_dse")]
LAYERS = ["groot_dit", "pi07_expert", "pi07_expert_fold", "groot_vit", "pi07_vlm", "pi07_vlm_768", "pi07_vit", "groot_vlm",
          "pi07_vlm_attn", "pi07_vlm_mlp", "pi07_vit_mlp", "groot_vlm_attn", "groot_vlm_mlp",
          "robodual_llama", "robodual_llama_decode", "robodual_denoise", "ticvla_qwen", "ticvla_qwen_decode",
          "ticvla_vit", "robodual_dit", "robodual_llama_256", "pi05_expert", "pi05_gemma_768"]
PART3 = {"pi05_expert", "pi05_gemma_768"}
FUSED = {"groot_vit": True}   # the others (also pi07_vit: the flash template needs head_dim 72 to be a multiple of the array) decompose attention into bmm + softmax: PyTorchSim's
# flash template fails on head_dim 48 (DiT) in llc and the GQA query fold hits an unsupported view; masked
# attention is decomposed by Inductor anyway
FOLD = {"pi07_expert_fold"}     # Q pre-scaled (record_common._math): no scaled, transposed K copy that PyTorchSim
# stores element by element
DEFAULT = REPO / "configs" / "pytorchsim" / "edge_64x64_lpddr5.yml"


def _import_pi07():
    argv, sys.argv = sys.argv, [sys.argv[0], "--context", "min"]     # record_pi07 parses --context at import
    try:
        import record_pi07 as P
    finally:
        sys.argv = argv
    return P


def _import_part2b(name):
    """record_robodual / record_ticvla with one LLM and one ViT layer (their configs are module-level dicts read in
    the constructors); record_ticvla parses its flags at import."""
    argv, sys.argv = sys.argv, [sys.argv[0]]
    try:
        import importlib
        P = importlib.import_module(name)
    finally:
        sys.argv = argv
    P.LM["depth"] = 1
    if name == "record_ticvla":
        P.V["num_hidden_layers"] = 1
    return P


def _build_part2b(layer, r):
    import torch
    from torch import nn

    class Lm(nn.Module):
        """One decoder layer; prefill passes the causal mask, decode passes the cache and no mask."""
        def __init__(self, body, decode):
            super().__init__()
            self.body, self.decode = body, decode

        def forward(self, h, cos, sin, *rest):
            return self.body(h, cos, sin, None, *rest) if self.decode else self.body(h, cos, sin, *rest)

    if layer.startswith(("robodual_llama", "ticvla_qwen")):
        rd = layer.startswith("robodual")
        P = _import_part2b("record_robodual" if rd else "record_ticvla")
        body = P.Llama() if rd else P.Qwen()
        body.lm_head = None                                         # not part of a layer (Qwen: 136 M params)
        hd = P.LM["head_dim"]

        def fwd(h, cos, sin, mask=None, *kv, _b=body):
            """The recorders' layer loop for one layer, without the final norm and LM head."""
            lay = _b.layers[0]
            a = lay.self_attn
            x = lay.input_layernorm(h)
            q = a.q_proj(x).view(*x.shape[:-1], -1, hd).transpose(1, 2)
            k = a.k_proj(x).view(*x.shape[:-1], -1, hd).transpose(1, 2)
            v = a.v_proj(x).view(*x.shape[:-1], -1, hd).transpose(1, 2)
            q, k = q * cos + P.rotate_half(q) * sin, k * cos + P.rotate_half(k) * sin
            if kv:
                k, v = torch.cat((kv[0], k), dim=2), torch.cat((kv[1], v), dim=2)
            o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=hd ** -0.5)
            h = h + a.o_proj(o.transpose(1, 2).reshape(*x.shape[:-1], -1))
            return h + lay.mlp(lay.post_attention_layernorm(h)), k, v
        body.forward = fwd
        w = P.LM["width"]
        kvh = P.LM["num_heads"] if rd else P.LM["num_kv_heads"]
        if layer.endswith("_decode"):
            return Lm(body, True), (r(1, 1, w), r(1, 1, 1, hd), r(1, 1, 1, hd), r(1, kvh, P.CTX - 1, hd),
                                    r(1, kvh, P.CTX - 1, hd))
        L = 256 if layer.endswith("_256") else P.PREFIX     # 281 rows: PyTorchSim's cat template (rotate_half) fails
        return Lm(body, False), (r(1, L, w), r(1, 1, L, hd), r(1, 1, L, hd), _block_mask(L, 0))
    if layer == "robodual_denoise":
        P = _import_part2b("record_robodual")
        S = P.SPEC
        return P.Denoise(), (r(1, P.NA, P.AD), r(1, P.NA, P.AD), r(1), r(1, S["static_frames"], 197, 384),
                             r(1, S["gripper_frames"], 197, 384), r(1, 197, 256), r(1, 197, 256),
                             r(1, P.LATENTS, P.LM["width"]), r(1, P.AD), r(1, 1, P.NA, P.RDIM), r(1, 1, P.NA, P.RDIM))
    if layer == "robodual_dit":
        P = _import_part2b("record_robodual")
        blk = P.DiTBlock()
        nn.init.normal_(blk.gamma, std=0.1)
        import torch.nn.functional as F

        def fwd(x, c, ctx, cos, sin, self=blk):
            """record_robodual.DiTBlock.forward with the cross-attention scores shifted by their row maximum
            instead of the global maximum: PyTorchSim fails to fuse the global max into the matmul template
            ("Index names length mismatch"); same op count and sizes."""
            B, T, _ = x.shape
            H, HEADS = P.H, P.HEADS
            sh1, sc1, g1, sh2, sc2, g2 = self.ada(F.silu(c)).chunk(6, dim=1)
            mod = lambda t, sh, sc: t * (1 + sc.unsqueeze(1)) + sh.unsqueeze(1)  # noqa: E731
            q, k, v = (t.view(B, T, HEADS, -1).transpose(1, 2)
                       for t in self.qkv(mod(self.n1(x), sh1, sc1)).chunk(3, dim=-1))
            o = P.attn_math(P.rope(q, cos, sin), P.rope(k, cos, sin), v, (H // HEADS) ** -0.5)
            x = x + g1.unsqueeze(1) * self.proj(o.transpose(1, 2).reshape(B, T, H))
            v_in, l_in = self.ln_v(x), self.ln_l(ctx)
            cq = (self.cq(v_in) * (H // HEADS) ** -0.5).view(B, T, HEADS, -1).transpose(1, 2)
            ck = self.ck(l_in).view(B, ctx.shape[1], HEADS, -1).transpose(1, 2)
            cv = self.cv(l_in).view(B, ctx.shape[1], HEADS, -1).transpose(1, 2)
            w = torch.matmul(cq, ck.transpose(-1, -2))
            w = torch.clamp(torch.clamp(w - w.amax(-1, keepdim=True), min=-50000), max=50000)
            o = torch.matmul(torch.softmax(w, dim=-1), cv).transpose(1, 2).reshape(B, T, H)
            x = x + self.gamma * self.co(o)
            return x + g2.unsqueeze(1) * self.mlp2(F.gelu(self.mlp1(mod(self.n3(x), sh2, sc2)), approximate="tanh"))
        blk.forward = fwd
        return blk, (r(1, P.NA, P.H), r(1, P.H), r(1, 5 * P.NL + P.LATENTS, P.H), r(1, 1, P.NA, P.RDIM),
                     r(1, 1, P.NA, P.RDIM))
    if layer == "ticvla_vit":
        P = _import_part2b("record_ticvla")
        vis = P.Vision()
        for p in vis.ls:
            nn.init.normal_(p, std=0.1)
        d, h = P.V["hidden_size"], P.V["num_attention_heads"]
        del vis.blocks[0]["qkv"]                                    # replaced by q, k, v below

        class B(nn.Module):
            """record_ticvla.Vision's block loop for its one block (patch embedding, pixel shuffle and projector
            left out)."""
            def __init__(self):
                super().__init__()
                self.b, self.ls = vis.blocks[0], vis.ls
                # the fused qkv Linear split into three (same FLOPs and weight bytes): with Q and K as views of one
                # buffer, PyTorchSim's bmm template drops one of its two inputs (MLIR "undeclared SSA value")
                self.q, self.k, self.v = (nn.Linear(d, d) for _ in range(3))

            def forward(self, x):
                b = self.b
                xn = b["n1"](x)
                q, k, v = (f(xn).view(1, -1, h, d // h).transpose(1, 2) for f in (self.q, self.k, self.v))
                o = P.attn_math(q, k, v, (d // h) ** -0.5).transpose(1, 2).reshape(1, -1, d)
                x = x + b["proj"](o) * self.ls[0]
                return x + b["fc2"](torch.nn.functional.gelu(b["fc1"](b["n2"](x)))) * self.ls[1]
        return B(), (r(1, P.GRID * P.GRID, d),)       # 1024: PyTorchSim's MLIR lowering fails at 1025 rows
    raise SystemExit(f"unknown layer {layer}")


def _import_pi05():
    argv, sys.argv = sys.argv, [sys.argv[0]]     # record_pi05 parses its flags at import
    try:
        import record_pi05 as P
    finally:
        sys.argv = argv
    return P


def _build_pi05(layer, r):
    import torch
    P = _import_pi05()
    E, G = P.E, P.G
    if layer == "pi05_expert":
        hd, w = E["head_dim"], E["width"]
        return P.ExpertLayer(), (r(1, P.H, w), r(1, w), r(1, G["num_kv_heads"], P.L, hd),
                                 r(1, G["num_kv_heads"], P.L, hd), r(1, 1, P.H, hd), r(1, 1, P.H, hd),
                                 torch.zeros(1, 1, P.H, P.L + P.H))      # padding mask, nothing padded
    if layer == "pi05_gemma_768":
        from transformers import GemmaConfig
        from transformers.models.gemma.modeling_gemma import GemmaModel
        gc = GemmaConfig(hidden_size=G["width"], intermediate_size=G["mlp_dim"], num_hidden_layers=1,
                         num_attention_heads=G["num_heads"], num_key_value_heads=G["num_kv_heads"],
                         head_dim=G["head_dim"], hidden_activation=G["hidden_activation"], vocab_size=8,
                         rope_theta=G["rope_theta"])
        lm = GemmaModel._from_config(gc, attn_implementation="sdpa", dtype=torch.float32)
        lm.embed_tokens = None
        L, hd = 768, G["head_dim"]
        return P.Prefix(lm), (r(1, L, G["width"]), r(1, 1, L, hd), r(1, 1, L, hd), _block_mask(L, L))
    raise SystemExit(f"unknown layer {layer}")


def parse_spec(spec):
    """<layer>[:fp16][:q=<scheme with spaces as _>] -> (layer, dtype, scheme name or None, output dir name)."""
    layer, *parts = spec.split(":")
    dtype, scheme = "fp32", None
    for p in parts:
        if p == "fp16":
            dtype = p
        elif p.startswith("q="):
            scheme = p[2:].replace("_", " ")
        else:
            raise SystemExit(f"unknown suffix {p} in {spec}")
    if layer not in LAYERS:
        raise SystemExit(f"unknown layer {layer}")
    return layer, dtype, scheme, spec.replace(":", "_").replace("=", "-")


def _block_mask(L, n_obs):
    """Additive float mask: the first n_obs tokens attend bidirectionally among themselves, the rest causally."""
    import torch
    m = torch.full((L, L), float("-inf")).triu(1)
    m[:n_obs, :n_obs] = 0
    return m[None, None]


def build(layer):
    import torch
    from torch import nn
    torch.manual_seed(0)
    r = lambda *s: torch.randn(*s) * 0.5  # noqa: E731
    part = "attn" if layer.endswith("_attn") else "mlp" if layer.endswith("_mlp") else ""
    if layer.startswith(("robodual", "ticvla")):
        return _build_part2b(layer, r)
    if layer.startswith("pi05"):
        return _build_pi05(layer, r)
    if layer.startswith("pi07_vlm"):
        P = _import_pi07()
        from transformers import Gemma3Config
        from transformers.models.gemma3.modeling_gemma3 import Gemma3DecoderLayer
        from types import SimpleNamespace
        tc = Gemma3Config.from_dict(P.CFG).text_config
        tc._attn_implementation = "sdpa"
        lay = Gemma3DecoderLayer(tc, layer_idx=0)
        # 832 tokens, not 833: PyTorchSim's cat template (RoPE's rotate_half) splits an 833-row tile wrongly and the
        # MLIR call fails (operand 833x1120 vs 833x1024); one state token less changes nothing for the check
        L, hd, w = (768 if "_768" in layer else P.L - 1), tc.head_dim, tc.hidden_size   # 768: on 256 lanes the
        # cat template also fails at 832 rows
        if part == "mlp":
            return lay.mlp, (r(1, L, w),)
        if part == "attn":
            a = lay.self_attn

            class A(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.a = a

                def forward(self, x, cos, sin, mask):
                    from transformers.models.gemma3.modeling_gemma3 import rotate_half
                    shape = (*x.shape[:-1], -1, hd)
                    q = self.a.q_proj(x).view(shape).transpose(1, 2)
                    k = self.a.k_proj(x).view(shape).transpose(1, 2)
                    v = self.a.v_proj(x).view(shape).transpose(1, 2)
                    q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
                    o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                                         scale=self.a.scaling)
                    return self.a.o_proj(o.transpose(1, 2).reshape(*x.shape[:-1], -1))
            return A(), (r(1, L, w), r(1, 1, L, hd), r(1, 1, L, hd), _block_mask(L, L - 64 - 1))
        class Pre(P.Prefix):
            """record_pi07.Prefix that also returns the hidden state: with one layer and only its K/V as outputs,
            Inductor removes the query, attention, output projection and MLP as dead code (the CPU recording
            keeps them)."""
            def forward(self, tokens, state, cos_g, sin_g, cos_l, sin_l, mask):
                h = torch.cat((tokens, self.state_proj(state)), dim=1)
                lay = self.layers[0]
                a = lay.self_attn
                from transformers.models.gemma3.modeling_gemma3 import rotate_half
                x = lay.input_layernorm(h)
                shape = (*x.shape[:-1], -1, a.head_dim)
                q = a.q_norm(a.q_proj(x).view(shape)).transpose(1, 2)
                k = a.k_norm(a.k_proj(x).view(shape)).transpose(1, 2)
                v = a.v_proj(x).view(shape).transpose(1, 2)
                cos, sin = (cos_l, sin_l) if a.is_sliding else (cos_g, sin_g)
                q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
                o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=a.scaling)
                o = a.o_proj(o.transpose(1, 2).reshape(*x.shape[:-1], -1))
                h = h + lay.post_attention_layernorm(o)
                h = h + lay.post_feedforward_layernorm(lay.mlp(lay.pre_feedforward_layernorm(h)))
                return h, k, v
        pre = Pre(SimpleNamespace(layers=nn.ModuleList([lay]), config=tc), P.STATE_DIM)
        pre.state_proj = nn.Linear(P.STATE_DIM, w)                  # record_pi07 builds it on meta
        return pre, (r(1, L - 1, w), r(1, 1, P.STATE_DIM), r(1, 1, L, hd), r(1, 1, L, hd),
                     r(1, 1, L, hd), r(1, 1, L, hd), _block_mask(L, L - 64 - 1))
    if layer.startswith("pi07_vit"):
        P = _import_pi07()
        from transformers import Gemma3Config
        from transformers.models.siglip.modeling_siglip import SiglipEncoderLayer
        vc = Gemma3Config.from_dict(P.CFG).vision_config
        vc.image_size = P.IMG
        vc._attn_implementation = "sdpa"
        lay = SiglipEncoderLayer(vc)
        n, w = (P.IMG // vc.patch_size) ** 2, vc.hidden_size
        if part == "mlp":
            return lay.mlp, (r(1, n, w),)

        class V(nn.Module):
            def __init__(self, body):
                super().__init__()
                self.body = body

            def forward(self, x):
                out = self.body(x, None)
                return out[0] if isinstance(out, tuple) else out
        return V(lay.self_attn if part == "attn" else lay), (r(1, n, w),)
    if layer.startswith("groot_vlm"):
        import record_groot as G
        from transformers import Qwen3VLConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextDecoderLayer
        tc = Qwen3VLConfig.from_dict(G.VLM_CFG).text_config
        tc._attn_implementation = "sdpa"
        lay = Qwen3VLTextDecoderLayer(tc, layer_idx=0)
        L, w, hd = G.L, tc.hidden_size, tc.head_dim
        if part == "mlp":
            return lay.mlp, (r(1, L, w),)

        class Q(nn.Module):
            def __init__(self, body):
                super().__init__()
                self.body = body

            def forward(self, x, cos, sin, mask):
                if part == "attn":
                    return self.body(x, position_embeddings=(cos, sin), attention_mask=mask)[0]
                out = self.body(x, position_embeddings=(cos, sin), attention_mask=mask)
                return out[0] if isinstance(out, tuple) else out
        body = lay.self_attn if part == "attn" else lay
        if part == "attn":                     # without the q/k RMSNorm (fp16 cannot lower it)
            body.q_norm, body.k_norm = nn.Identity(), nn.Identity()
        return Q(body), (r(1, L, w), r(1, L, hd), r(1, L, hd), _block_mask(L, 0))
    if layer == "groot_dit":
        import record_groot as G
        cfg = dict(G.CFG["diffusion_model_cfg"], num_layers=2)
        dit = G.dit.AlternateVLDiT(**cfg, cross_attention_dim=G.CFG["backbone_embedding_dim"])

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.b0, self.b1 = dit.transformer_blocks[0], dit.transformer_blocks[1]

            def forward(self, h, enc, temb):
                h = self.b0(h, encoder_hidden_states=enc, temb=temb)
                return self.b1(h, temb=temb)
        return M(), (r(1, 41, 1536), r(1, G.L, 2048), r(1, 1536))
    if layer in ("pi07_expert", "pi07_expert_fold"):
        P = _import_pi07()
        tc = P.CFG["text_config"]
        lay = P.ExpertLayer(P.EXPERT_WIDTH, P.EXPERT_MLP, tc["num_attention_heads"], tc["num_key_value_heads"],
                            tc["head_dim"])
        hd, kvh = tc["head_dim"], tc["num_key_value_heads"]
        return lay, (r(1, P.H, 1024), r(1, 1024), r(1, kvh, P.L, hd), r(1, kvh, P.L, hd), r(1, 1, P.H, hd),
                     r(1, 1, P.H, hd))
    if layer == "groot_vit":
        import record_groot as G
        from transformers import Qwen3VLConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionBlock
        vc = Qwen3VLConfig.from_dict(G.VLM_CFG).vision_config
        vc._attn_implementation = "sdpa"
        blk = Qwen3VLVisionBlock(vc)
        n, head = 256, vc.hidden_size // vc.num_heads
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision

        def attn_one_image(self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None, **kw):
            # Qwen3VLVisionAttention.forward for a single image: no cu_seqlens split (its lengths.tolist() breaks
            # torch.compile into eager pieces that TOGSim never sees); same math
            seq = hidden_states.shape[0]
            q, k, v = self.qkv(hidden_states).reshape(seq, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
            q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
            q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
            o = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=self.scaling)
            return self.proj(o.transpose(1, 2).reshape(seq, -1).contiguous())
        type(blk.attn).forward = attn_one_image

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.blk = blk

            def forward(self, x, cos, sin):
                cu = torch.tensor([0, n], dtype=torch.int32)
                return self.blk(x, cu_seqlens=cu, position_embeddings=(cos, sin))
        return M(), (r(n, vc.hidden_size), r(n, head), r(n, head))
    raise SystemExit(f"unknown layer {layer}")


def run(spec, config, dtype="fp32"):
    import torchsim_common as C
    if dtype != "fp32" and f":{dtype}" not in spec:      # --dtype fp16 is the spec suffix :fp16
        spec = f"{spec}:{dtype}"
    layer, dtype, scheme, name = parse_spec(spec)
    out = C.RESULTS / Path(config).stem / "p2_spot" / name
    out.mkdir(parents=True, exist_ok=True)
    C.tee_output(out / "stdout.log")
    C.setup(out, config)
    import torch
    import record_common as RC
    import record_ops
    from Simulator.simulator import TOGSimulator
    from torch.nn.attention import SDPBackend, sdpa_kernel

    fused = FUSED.get(layer, False)
    if not fused:             # keep the explicit attention: Inductor would pattern-match it back into SDPA
        import torch._inductor.fx_passes.fuse_attention as fa
        fa._sfdp_init = lambda: None
    mod, args = build(layer)
    mod = mod.eval()
    fq = None
    if scheme:
        sys.path.insert(0, str(REPO / "src" / "p3_quant"))
        import fakequant as fq
        import formats
        mod = fq.wrap(mod, formats.SCHEMES[scheme]).eval()
    qctx = (lambda: fq.attention(mod)) if fq else contextlib.nullcontext
    rec = fq.record if fq else record_ops.record
    with torch.no_grad(), RC.sdpa_policy(fused, layer in FOLD), qctx(), sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
        rows, outs = rec(mod, args)           # always recorded in fp32 (bytes scale with dtype)
    with (out / "ops.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {"layer": layer, "config": str(config), "dtype": dtype, "outputs": outs}
    if scheme or layer in PART3:
        meta.update(part=3, scheme=scheme)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[{layer}] recorded {len(rows)} ops", flush=True)

    dev = torch.device("npu:0")
    dt = {"fp32": torch.float32, "fp16": torch.float16}[dtype]
    mod = mod.to(dev, dt)
    args = tuple(x.to(dev, dt) for x in args)
    opt = torch.compile(dynamic=False)(mod)
    with torch.no_grad(), RC.sdpa_policy(fused, layer in FOLD), qctx(), sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
        with TOGSimulator(config_path=str(config)):
            torch.npu.launch_model(opt, *args, stream_index=0, timestamp=0)
            torch.npu.synchronize()
    C.require_stats(out / "stdout.log")
    print(f"[{layer}] timing run done, logs in {out}", flush=True)


def spot_runs(part3=False):
    """Every finished spot run: (run dir, meta). Part-3 runs (meta "part": 3) only with part3=True, and then only
    those."""
    for d in sorted(REPO.glob("results/*/p2_spot/*")):
        log = (d / "stdout.log").read_text(errors="replace") if (d / "stdout.log").exists() else ""
        if "timing run done" in log and "Backend compiler exception" not in log and (d / "meta.json").exists():
            meta = json.loads((d / "meta.json").read_text())
            if (meta.get("part") == 3) == part3:
                yield d, meta


def tiles(config, n_extra=2):
    """Min-traffic tiles of every mm/addmm recorded by the spot runs so far and of SmolVLA's GEMMs
    (results/gemm_shapes.csv), for the config's array and scratchpad, merged into configs/pytorchsim/mapping_<stem>.json.
    n_extra=2 is src/p1_profiling/make_mapping.py's rule (room for two fused output-sized buffers); n_extra=0 is the
    DSE's min_traffic policy (src/p2_dse/dse.py), which never moves more bytes than PyTorchSim's heuristic."""
    import re
    import mapping
    cfg = Path(config).read_text()
    lanes = int(re.search(r"^vpu_num_lanes:\s*(\d+)", cfg, re.M).group(1))
    spl = int(re.search(r"^vpu_spad_size_kb_per_lane:\s*(\d+)", cfg, re.M).group(1)) << 10
    shapes = set()
    for d, _ in spot_runs():
        for r in csv.DictReader(open(d / "ops.csv")):
            if r["kind"] == "gemm" and r["op"].split(".")[0] in ("mm", "addmm") and int(r["M"]) > 1:
                shapes.add((int(r["M"]), int(r["N"]), int(r["K"])))
    for r in csv.DictReader(open(REPO / "results" / "gemm_shapes.csv")):
        if r["op"] in ("mm", "addmm", "conv(im2col)") and int(r["M"]) > 1:
            shapes.add((int(r["M"]), int(r["N"]), int(r["K"])))
    out = Path(config).parent / f"mapping_{Path(config).stem}.json"
    tl = json.loads(out.read_text()) if out.exists() else {}
    for M, N, K in sorted(shapes):
        # keyed by shape only (PyTorchSim's format): fp16 runs on the same config use the fp32 tile, which fits
        tl[f"{M}_{N}_{K}"] = mapping.min_traffic_tile(M, N, K, lanes, spl, 4, n_extra=n_extra).key()
    out.write_text(json.dumps(tl, indent=1) + "\n")
    print(f"{len(shapes)} GEMM shapes -> {out}")


def spot_hardware(d, meta):
    """cost_model.Hardware of a spot run: TOGSim's startup lines, the scratchpad and forced tiles of its config."""
    import re
    import cost_model as CM
    import parse_togsim
    h = parse_togsim.hardware(d / "stdout.log")
    yml_path = REPO / "configs" / "pytorchsim" / Path(meta["config"]).name
    yml = yml_path.read_text()
    spl = int(re.search(r"^vpu_spad_size_kb_per_lane:\s*(\d+)", yml, re.M).group(1)) << 10
    tl = {}
    if re.search(r"^codegen_mapping_strategy:\s*external", yml, re.M):
        tl = json.loads((yml_path.parent / f"mapping_{yml_path.stem}.json").read_text())
    eb = {"fp32": 4, "fp16": 2}[meta.get("dtype", "fp32")]
    return CM.Hardware(h["sa_dim"], spl, h["dram_gbs"], h["freq_mhz"] / 1e3, elem_bytes=eb, tiles=tl,
                       preload_free=True)


def compare(prm=None, quiet=False):
    """Cost model vs PyTorchSim for every finished spot run: total cycles, and per kernel class where the run was
    replayed (replay_trace.py). Classes follow PyTorchSim's kernel names, so a GEMM fused into a norm or an
    activation kernel is counted as "other vector" there: compare the totals."""
    import cost_model as CM
    import kernels as KM
    import parse_togsim
    from collections import defaultdict
    prm = prm or CM.load_params()
    rows = []
    for d, meta in spot_runs():
        hw = spot_hardware(d, meta)
        stem = d.parent.parent.name
        ks = KM.group(KM.load_ops(d / "ops.csv"), meta["outputs"])
        model = defaultdict(lambda: [0.0, 0, 0.0])
        for k in ks:
            c = CM.kernel_cost(k, hw, prm)
            model[k.cls][0] += c["cycles"]
            model[k.cls][1] += 1
            model[k.cls][2] += c["bytes"] / 1e6
        sim = defaultdict(lambda: [0, 0, 0.0])
        if (d / "inst_kernels.csv").exists():
            cls = {}
            for r in csv.DictReader(open(d / "inst_kernels.csv")):
                sim[r["class"]][0] += int(r["cycles"])
                sim[r["class"]][1] += 1
                cls[r["kernel"]] = r["class"]
            for r in csv.DictReader(open(d / "inst_traffic.csv")):
                sim[cls[r["kernel"]]][2] += float(r["mb"])
        total = parse_togsim.parse_log(d / "stdout.log")["cycles"]
        for cl in ["total"] + sorted(set(model) | set(sim)):
            m = [sum(v[i] for v in model.values()) for i in range(3)] if cl == "total" else model[cl]
            sc = total if cl == "total" else sim[cl][0]
            rows.append({"layer": d.name, "config": stem, "dtype": meta.get("dtype", "fp32"), "class": cl,
                         "kernels_model": m[1], "kernels_sim": "" if cl == "total" else sim[cl][1],
                         "cycles_model": round(m[0]), "cycles_sim": sc,
                         "ratio": round(m[0] / sc, 3) if sc else "",
                         "mb_model": round(m[2], 1), "mb_sim": "" if cl == "total" else round(sim[cl][2], 1)})
            if not quiet and cl == "total":
                print(f"{stem:28s} {d.name:20s} model {m[0] / 1e6:8.3f} M  PyTorchSim {sc / 1e6:8.3f} M  "
                      f"ratio {m[0] / sc if sc else float('nan'):5.2f}")
    if rows and not quiet:
        out = REPO / "results" / "p2_alignment" / "spot_layers.csv"
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {out.relative_to(REPO)}")
    return rows


def _is_quantize_kernel_name(op):
    """A PyTorchSim kernel (Inductor name = its fused FX nodes) holding a fake-quant round or clamp: only the
    quantize ops use them in the part-3 layers."""
    return any(t in ("round", "clamp") for t in op.split("_"))


def compare_p3(prm=None, quiet=False):
    """Part-3 runs (pi05 layers, fake-quant layers): model / PyTorchSim for the whole layer, for the kernels holding a
    quantize (model: tagged ops of ops.csv; PyTorchSim: kernels whose name has round or clamp), and for the
    conversion overhead (fake-quant run minus the plain run of the same layer and config). The model runs on the
    wrapped layer's graph with every buffer at 4 B (uniform fp32, PyTorchSim's heuristic tiling, free preload), as
    for the part-2 spot runs. Kernels holding any conversion (also a rescale, whose mul / add have no name of their
    own in PyTorchSim) are given for the model only. -> results/p3_quant/spot_conversions.csv

    Inductor fuses these runs differently from kernels.group, so the class rows compare different kernel sets:
      - a rescale is often fused into its GEMM as an epilogue (e.g. mul_3_mm_add_2, mm_1_add_3_mul_5); the model
        always runs it as a separate vector kernel after the GEMM;
      - in the Gemma layer each per-Linear quantize kernel recomputes the whole RMSNorm of its input (kernels named
        pow_1_mul_2_mul_1_clamp_max_round_1_add_mean_rsqrt_mul_clamp_min_add_1, about 273 k cycles, three times); in
        the expert the norm output is stored and each of the q / k / v quantizes is a small kernel of its own;
      - quantizes join the softmax kernel (probabilities) and the GELU * up kernel (input of the down projection);
    so PyTorchSim's "kernels with a quantize" also hold norm, softmax and GELU work (e.g. Gemma attn-int8: the 1.1 M
    cycle softmax kernel and the 12.8 M cycle GELU * up kernel). Kernels quantizing the whole KV cache after the cat
    (fakequant quantizes there; quantize.py stores the cache in int8 and has no such op) are included too: in
    robodual_llama_decode they are 567 k of the 588 k PyTorchSim cycles of the class, in pi05_expert about 139 k of
    462 k."""
    import cost_model as CM
    import kernels as KM
    import parse_togsim
    prm = prm or CM.load_params()

    def cost(d, meta):
        """(kernels, model cycles per kernel, PyTorchSim total cycles) of a run."""
        ks = KM.group(KM.load_ops(d / "ops.csv"), meta["outputs"])
        return ks, [CM.kernel_cost(k, spot_hardware(d, meta), prm)["cycles"] for k in ks], \
            parse_togsim.parse_log(d / "stdout.log")["cycles"]
    runs = {d: (meta, *cost(d, meta)) for d, meta in spot_runs(part3=True)}
    rows = []
    for d, (meta, ks, cyc, sim) in runs.items():
        if not meta.get("scheme"):
            continue
        tag = {int(r["idx"]): r["fq"] for r in csv.DictReader(open(d / "ops.csv")) if r.get("fq")}
        quant = [c for k, c in zip(ks, cyc) if any(tag.get(o.idx) == "quantize" for o in k.ops)]
        conv = [c for k, c in zip(ks, cyc) if any(o.idx in tag for o in k.ops)]
        sq = []
        if (d / "inst_kernels.csv").exists():
            sq = [int(r["cycles"]) for r in csv.DictReader(open(d / "inst_kernels.csv"))
                  if _is_quantize_kernel_name(r["operation"])]
        base = dict(layer=meta["layer"], scheme=meta["scheme"], config=d.parent.parent.name, run=d.name)
        pd = d.parent / meta["layer"]           # the plain run (a part-2 run for a part-2 layer)
        plain = runs[pd][2:] if pd in runs else next((cost(p, m)[1:] for p, m in spot_runs() if p == pd), None)
        items = [("whole layer", len(ks), "", sum(cyc), sim),
                 ("kernels with a quantize", len(quant), len(sq) if sq else "", sum(quant), sum(sq) if sq else ""),
                 ("kernels with a conversion (model only)", len(conv), "", sum(conv), "")]
        if plain:
            items.append(("plain layer", len(plain[0]), "", sum(plain[0]), plain[1]))
            items.append(("conversion overhead (q run - plain run)", "", "", sum(cyc) - sum(plain[0]),
                          sim - plain[1]))
        for what, km, ksim, cm, cs in items:
            rows.append({**base, "what": what, "kernels_model": km, "kernels_sim": ksim, "cycles_model": round(cm),
                         "cycles_sim": cs, "ratio": round(cm / cs, 3) if cs else ""})
            if not quiet:
                print(f"{d.name:58s} {what:40s} model {cm / 1e6:8.3f} M  PyTorchSim "
                      f"{(cs / 1e6 if cs != '' else float('nan')):8.3f} M  ratio {rows[-1]['ratio']}")
    if rows and not quiet:
        out = REPO / "results" / "p3_quant" / "spot_conversions.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {out.relative_to(REPO)}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layer", help="a layer spec (see the docstring), compare or tiles")
    ap.add_argument("--config", default=str(DEFAULT))
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--n-extra", type=int, default=2, help="tiles: output-sized buffers reserved (DSE rule: 0)")
    a = ap.parse_args()
    config = Path(a.config).resolve()
    if a.layer == "compare":
        compare()
        compare_p3()
    elif a.layer == "tiles":
        tiles(config, a.n_extra)
    else:
        run(a.layer, config, a.dtype)


if __name__ == "__main__":
    main()
