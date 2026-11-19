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
  *_attn      the attention block of a layer without its norms (q/k/v/o projections, RoPE, softmax attention), and
  *_mlp       the MLP block without its norm: these have no norm, so they also run in fp16 (--dtype fp16; norms
              fail in PyTorchSim's fp16 lowering, docs/progress.md section 6). Ops are recorded in fp32 (the cost
              model scales bytes by the element size).
Each run records the module's ops on CPU (record_ops, the attention routing of record_common) into
results/<config stem>/p2_spot/<layer>/ops.csv and then times it on PyTorchSim (TOGSim stats in stdout.log). The
comparison groups the ops into kernels (src/p2_dse/kernels.py) and costs them with the calibrated parameters on
the config's hardware with PyTorchSim's heuristic tiling and free preload, exactly as validate_stages.py does.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "src" / "common"), str(REPO / "src" / "p2_workloads"),
                str(REPO / "src" / "p2_dse")]
LAYERS = ["groot_dit", "pi07_expert", "pi07_expert_fold", "groot_vit", "pi07_vlm", "pi07_vlm_768", "pi07_vit", "groot_vlm",
          "pi07_vlm_attn", "pi07_vlm_mlp", "pi07_vit_mlp", "groot_vlm_attn", "groot_vlm_mlp"]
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


def run(layer, config, dtype="fp32"):
    import torchsim_common as C
    out = C.RESULTS / Path(config).stem / "p2_spot" / (layer if dtype == "fp32" else f"{layer}_{dtype}")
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
    with torch.no_grad(), RC.sdpa_policy(fused, layer in FOLD), sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
        rows, outs = record_ops.record(mod, args)           # always recorded in fp32 (bytes scale with dtype)
    with (out / "ops.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "meta.json").write_text(json.dumps({"layer": layer, "config": str(config), "dtype": dtype,
                                               "outputs": outs}, indent=1))
    print(f"[{layer}] recorded {len(rows)} ops", flush=True)

    dev = torch.device("npu:0")
    dt = {"fp32": torch.float32, "fp16": torch.float16}[dtype]
    mod = mod.to(dev, dt)
    args = tuple(x.to(dev, dt) for x in args)
    opt = torch.compile(dynamic=False)(mod)
    with torch.no_grad(), RC.sdpa_policy(fused, layer in FOLD), sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
        with TOGSimulator(config_path=str(config)):
            torch.npu.launch_model(opt, *args, stream_index=0, timestamp=0)
            torch.npu.synchronize()
    C.require_stats(out / "stdout.log")
    print(f"[{layer}] timing run done, logs in {out}", flush=True)


def spot_runs():
    """Every finished spot run: (run dir, meta)."""
    for d in sorted(REPO.glob("results/*/p2_spot/*")):
        log = (d / "stdout.log").read_text(errors="replace") if (d / "stdout.log").exists() else ""
        if "timing run done" in log and "Backend compiler exception" not in log and (d / "meta.json").exists():
            yield d, json.loads((d / "meta.json").read_text())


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layer", choices=LAYERS + ["compare", "tiles"])
    ap.add_argument("--config", default=str(DEFAULT))
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--n-extra", type=int, default=2, help="tiles: output-sized buffers reserved (DSE rule: 0)")
    a = ap.parse_args()
    config = Path(a.config).resolve()
    if a.layer == "compare":
        compare()
    elif a.layer == "tiles":
        tiles(config, a.n_extra)
    else:
        run(a.layer, config, a.dtype)


if __name__ == "__main__":
    main()
