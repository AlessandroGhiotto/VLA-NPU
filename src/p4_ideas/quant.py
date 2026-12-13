"""int8 emulation of SmolVLA on CPU (part 4 Track B, Task 4): calibration, the quantized forward with exact int32
accumulators and fault hooks, and the accuracy gate.

Reference: SmolVLA as lerobot runs it (VLM and expert weights and activations in bfloat16, attention scores and
softmax in fp32, state / action projections in fp32), called "fp32" in the gate for short. The emulation replaces
its GEMMs and, per scheme, its attention; every other operation stays as in the reference (the vector unit).

What is quantized (part 3a's schemes, `src/p3_quant/formats.py`):
  - every nn.Linear that runs (vision encoder, connector, VLM text layers, action expert, state / action / time
    projections): int8 input (static: one scale per layer from calibration; dynamic: one scale per token at run
    time), int8 weights (one scale per output channel, max|w| / 127), int32 accumulator, rescale to float
    (acc * s_x * s_w + bias);
  - with `attn-int8`, the two attention matmuls of the vision encoder, the VLM and the expert: Q, K, V int8 (static
    scales per attention site), softmax in fp32, probabilities int8 with scale 1/127, int32 accumulators. The prefix
    KV cache is stored as int8 (the K/V written into the cache are quantized when written);
  - with `attn-bf16`, the attention inputs (Q, K, V, probabilities) and the KV cache are rounded to bfloat16.

Exactness: the integer matmuls run as float32 matmuls of integer values in slices of at most 1024 along the inner
dimension (|partial sum| <= 1024 * 2^14 = 2^24, exact in float32 in any summation order), summed in float64 (exact
below 2^53), then wrapped to int32. The result equals `src/p4_rtl/golden.py::gemm_i32` (test), at about the speed of
a float32 matmul.

Attention sites: the vision encoder's attention modules by module name; the VLM / expert attention as
`attn.prefix.<layer>` (query length != chunk size: the prefix fill) and `attn.expert.<layer>` (query length ==
chunk size: a denoising step). The prefix is never 50 tokens long (2 x 64 image tokens alone), so the rule is safe.

Fault hook: `QuantSim(..., fault=f)` calls `f(site, name, t) -> t` with integer-valued float tensors at two points:
site "weight" (the int8 weight of Linear `name`, before the matmul; return a modified copy to inject) and site "acc"
(the int32 accumulator of Linear or attention matmul `name`; attention matmuls are named `<site>.qk` and `<site>.pv`).
KV faults act directly on the int8 KV cache (`QuantSim.kv_scale(layer)` gives the scale of each cache entry).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

SCHEMES = ("W8A8 static attn-int8", "W8A8 static attn-bf16", "W8A8 dynamic attn-bf16")
CHUNK_K = 1024                    # inner-dimension slice of the exact integer matmul
CALIB_Q = 0.999                   # activation scale = 99.9th percentile of |x| / 127


# ---------------------------------------------------------------- NumPy core

def wrap32(a) -> np.ndarray:
    """Two's-complement wrap of integers to int32 (as int64)."""
    a = np.asarray(a, dtype=np.int64)
    return ((a + 2 ** 31) % 2 ** 32) - 2 ** 31


def int8_gemm_wrap(x_q, w_q) -> np.ndarray:
    """x_q (M, K) int8 @ w_q (N, K) int8 (nn.Linear layout) -> (M, N) int32, wrapped like the tile's accumulator."""
    x_q, w_q = np.asarray(x_q), np.asarray(w_q)
    assert x_q.dtype == np.int8 and w_q.dtype == np.int8, (x_q.dtype, w_q.dtype)
    return wrap32(x_q.astype(np.int64) @ w_q.astype(np.int64).T).astype(np.int32)


# ---------------------------------------------------------------- torch helpers

def quantize(x, scale, lo: int = -128, hi: int = 127):
    """round(x / scale) clamped to [lo, hi], as an integer-valued float tensor."""
    import torch
    return torch.clamp(torch.round(x / scale), lo, hi)


def quantize_weight(w, scale):
    """Per-output-channel int8 weights (nn.Linear layout (out, in)); scale has shape (out,)."""
    return quantize(w, scale[:, None], -127, 127)


def imatmul(a, b):
    """Exact a @ b for integer-valued float tensors (|values| <= 128), batched; float64 result."""
    import torch
    k = a.shape[-1]
    if k <= CHUNK_K:
        return torch.matmul(a.float(), b.float()).double()
    out = None
    for lo in range(0, k, CHUNK_K):
        part = torch.matmul(a[..., lo:lo + CHUNK_K].float(), b[..., lo:lo + CHUNK_K, :].float()).double()
        out = part if out is None else out + part
    return out


def wrap32_t(acc):
    """Two's-complement wrap of an integer-valued float64 tensor to the int32 range."""
    import torch
    if acc.numel() == 0 or (acc.abs().max() < 2 ** 31).item():
        return acc
    return torch.remainder(acc + 2 ** 31, 2 ** 32) - 2 ** 31


def int8_matmul(x_q, w_q):
    """int8 x_q (M, K) @ int8 w_q (N, K).T -> int32 tensor, the torch twin of int8_gemm_wrap."""
    import torch
    return wrap32_t(imatmul(x_q.double(), w_q.double().T)).to(torch.int32)


def bf16(t):
    import torch
    return t.to(torch.bfloat16).to(t.dtype)


class AbsHist:
    """Histogram of log2|x| (1/256-octave bins between 2^-40 and 2^24) for pooled percentiles over many calls."""
    LO, HI, BINS = -40.0, 24.0, 16384

    def __init__(self):
        import torch
        self.h = torch.zeros(self.BINS, dtype=torch.float64)
        self.zeros = 0
        self.n = 0

    def add(self, t):
        import torch
        a = t.detach().abs().flatten().float()
        nz = a[a > 0]
        self.n += a.numel()
        self.zeros += a.numel() - nz.numel()
        if nz.numel():
            lg = torch.log2(nz).clamp(self.LO, self.HI - 1e-3)
            self.h += torch.histc(lg, self.BINS, self.LO, self.HI).double()

    def quantile(self, q: float) -> float:
        import torch
        target = q * self.n - self.zeros
        if self.n == 0 or target <= 0:
            return 0.0
        i = int(torch.searchsorted(torch.cumsum(self.h, 0), torch.tensor(target, dtype=torch.float64)).item())
        return float(2.0 ** (self.LO + (min(i, self.BINS - 1) + 1) * (self.HI - self.LO) / self.BINS))


@dataclass
class Scales:
    weight: dict = field(default_factory=dict)     # Linear name -> (out,) tensor, max|w| / 127
    act: dict = field(default_factory=dict)        # Linear name -> float, p99.9 |x| / 127
    attn: dict = field(default_factory=dict)       # attention site -> {"q": s, "k": s, "v": s}; probabilities 1/127


def save_scales(sc: Scales, path: Path):
    """Plain-dict pickle (loadable from any module)."""
    import pickle
    path.write_bytes(pickle.dumps({"weight": sc.weight, "act": sc.act, "attn": sc.attn}))


def load_scales(path: Path) -> Scales:
    """Reads save_scales files and older pickles of the Scales dataclass written when quant.py ran as __main__."""
    import io
    import pickle

    class _U(pickle.Unpickler):
        def find_class(self, module, name):
            if name == "Scales":
                return Scales
            return super().find_class(module, name)
    obj = _U(io.BytesIO(path.read_bytes())).load()
    return obj if isinstance(obj, Scales) else Scales(**obj)


def _scale(hist: AbsHist) -> float:
    return max(hist.quantile(CALIB_Q), 1e-8) / 127.0


# ---------------------------------------------------------------- instrumentation

class _Instrument:
    """Patches a module tree in one of two modes: "calibrate" (fp32 forward, records |x| histograms) or "quant"
    (the int8 / bf16 emulation). Restores everything on exit."""

    def __init__(self, root, mode: str, scales: Scales | None = None, scheme: str | None = None, fault=None,
                 chunk_size: int = 50):
        assert mode in ("calibrate", "quant")
        if mode == "quant":
            assert scheme in SCHEMES, scheme
        self.root, self.mode, self.scales, self.scheme, self.fault = root, mode, scales, scheme, fault
        self.chunk = chunk_size
        self.dynamic = scheme is not None and "dynamic" in scheme
        self.attn_int8 = scheme is not None and "attn-int8" in scheme
        self.hist: dict = {}
        self.layer = None              # current VLM / expert layer index
        self.kv_quantized = False      # the K/V of the next attention call came through the cache (already rounded)
        self.kv_scale: dict = {}       # layer -> [(start, stop, k scale, v scale)] along the cache length
        self.vwe = None
        self._undo = []

    # ---- histograms
    def _h(self, key):
        if key not in self.hist:
            self.hist[key] = AbsHist()
        return self.hist[key]

    # ---- Linear
    def _linear(self, name, lin):
        import torch
        if self.mode == "calibrate":
            def fwd(x):
                self._h(("act", name)).add(x)
                return torch.nn.functional.linear(x, lin.weight, lin.bias)
            return fwd
        # int8 weights from the checkpoint's weights (bf16 for the VLM and expert); outputs in the input's dtype
        sw = self.scales.weight[name]
        wq = quantize_weight(lin.weight.detach().float(), sw).to(torch.int8)      # stored as int8 (memory)
        sx_static = self.scales.act.get(name)

        def fwd(x):
            shp = x.shape
            x2 = x.reshape(-1, shp[-1]).float()
            if self.dynamic:
                sx = x2.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127.0
            else:
                sx = sx_static
            xq = quantize(x2, sx)
            w = wq if self.fault is None else self.fault("weight", name, wq)
            acc = wrap32_t(imatmul(xq, w.T))
            if self.fault is not None:
                acc = self.fault("acc", name, acc)
            y = (acc * (sx * sw[None, :]).double()).float()
            if lin.bias is not None:
                y = y + lin.bias
            return y.reshape(*shp[:-1], -1).to(x.dtype)
        return fwd

    # ---- attention core shared by both attention implementations (q, k, v: (B, H, T, D) after GQA expansion)
    def _attn(self, site, q, k, v, mask_fn, scaling, kv_done):
        import torch
        if not self.attn_int8:
            q, p_k, p_v = bf16(q.float()), k.float(), v.float()
            if not kv_done:
                p_k, p_v = bf16(p_k), bf16(p_v)
            s = torch.matmul(q, p_k.transpose(-1, -2)) * scaling
            p = bf16(torch.softmax(mask_fn(s), dim=-1, dtype=torch.float32))
            return torch.matmul(p, p_v)
        import torch
        sc = self.scales.attn[site]
        qq = quantize(q.float(), sc["q"])
        n = k.shape[-2]
        if kv_done:                    # cache entries: integers times the scale of the site that wrote them
            segs = [(a, min(b, n), sk, sv) for a, b, sk, sv in self.kv_scale[self.layer] if a < n]
            sk_t = torch.empty(n, dtype=torch.float32)
            sv_t = torch.empty(n, dtype=torch.float32)
            for a, b, sk, sv in segs:
                sk_t[a:b], sv_t[a:b] = sk, sv
            kq = torch.round(k.float() / sk_t[:, None])
            vq = torch.round(v.float() / sv_t[:, None])
        else:
            segs = [(0, n, sc["k"], sc["v"])]
            sk_t = torch.full((n,), sc["k"], dtype=torch.float32)
            kq, vq = quantize(k.float(), sc["k"]), quantize(v.float(), sc["v"])
        acc = wrap32_t(imatmul(qq, kq.transpose(-1, -2)))
        if self.fault is not None:
            acc = self.fault("acc", site + ".qk", acc)
        s = (acc * (sc["q"] * sk_t).double()).float() * scaling       # per-key scale along the last axis
        p = torch.softmax(mask_fn(s), dim=-1, dtype=torch.float32)
        pq = quantize(p, 1.0 / 127.0, 0, 127)
        out = None
        for i, (a, b, _, sv) in enumerate(segs):   # one int32 accumulation per cache segment (one scale each)
            acc = wrap32_t(imatmul(pq[..., a:b], vq[..., a:b, :]))
            if self.fault is not None:
                acc = self.fault("acc", site + (".pv" if i == 0 else f".pv{i}"), acc)
            part = acc * (sv / 127.0)
            out = part if out is None else out + part
        return out.float()

    # ---- VLM / expert attention (SmolVLMWithExpertModel.eager_attention_forward)
    def _vlm_attn(self, orig):
        import torch

        def fwd(attention_mask, batch_size, head_dim, query_states, key_states, value_states):
            vwe = self.vwe
            n_h, n_kv = vwe.num_attention_heads, vwe.num_key_value_heads
            g = n_h // n_kv
            site = f"attn.{'expert' if query_states.shape[1] == self.chunk else 'prefix'}.{self.layer}"
            kv_done, self.kv_quantized = self.kv_quantized, False
            if self.mode == "calibrate":
                self._record(site, query_states, key_states, value_states, kv_done)
                return orig(attention_mask, batch_size, head_dim, query_states, key_states, value_states)
            L = key_states.shape[1]
            k = key_states[:, :, :, None, :].expand(batch_size, L, n_kv, g, head_dim).reshape(batch_size, L, n_h,
                                                                                              head_dim)
            v = value_states[:, :, :, None, :].expand(batch_size, L, n_kv, g, head_dim).reshape(batch_size, L, n_h,
                                                                                                head_dim)
            q, k, v = query_states.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            big_neg = torch.finfo(torch.float32).min

            def mask_fn(s):
                return torch.where(attention_mask[:, None, :, :], s, big_neg)

            out = self._attn(site, q, k, v, mask_fn, head_dim ** -0.5, kv_done).to(value_states.dtype)
            return out.permute(0, 2, 1, 3).reshape(batch_size, -1, n_h * head_dim)
        return fwd

    def _layer_tracker(self, orig):
        def fwd(*args, **kwargs):
            idx = kwargs["layer_idx"] if "layer_idx" in kwargs else args[2]
            self.layer = idx
            return orig(*args, **kwargs)
        return fwd

    # ---- KV cache writes (DynamicCache.update): K/V are rounded when written into the cache
    def _cache_update(self, orig):
        def update(cache_self, key_states, value_states, layer_idx, *args, **kwargs):
            phase = "expert" if key_states.shape[2] == self.chunk else "prefix"
            site = f"attn.{phase}.{layer_idx}"
            if self.mode == "calibrate":
                self._h((site, "k")).add(key_states)
                self._h((site, "v")).add(value_states)
            elif self.attn_int8:
                layer = cache_self.layers[layer_idx] if len(cache_self.layers) > layer_idx else None
                start = layer.keys.shape[2] if layer is not None and getattr(layer, "keys", None) is not None \
                    and layer.keys.dim() == 4 else 0
                sk, sv = self.scales.attn[site]["k"], self.scales.attn[site]["v"]
                key_states = quantize(key_states.float(), sk) * sk
                value_states = quantize(value_states.float(), sv) * sv
                segs = [seg for seg in self.kv_scale.get(layer_idx, []) if seg[0] < start]
                self.kv_scale[layer_idx] = segs + [(start, start + key_states.shape[2], sk, sv)]
            else:
                key_states, value_states = bf16(key_states.float()), bf16(value_states.float())
            self.kv_quantized = True
            return orig(cache_self, key_states, value_states, layer_idx, *args, **kwargs)
        return update

    # ---- vision attention (transformers' SmolVLMVisionAttention through ALL_ATTENTION_FUNCTIONS)
    def _record(self, site, q, k, v, kv_done):
        self._h((site, "q")).add(q)
        if not kv_done:
            self._h((site, "k")).add(k)
            self._h((site, "v")).add(v)

    def _vision_attn(self, names, orig_all):
        from transformers.models.smolvlm import modeling_smolvlm as msv

        def fn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
            site = names[id(module)]
            if self.mode == "calibrate":
                self._record(site, query, key, value, False)
                orig = orig_all.get_interface(module.config._attn_implementation, msv.eager_attention_forward)
                return orig(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)

            def mask_fn(s):
                return s if attention_mask is None else s + attention_mask

            out = self._attn(site, query, key, value, mask_fn, scaling, False).to(value.dtype)
            return out.transpose(1, 2).contiguous(), None
        return fn

    # ---- enter / exit
    def __enter__(self):
        import torch
        from transformers import cache_utils
        from transformers.models.smolvlm import modeling_smolvlm as msv
        vis_names = {}
        for name, mod in self.root.named_modules():
            if isinstance(mod, torch.nn.Linear) and not name.endswith("lm_head"):
                mod.forward = self._linear(name, mod)
                self._undo.append(lambda m=mod: m.__dict__.pop("forward", None))
            if type(mod).__name__ == "SmolVLMVisionAttention":
                vis_names[id(mod)] = name
            if type(mod).__name__ == "SmolVLMWithExpertModel":
                self.vwe = mod
        if self.vwe is not None:      # SmolVLA: attention and KV cache too (a plain module: Linear layers only)
            vwe = self.vwe
            vwe.eager_attention_forward = self._vlm_attn(vwe.eager_attention_forward)
            vwe.forward_attn_layer = self._layer_tracker(vwe.forward_attn_layer)
            vwe.forward_cross_attn_layer = self._layer_tracker(vwe.forward_cross_attn_layer)
            for a in ("eager_attention_forward", "forward_attn_layer", "forward_cross_attn_layer"):
                self._undo.append(lambda a=a: vwe.__dict__.pop(a, None))
            orig_up = cache_utils.DynamicCache.update
            cache_utils.DynamicCache.update = self._cache_update(orig_up)
            self._undo.append(lambda: setattr(cache_utils.DynamicCache, "update", orig_up))
            orig_all = msv.ALL_ATTENTION_FUNCTIONS
            vis_fn = self._vision_attn(vis_names, orig_all)

            class _All:
                def get_interface(self, *a, **k):
                    return vis_fn
            msv.ALL_ATTENTION_FUNCTIONS = _All()
            self._undo.append(lambda: setattr(msv, "ALL_ATTENTION_FUNCTIONS", orig_all))
        return self

    def __exit__(self, *exc):
        for u in reversed(self._undo):
            u()
        self._undo.clear()
        return False


def calibrate_module(module, run) -> Scales:
    """Scales for every Linear (and attention site) of `module`, from the activations seen while `run()` executes."""
    import torch
    sc = Scales()
    for name, mod in module.named_modules():
        if isinstance(mod, torch.nn.Linear) and not name.endswith("lm_head"):
            sc.weight[name] = mod.weight.detach().float().abs().amax(1).clamp_min(1e-12) / 127.0
    inst = _Instrument(module, "calibrate")
    with inst, torch.no_grad():
        run()
    for key, h in inst.hist.items():
        if key[0] == "act":
            sc.act[key[1]] = _scale(h)
        else:
            sc.attn.setdefault(key[0], {})[key[1]] = _scale(h)
    return sc


class QuantSim:
    """Context manager: inside it, `policy` (or any module) runs the int8 emulation of `scheme`."""

    def __init__(self, policy, scales: Scales, scheme: str, fault=None):
        import torch
        root = policy.model if isinstance(getattr(policy, "model", None), torch.nn.Module) else policy
        chunk = getattr(getattr(policy, "config", None), "chunk_size", 50)
        self.inst = _Instrument(root, "quant", scales, scheme, fault, chunk)

    def kv_scale(self, layer: int):
        """[(start, stop, k scale, v scale)] of the int8 KV cache entries of one layer (attn-int8 only)."""
        return self.inst.kv_scale.get(layer, [])

    def __enter__(self):
        self.inst.__enter__()
        return self

    def __exit__(self, *exc):
        return self.inst.__exit__(*exc)


def calibrate(policy, observations, seed: int = 0) -> Scales:
    """Scales from fp32 runs (prefix + the 10 denoising steps, noise seed `seed`) on the calibration observations."""
    import harness as H

    def run():
        for obs in observations:
            H.denoise(policy, H.prefix(policy, obs), H.noise_for(policy, seed))
    return calibrate_module(policy.model, run)


# ---------------------------------------------------------------- gate CLI

def _gate(n_test: int = 20, n_calib: int = 20):
    """Accuracy gate -> results/p4_ideas/accuracy_gate.csv. Every scheme is measured; the chosen one is the first in
    SCHEMES order whose median distance to fp32 is below the median noise floor."""
    import csv
    import harness as H
    policy = H.load_policy()
    test = H.load_observations(n=n_test)
    floors = {int(r["obs_id"]): float(r["floor"]) for r in csv.DictReader((H.RESULTS / "noise_floor.csv").open())}
    calib = H.load_observations(n=n_calib, seed=1, exclude={o["episode"] for o in test})
    assert not {o["episode"] for o in calib} & {o["episode"] for o in test}
    scales = calibrate(policy, calib)
    raw = H.RESULTS / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    save_scales(scales, raw / "scales.pkl")
    ref = {o["obs_id"]: H.executed(H.sample(policy, o, 0).numpy()) for o in test}
    rows = []
    for scheme in SCHEMES:
        with QuantSim(policy, scales, scheme):
            for o in test:
                d = H.action_distance(H.executed(H.sample(policy, o, 0).numpy()), ref[o["obs_id"]])
                rows.append({"scheme": scheme, "obs_id": o["obs_id"], "dist_to_fp32": round(d, 6),
                             "floor": floors[o["obs_id"]], "passes": d < floors[o["obs_id"]]})
                print(rows[-1], flush=True)
    chosen = None
    for scheme in SCHEMES:
        r = [x for x in rows if x["scheme"] == scheme]
        if np.median([x["dist_to_fp32"] for x in r]) < np.median([x["floor"] for x in r]):
            chosen = scheme
            break
    out = H.RESULTS / "accuracy_gate.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        f.write(f"# chosen: {chosen}\n")
    for scheme in SCHEMES:
        r = [x for x in rows if x["scheme"] == scheme]
        print(scheme, "median dist", np.median([x["dist_to_fp32"] for x in r]), "median floor",
              np.median([x["floor"] for x in r]), "passes", sum(x["passes"] for x in r), "/", len(r))
    print("chosen:", chosen)


if __name__ == "__main__":
    if sys.argv[1] == "gate":
        _gate()
