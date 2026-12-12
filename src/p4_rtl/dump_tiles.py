"""Dump the input and weight of four SmolVLA Linear layers during one inference on the first observation (part 4
Track A, Task 9). Run with external/venv-p4/bin/python; writes hw/stim/smolvla_<layer>.npz with `x` (M, K) and `w`
(K, Nout) in GEMM layout (Y = X @ W), both float32.

Layers (names under policy.model):
  vision_fc1      vlm_with_expert.vlm.model.vision_model.encoder.layers.6.mlp.fc1    (first image, 1024 tokens)
  vlm_q_proj      vlm_with_expert.vlm.model.text_model.layers.8.self_attn.q_proj     (the prefix)
  expert_q_proj   vlm_with_expert.lm_expert.layers.8.self_attn.q_proj                (denoising step 1, 50 tokens)
  expert_down     vlm_with_expert.lm_expert.layers.8.mlp.down_proj                   (denoising step 1)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "p4_ideas"))
import harness as H  # noqa: E402

LAYERS = {
    "vision_fc1": "vlm_with_expert.vlm.model.vision_model.encoder.layers.6.mlp.fc1",
    "vlm_q_proj": "vlm_with_expert.vlm.model.text_model.layers.8.self_attn.q_proj",
    "expert_q_proj": "vlm_with_expert.lm_expert.layers.8.self_attn.q_proj",
    "expert_down": "vlm_with_expert.lm_expert.layers.8.mlp.down_proj",
}


def main():
    policy = H.load_policy()
    obs = H.load_observations(n=1, episodes=1)[0]
    mods = dict(policy.model.named_modules())
    got = {}
    hooks = []
    for short, name in LAYERS.items():
        def hook(mod, inp, out, short=short):
            if short not in got:
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1]).numpy()
                got[short] = (x, mod.weight.detach().float().numpy().T.copy())
        hooks.append(mods[name].register_forward_hook(hook))
    H.sample(policy, obs, 0)
    for h in hooks:
        h.remove()
    out = ROOT / "hw" / "stim"
    out.mkdir(parents=True, exist_ok=True)
    for short, (x, w) in got.items():
        np.savez(out / f"smolvla_{short}.npz", x=x, w=w)
        print(short, "x", x.shape, "w", w.shape, "std x", round(float(x.std()), 4), "std w", round(float(w.std()), 5))


if __name__ == "__main__":
    main()
