"""Part 4 Track B: tests that need torch and lerobot (SmolVLA on CPU). Run with
    external/venv-p4/bin/python -m unittest discover -s tests -p "test_p4_ideas_torch.py" -v
(`-m unittest tests.test_p4_ideas_torch` does not work there: a package in the venv is also named `tests`.)
Skipped when torch or lerobot is not importable (e.g. under the host python3)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src" / "p4_ideas", ROOT / "src" / "common", ROOT / "src" / "p4_rtl"):
    sys.path.insert(0, str(p))

try:
    import torch  # noqa: F401
    import lerobot  # noqa: F401
    HAVE_TORCH = (ROOT / "external" / "smolvla_base" / "model.safetensors").exists()
except ImportError:
    HAVE_TORCH = False

_CACHE = {}


def policy_and_obs():
    """Load SmolVLA and the first test observation once per test run."""
    if not _CACHE:
        import harness as H
        _CACHE["policy"] = H.load_policy()
        _CACHE["obs"] = H.load_observations(H.DEFAULT_REPO, n=1, seed=0, episodes=1)
    return _CACHE["policy"], _CACHE["obs"]


@unittest.skipUnless(HAVE_TORCH, "needs torch, lerobot and smolvla_base")
class TestHarnessTorch(unittest.TestCase):
    def test_split_matches_sample_actions(self):
        """prefix + denoise with a fixed noise equals lerobot's own sample_actions with the same noise."""
        import torch
        import harness as H
        policy, obs = policy_and_obs()
        noise = H.noise_for(policy, seed=3)
        ours = H.denoise(policy, H.prefix(policy, obs[0]), noise)
        ref = H.reference_chunk(policy, obs[0], noise)
        self.assertEqual(tuple(ours.shape), (50, 6))
        self.assertTrue(torch.allclose(ours, ref, atol=1e-5), f"max diff {(ours - ref).abs().max().item()}")


    def test_state_and_action_normalized(self):
        """Final review #1: smolvla_base stores normalizer stats only under robot-specific names, so the harness
        passes the dataset's stats (as lerobot's fine-tuning does): the state reaching the model is
        (raw - mean) / std, and the postprocessor maps a zero action to the dataset's action mean."""
        import torch
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
        import harness as H
        policy, obs = policy_and_obs()
        st = LeRobotDatasetMetadata(H.DEFAULT_REPO).stats
        mean, std = (torch.as_tensor(st["observation.state"][k], dtype=torch.float32) for k in ("mean", "std"))
        raw = obs[0]["observation.state"].float()
        got = H._batch(policy, obs[0])["observation.state"].reshape(-1).float()
        self.assertTrue(torch.allclose(got, (raw - mean) / (std + 1e-8), atol=1e-4), f"{got} vs raw {raw}")
        amean = torch.as_tensor(st["action"]["mean"], dtype=torch.float32)
        out = policy.post(torch.zeros(1, 6)).reshape(-1).float()
        self.assertTrue(torch.allclose(out, amean, atol=1e-3), f"{out} vs {amean}")


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class TestQuantTorch(unittest.TestCase):
    def test_quantsim_close_to_fp32_linear(self):
        """One random Linear inside a module, calibrated on random inputs: the int8 emulation is within 2% relative
        RMS of fp32, and the exact int32 path matches the NumPy core."""
        import numpy as np
        import torch
        import quant as Q
        torch.manual_seed(0)
        net = torch.nn.Sequential(torch.nn.Linear(256, 128))
        xs = [torch.randn(32, 256) for _ in range(4)]
        scales = Q.calibrate_module(net, lambda: [net(x) for x in xs])
        x = torch.randn(32, 256)
        ref = net(x)
        with Q.QuantSim(net, scales, "W8A8 static attn-bf16"):
            out = net(x)
        rel = ((out - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        self.assertLess(rel, 0.02)
        self.assertFalse(torch.equal(out, ref))
        xq = Q.quantize(x, scales.act["0"]).to(torch.int8).numpy()
        wq = Q.quantize_weight(net[0].weight, scales.weight["0"]).to(torch.int8).numpy()
        acc = Q.int8_matmul(torch.from_numpy(xq), torch.from_numpy(wq))
        self.assertTrue(np.array_equal(acc.numpy(), Q.int8_gemm_wrap(xq, wq)))

    def test_int8_matmul_exact_long_k(self):
        """K = 4096 with x = -128, w = -127 (|acc| = 4096 * 16256 > 2^24): the sliced float32 matmul stays exact."""
        import torch
        import quant as Q
        x = torch.full((3, 4096), -128, dtype=torch.int8)
        w = torch.full((2, 4096), -127, dtype=torch.int8)
        self.assertTrue((Q.int8_matmul(x, w) == 4096 * 16256).all())
        x[0, 0] = 1
        self.assertEqual(int(Q.int8_matmul(x, w)[0, 0]), 4095 * 16256 - 127)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class TestFaultCampaignTorch(unittest.TestCase):
    def test_replay_equals_clean(self):
        """Replaying the clean velocities for steps < j and computing steps >= j gives the clean chunk exactly."""
        import harness as H
        import torch
        policy, obs = policy_and_obs()
        cache = H.prefix(policy, obs[0])
        vs = []
        clean = H.denoise(policy, cache, H.noise_for(policy, 0), record=vs)
        self.assertEqual(len(vs), 10)
        again = H.denoise(policy, cache, H.noise_for(policy, 0), replay=vs, start=6)
        self.assertTrue(torch.equal(clean, again))

    def test_nonfinite_is_critical(self):
        """Review Focus 1: a hook that writes Inf into an expert accumulator gives cls == "critical",
        nonfinite == True, and no exception."""
        import fault_campaign as FC
        import faults as F
        policy, obs = policy_and_obs()
        ctx = FC.Context.build(policy, obs[:1], floors={obs[0]["obs_id"]: 0.6}, scheme="W8A8 dynamic attn-bf16")
        try:
            st = ctx.prepare(obs[0])
            name = "vlm_with_expert.lm_expert.layers.0.mlp.down_proj"
            spec = F.FaultSpec("acc", "expert_3", "transient", name, (0, 0), 0, 3, 0)
            rec = ctx.inject(st, spec, value=float("inf"))
            self.assertEqual(rec["cls"], "critical")
            self.assertTrue(rec["nonfinite"])
            self.assertEqual(rec["hits"], 1)
            again = ctx.inject(st, F.FaultSpec("acc", "expert_3", "transient", name, (0, 0), 0, 3, 0))
            self.assertFalse(again["nonfinite"])          # the next injection starts from the clean state
        finally:
            ctx.close()

    def test_kv_flip_does_not_leak(self):
        """A KV-cache flip (transient and persistent) leaves the observation's cached prefix exactly as before: the
        denoising steps rebuild the cache tensors (cat, then crop), so the restore must write into the current
        tensors, not the ones seen at flip time."""
        import fault_campaign as FC
        import faults as F
        import torch
        policy, obs = policy_and_obs()
        ctx = FC.Context.build(policy, obs[:1], floors={obs[0]["obs_id"]: 0.6}, scheme="W8A8 dynamic attn-bf16")
        try:
            st = ctx.prepare(obs[0])
            layers = st.cache.past_key_values.layers
            snap = [(lay.keys.clone(), lay.values.clone()) for lay in layers]
            # layer 8: self-attention (appends the suffix K/V with torch.cat, then crops); layer 5: cross-attention
            for layer in ("kv.8.k", "kv.5.k"):
                for mode in ("transient", "persistent"):
                    spec = F.FaultSpec("kv", "expert_3", mode, layer, (0, 1, 10, 3), 14, 3, 0)
                    rec = ctx.inject(st, spec)
                    self.assertGreater(rec["dist"] or float("inf"), 0.0)      # the flip changed the actions
                    for (k0, v0), lay in zip(snap, layers):
                        self.assertTrue(torch.equal(lay.keys, k0) and torch.equal(lay.values, v0), (layer, mode))
        finally:
            ctx.close()


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE_TORCH, "needs torch, lerobot and smolvla_base")
class TestReuseTorch(unittest.TestCase):
    def _masks(self, value):
        import numpy as np
        import reuse_run as R
        return {cam: np.full((8, 8), value) for cam in R.CAMERAS}

    def test_reuse_all_dynamic_equals_full(self):
        """No static token: the reused chunk is exactly the full run on the current observation."""
        import torch
        import harness as H
        import reuse_run as R
        policy, _ = policy_and_obs()
        pair = R.load_pairs(gap_s=0.5, n_pairs=1, seed=0)[0]
        ours = R.reuse_chunk(policy, pair["prev"], pair["cur"], self._masks(False), seed=1)
        full = H.sample(policy, pair["cur"], seed=1)
        self.assertTrue(torch.equal(ours, full), f"max diff {(ours - full).abs().max().item()}")

    def test_reuse_all_static_same_frame(self):
        """Same frame twice and every token static: equal to the full run."""
        import torch
        import harness as H
        import reuse_run as R
        policy, obs = policy_and_obs()
        ours = R.reuse_chunk(policy, obs[0], obs[0], self._masks(True), seed=2)
        full = H.sample(policy, obs[0], seed=2)
        self.assertTrue(torch.allclose(ours, full, atol=1e-6), f"max diff {(ours - full).abs().max().item()}")

    def test_static_positions(self):
        """Static token (i, j) of camera c sits at prefix position c * (64 + 2 s) + s + 8 i + j, s = special tokens."""
        import numpy as np
        import reuse_run as R
        policy, _ = policy_and_obs()
        s = 1 if policy.model.add_image_special_tokens else 0
        m = {cam: np.zeros((8, 8), dtype=bool) for cam in R.CAMERAS}
        m[R.CAMERAS[1]][2, 3] = True
        self.assertEqual(R.static_positions(policy, m).tolist(), [(64 + 2 * s) + s + 8 * 2 + 3])


@unittest.skipUnless(HAVE_TORCH, "needs torch, lerobot and smolvla_base")
class TestReuseFractions(unittest.TestCase):
    def test_pair_fraction_same_frame(self):
        """prev = cur: every valid token of both cameras is static, in every layout."""
        import reuse_run as R
        import static_patches as SP
        _, obs = policy_and_obs()
        p = {"prev": obs[0], "cur": obs[0]}
        for name in SP.LAYOUTS:
            n_st, n_va = R.pair_fraction(p, SP.LAYOUTS[name], 2)
            self.assertGreater(n_va, 0)
            self.assertEqual(n_st, n_va, name)
