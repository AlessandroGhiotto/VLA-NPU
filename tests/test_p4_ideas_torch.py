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
    HAVE_TORCH = (ROOT / "smolvla_base" / "model.safetensors").exists()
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


if __name__ == "__main__":
    unittest.main()
