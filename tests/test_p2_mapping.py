"""Array cycles of the dataflows (src/common/mapping.py) and the labels of validate_all.py."""
import importlib.util
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src" / "common"), str(REPO / "src" / "p2_dse"), str(REPO / "src" / "p2_alignment")]
import cost_model as CM  # noqa: E402
import mapping  # noqa: E402


def os_fold(R, C, K):
    """Cycles of one output-stationary fold, PE by PE: the MACs, then the results shifted out one row per cycle."""
    end = 0
    for c in range(C):
        t = -1
        for r in range(R - 1, -1, -1):
            t = max(t + 1, r + c + K + (R - 1 - r))       # last MAC at r + c + K - 1, then R - 1 - r shifts
        end = max(end, t)
    return end + 1


class OutputStationary(unittest.TestCase):
    def test_fold_includes_moving_the_results_out(self):
        for R, C, K in ((8, 8, 20), (64, 64, 768), (32, 32, 5)):
            self.assertEqual(mapping.os_cycles(R, C, K, R, C), os_fold(R, C, K))

    def test_scalesim_form_is_r_cycles_shorter_per_fold(self):
        a = mapping.os_cycles(128, 128, 768, 64, 64)
        b = mapping.os_cycles_scalesim(128, 128, 768, 64, 64)
        self.assertEqual(a - b, 4 * 64)

    def test_streamed_dimension_is_tiled(self):
        """os streams K and is streams N: a tile that cuts them must cost extra folds; ws is not affected."""
        tile = mapping.Tile(256, 256, 192)
        cyc = lambda df, t: CM._array(1024, 768, 768, t, CM.Hardware(64, 64 << 10, 51.2, 1.0, 2, dataflow=df))
        whole_k = mapping.Tile(256, 256, 768)
        self.assertGreater(cyc("os", tile), 1.2 * cyc("os", whole_k))
        self.assertEqual(cyc("ws", tile), cyc("ws", whole_k))
        self.assertGreater(cyc("is", tile), cyc("is", mapping.Tile(256, 768, 192)))


class Labels(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("scipy"), "validate_all.py needs scipy")
    def test_model_of(self):
        import validate_all as VA
        self.assertEqual([VA.model_of(x) for x in ("groot_dit", "pi07_expert", "pi05_expert", "robodual_dit",
                                                   "ticvla_policy", "vision_layer")],
                         ["GR00T", "π0.7", "π0.5", "RoboDual", "TIC-VLA", "SmolVLA"])


if __name__ == "__main__":
    unittest.main()
