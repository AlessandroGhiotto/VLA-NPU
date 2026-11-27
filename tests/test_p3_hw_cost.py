"""Part 3a: area and energy of the dual-mode PE, rescale unit, dequantizer and wider vector unit."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src" / "p3_quant"), str(REPO / "src" / "p2_dse"), str(REPO / "src" / "common")]
import cost_model as CM  # noqa: E402
import dse  # noqa: E402
import formats as F  # noqa: E402
import hw_cost as H  # noqa: E402
import realtime as R  # noqa: E402
import stages as ST  # noqa: E402

EN = H.EN
ALL = frozenset({"int8"})


class Area(unittest.TestCase):
    def test_matches_dse_area(self):
        for N in dse.ARRAYS:
            for spad in dse.SPAD_KB:
                for bw in dse.BWS:
                    for p in ("fp32", "bf16", "int8"):
                        self.assertAlmostEqual(H.npu_area(N, spad, bw, 1, frozenset({p}), False, False),
                                               dse.area(N, spad, p, bw), places=12)

    def test_dual_pe(self):
        a = H.npu_area(64, 64, 51.2, 1, frozenset({"int8", "bf16"}), False, False)
        b = H.npu_area(64, 64, 51.2, 1, ALL, False, False)
        self.assertAlmostEqual(a - b, 64 * 64 * (EN["pe_mm2"]["int8+bf16"] - EN["pe_mm2"]["int8"]))

    def test_vector_and_units(self):
        base = H.npu_area(64, 64, 51.2, 1, ALL, False, False)
        self.assertAlmostEqual(H.npu_area(64, 64, 51.2, 2, ALL, False, False) - base, 64 * EN["lane_mm2"])
        self.assertAlmostEqual(H.npu_area(64, 64, 51.2, 1, ALL, True, False) - base, 64 * EN["rescale_lane_mm2"])
        self.assertAlmostEqual(H.npu_area(64, 64, 51.2, 1, ALL, False, True) - base, 64 * EN["dequant_lane_mm2"])


class Energy(unittest.TestCase):
    def test_uniform_equals_dse(self):
        for scheme, prec in (("fp32", "fp32"), ("bf16", "bf16"), ("int8 (part 2)", "int8")):
            for key, system in (("smolvla", "S1"), ("pi05", "S2")):
                for f in (0.75, 1.0):
                    arrs = dse.kernel_arrays(key, system, 64, 64, prec, "min_traffic")
                    ref = dse.system_energy(arrs, prec, f)
                    hw = CM.Hardware(64, 64 << 10, 1.0, 1.0, F.FORMAT_BYTES[prec], "min_traffic", {}, False)
                    kr = [(k, mult) for st, (ks, mult) in ST.stage_kernels_q(key, scheme).items()
                          if R.stage_systems(key)[st] == system for k in ks]
                    got = H.system_energy_q(kr, F.SCHEMES[scheme], 64, f, hw)
                    with self.subTest(scheme=scheme, key=key, f=f):
                        self.assertAlmostEqual(got / ref, 1.0, places=9)

    def test_w8a8_runs_and_dequantizer(self):
        hw = CM.Hardware(64, 64 << 10, 1.0, 1.0, 2, "min_traffic", {}, False)
        for name in ("W8A8 static attn-int8 rescale-array", "W4A16"):
            s = F.SCHEMES[name]
            kr = [(k, m) for ks, m in ST.stage_kernels_q("smolvla", name).values() for k in ks]
            e = H.system_energy_q(kr, s, 64, 1.0, hw)
            self.assertGreater(e, 0)
        self.assertTrue(any(H._dequant_ops(k, hw) > 0 for k, _ in kr))


if __name__ == "__main__":
    unittest.main()
