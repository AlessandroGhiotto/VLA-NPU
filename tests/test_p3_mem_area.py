"""Part 3b task 10: chip area with shared PHY and L2, L2 energy, optional exact workload options."""
import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src" / "p3_mem"), str(REPO / "src" / "p3_quant"), str(REPO / "src" / "p2_dse"),
                str(REPO / "src" / "common")]
import cost_model as CM  # noqa: E402
import dse_quant as DQ  # noqa: E402
import hierarchy as HI  # noqa: E402
import hw_cost as HC  # noqa: E402
import stages as ST  # noqa: E402
from dse_mem import MEM_SCHEMES as DM_SCHEMES  # noqa: E402

SCHEME = "W8A8 static attn-int8 rescale-vector"
ENG = (64, 64 * 64, 1, ("int8", "bf16"), True, False)    # N, spad_kb, vec_mult, mac formats, rescale, dequantizer


def weight_bytes(stg, stage, eb=2):
    """Compulsory bytes of the distinct W buffers read in `stage` (bf16 kernels)."""
    seen = {}
    for k in stg[stage][0]:
        for n, b in k.reads.items():
            if n[0] == "W":
                seen[n] = b / 4 * eb
    return sum(seen.values())


class ChipArea(unittest.TestCase):
    def test_chip_area_one_engine_equals_npu_area(self):
        for bw in (12.8, 51.2):
            self.assertEqual(HC.chip_area([ENG], bw, 0), HC.npu_area(ENG[0], ENG[1], bw, *ENG[2:]))

    def test_two_engines_one_phy(self):
        bw = 51.2
        two = HC.chip_area([ENG, ENG], bw, 0)
        one = HC.chip_area([ENG], bw, 0)
        phy = bw / 12.8 * HC.EN["dram_phy_mm2_per_12_8_gbs"]
        self.assertAlmostEqual(two - one, HC.npu_area(ENG[0], ENG[1], 0, *ENG[2:]), places=9)
        self.assertAlmostEqual(2 * HC.npu_area(ENG[0], ENG[1], bw, *ENG[2:]) - two, phy, places=9)

    def test_l2_area_and_energy(self):
        d = HC.chip_area([ENG], 51.2, 4) - HC.chip_area([ENG], 51.2, 0)
        self.assertAlmostEqual(d, 4 * 0.45, places=9)
        self.assertEqual(HC.EN["l2_pj_per_byte"], 3.0)
        self.assertAlmostEqual(HC.l2_energy_j(1e6), 3.0e-6, places=12)
        self.assertIn("Horowitz", json.loads((REPO / "configs/p2/energy.json").read_text())["_doc"])


class Options(unittest.TestCase):
    def test_adarms_option_cuts_weight_bytes(self):
        base = ST.stage_kernels_q("pi05", "bf16")
        new = HI.apply_options("pi05", base, ("pi05_adarms_table",))
        b, n = weight_bytes(base, "denoise"), weight_bytes(new, "denoise")
        self.assertTrue(0.20 < 1 - n / b < 0.30, 1 - n / b)
        self.assertEqual(sum(1 for k in base["denoise"][0] if k.kind == "gemm") -
                         sum(1 for k in new["denoise"][0] if k.kind == "gemm"), 37 + 2)   # 37 modulations + 2 time MLP
        self.assertIsNot(base, new)

    def test_options_default_unchanged(self):
        hw = CM.Hardware(64, 64 << 10, 51.2, 1.0, DQ.elem_bytes(SCHEME), "heuristic", {}, False)
        prm = CM.load_params()
        for key in ("pi05", "groot"):
            a = HI.kernel_rows(key, "S1", SCHEME, hw, prm, HI.Memory())
            b = HI.kernel_rows(key, "S1", SCHEME, hw, prm, HI.Memory(), options=())
            self.assertEqual(a, b)

    def test_groot_kv_once(self):
        base = ST.stage_kernels_q("groot", "bf16")
        new = HI.apply_options("groot", base, ("groot_kv_once",))
        self.assertEqual(new["denoise@kv"][1], 1)
        self.assertEqual(new["denoise"][1], base["denoise"][1])
        self.assertEqual(len(new["denoise@kv"][0]), 32)     # 16 cross-attention layers x (K, V)
        self.assertEqual(len(new["denoise"][0]) + 32, len(base["denoise"][0]))
        hw = CM.Hardware(64, 64 << 10, 51.2, 1.0, 2, "heuristic", {}, False)
        prm = CM.load_params()
        t = lambda o: sum(r["reps"] * r["bytes"] for r in HI.kernel_rows("groot", "S1", "bf16", hw, prm,
                                                                          HI.Memory(), options=o))
        self.assertLess(t(("groot_kv_once",)), t(()))

    def test_pi05_table_every_scheme(self):
        """The 37 modulation Linears become table reads for every scheme."""
        for sch in DM_SCHEMES:
            with self.subTest(scheme=sch):
                base = ST.stage_kernels_q("pi05", sch)
                new = HI.apply_options("pi05", base, ("pi05_adarms_table",))
                mod = lambda stg: sum(k.kind == "gemm" and k.dims["N"] == 3 * k.dims["K"] for k in stg["denoise"][0])
                self.assertEqual((mod(base), mod(new)), (37, 0))
                n = sum(k.kind == "gemm" for k in base["denoise"][0]) - sum(k.kind == "gemm" for k in new["denoise"][0])
                self.assertIn(n, (37, 39))

    def test_groot_kv_once_every_scheme(self):
        """The 32 K / V projections move out of the step for every scheme, also when the input arrives in bf16 and is
        quantized inside the stage; no kernel is lost, and the per-step noise input (I0) stays."""
        for s in DM_SCHEMES:
            with self.subTest(scheme=s):
                base = ST.stage_kernels_q("groot", s)
                new = HI.apply_options("groot", base, ("groot_kv_once",))
                kv, rest = new["denoise@kv"][0], new["denoise"][0]
                self.assertEqual(sum(k.kind == "gemm" for k in kv), 32)
                self.assertEqual(len(kv) + len(rest), len(base["denoise"][0]))
                self.assertFalse(any(n.startswith("I0") for k in kv for n in k.reads))

    def test_groot_kv_items_only_with_option(self):
        off = HI.l2_items("groot", "bf16", "bf16")
        on = HI.l2_items("groot", "bf16", "bf16", options=("groot_kv_once",))
        self.assertFalse(any("@kv" in i["name"] for i in off))
        kv = [i for i in on if i.get("per_chunk_kv")]
        self.assertEqual(len(kv), 32)
        self.assertTrue(all(i["saved_per_s"] > 0 and len(i["keys"]) == 2 for i in kv))


if __name__ == "__main__":
    unittest.main()
