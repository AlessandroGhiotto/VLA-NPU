"""Part 3b task 4: stage-level terms (prefetch, on-chip int32, boundary conversion)."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src" / "p3_mem"), str(REPO / "src" / "p3_quant"), str(REPO / "src" / "p2_dse"),
                str(REPO / "src" / "common")]
import cost_model as CM  # noqa: E402
import dse_quant as DQ  # noqa: E402
import hierarchy as HI  # noqa: E402
import kernels as KM  # noqa: E402
import realtime as RT  # noqa: E402
import stages as ST  # noqa: E402

SCHEME = "W8A8 static attn-int8 rescale-vector"
PRM = CM.load_params()
PRM_FILL = CM.load_params(REPO / "configs" / "p3" / "cost_params_fill.json")


def hw_at(n, kb, scheme=SCHEME, policy="heuristic", bw=51.2):
    return CM.Hardware(n, kb << 10, bw, 1.0, DQ.elem_bytes(scheme), policy, {}, False)


class OffMatchesStageCost(unittest.TestCase):
    def test_off_matches_stage_cost(self):
        # rel 1e-12 instead of equality: dse.system_time sums with numpy (pairwise) and divides by f, this sums in order
        hw = hw_at(64, 64)
        for key in RT.MODELS:
            for system in ("S2", "S1"):
                arrs = DQ.kernel_arrays(key, system, 64, 64, SCHEME, "heuristic")
                if len(arrs[5]) == 0:
                    continue
                rows = HI.kernel_rows(key, system, SCHEME, hw, PRM, HI.LEVELS["off"])
                t = sum(r["reps"] * HI.row_cycles(r, hw, PRM) for r in rows) / 1e9
                with self.subTest(model=key, system=system):
                    self.assertAlmostEqual(t, DQ.system_time(arrs, 51.2, 1.0), delta=1e-12 * t)
                    self.assertEqual(len(rows), len(arrs[5]))


class CTile(unittest.TestCase):
    def test_rows_carry_c_tile(self):
        # the fill params have c_tile != 0; level "checked" applies no stage term, so a row costs what kernel_cost does
        self.assertGreater(PRM_FILL.c_tile, 0)
        hw = hw_at(64, 64, policy="min_traffic_any_db")
        for key in ("pi05", "robodual"):
            systems = RT.stage_systems(key)
            for system in ("S1", "S2"):
                ks = [(k, mult) for st, (kk, mult) in ST.stage_kernels_q(key, SCHEME).items()
                      if systems[st] == system for k in kk]
                if not ks:
                    continue
                rows = HI.kernel_rows(key, system, SCHEME, hw, PRM_FILL, HI.LEVELS["checked"])
                self.assertEqual(len(rows), len(ks))
                exp = [CM.kernel_cost(k, hw, PRM_FILL) for k, _ in ks]
                self.assertTrue(any(c["tile_iters"] for c in exp))
                for r, c in zip(rows, exp):
                    with self.subTest(model=key, system=system, idx=r["idx"], kind=r["kind"]):
                        self.assertEqual(r["tile_iters"], c["tile_iters"])
                        self.assertAlmostEqual(HI.row_cycles(r, hw, PRM_FILL), c["cycles"], delta=1e-9 * c["cycles"])
                total = sum(m * c["cycles"] for (_, m), c in zip(ks, exp)) / 1e9
                t = HI.system_time_l2(HI.split_rows(rows, frozenset()), 64, 51.2, 1.0, PRM_FILL)
                self.assertAlmostEqual(t, total, delta=1e-9 * total)


class Prefetch(unittest.TestCase):
    def test_prefetch_never_on_first_kernel(self):
        hw = hw_at(64, 256, policy="min_traffic")
        for key in ("pi05", "smolvla"):
            off = HI.kernel_rows(key, "S1", SCHEME, hw, PRM_FILL, HI.LEVELS["checked"])
            on = HI.kernel_rows(key, "S1", SCHEME, hw, PRM_FILL, replace(HI.LEVELS["checked"], prefetch=True))
            self.assertEqual(len(off), len(on))
            gained = 0
            for a, b in zip(off, on):
                self.assertLessEqual(b["fill_bytes"], a["fill_bytes"])
                if b["first"]:
                    self.assertEqual(a["fill_bytes"], b["fill_bytes"])
                elif b["fill_bytes"] < a["fill_bytes"]:
                    gained += 1
            self.assertGreater(gained, 0)


def gemm_i32(name_in, name_out, M, N, K):
    ops = [KM.Op(0, "mm.default", "gemm", M * N, [(name_in, M * K * 4), ("W0", K * N * 4)], [(name_out, M * N * 4)],
                 {"M": M, "N": N, "K": K})]
    return ops


def vec_op(idx, ins, out, n):
    return KM.Op(idx, "add.Tensor", "elementwise", n, [(b, n * 4) for b in ins], [(out, n * 4)], {})


def synthetic(extra_reader_gemm, M=64, N=64, K=64):
    """GEMM (int32 acc A0) -> vector reading A0 [-> GEMM reading A0 again]."""
    ops = gemm_i32("I0", "A0", M, N, K) + [vec_op(1, ["A0", "I1"], "V0", M * N)]
    if extra_reader_gemm:
        ops.append(KM.Op(2, "mm.default", "gemm", M * N, [("A0", M * N * 4), ("W1", N * N * 4)],
                         [("B1", M * N * 4)], {"M": M, "N": N, "K": K}))
    else:
        ops.append(vec_op(2, ["V0"], "B1", M * N))
    fm = {"I0": "int8", "W0": "int8", "A0": "int32", "I1": "bf16", "V0": "bf16", "W1": "bf16", "B1": "bf16"}
    return KM.group(ops, ("B1",), fm)


class OnchipAcc(unittest.TestCase):
    def test_onchip_acc_requires_single_next_consumer(self):
        hw = hw_at(64, 256)
        self.assertEqual(HI.onchip_candidates(synthetic(False), hw), [0])
        self.assertEqual(HI.onchip_candidates(synthetic(True), hw), [])

    def test_onchip_acc_requires_fit(self):
        # 256 x 256 x 4 B = 256 KB > 32 KB (half of a 64 KB scratchpad); 64 x 64 x 4 B = 16 KB fits
        self.assertEqual(HI.onchip_candidates(synthetic(False, 256, 256), hw_at(64, 1)), [])
        self.assertEqual(HI.onchip_candidates(synthetic(False), hw_at(64, 1)), [0])

    def test_onchip_acc_removes_round_trip(self):
        hw = hw_at(64, 256, policy="min_traffic_any_db")
        ks = ST.stage_kernels_q("pi05", SCHEME)
        stage = [s for s, sy in RT.stage_systems("pi05").items() if "denoise" in s][0]
        before = HI.kernel_rows("pi05", "S1", SCHEME, hw, PRM_FILL, HI.LEVELS["checked"])
        after = HI.kernel_rows("pi05", "S1", SCHEME, hw, PRM_FILL, HI.LEVELS["all"])
        kl, _ = ks[stage]
        chosen = HI.onchip_candidates(kl, hw)
        self.assertGreater(len(chosen), 0)
        dropped = sum(before[i]["by_buffer"][HI._acc_buffer(kl[i])] for i in chosen
                      if before[i]["stage"] == stage)
        b = sum(r["bytes"] for r in before if r["stage"] == stage)
        a = sum(r["bytes"] for r in after if r["stage"] == stage)
        self.assertAlmostEqual(b - a, 2 * dropped, delta=1e-9 * b)
        for i in chosen:
            self.assertEqual(sum(after[i]["by_buffer"].values()), after[i]["bytes"])


def prefetch_case(spad_bytes, onchip):
    """GEMM (int32 acc, 16 KB) -> vector -> GEMM with a 8 KB W tile; spad_bytes of scratchpad on 64 lanes."""
    M = N = K = 64
    ops = gemm_i32("I0", "A0", M, N, K) + [vec_op(1, ["A0", "I1"], "V0", M * N),
           KM.Op(2, "mm.default", "gemm", M * N, [("V0", M * N * 4), ("W1", N * N * 4)], [("B1", M * N * 4)],
                 {"M": M, "N": N, "K": K})]
    fm = {"I0": "int8", "W0": "int8", "A0": "int32", "I1": "bf16", "V0": "bf16", "W1": "bf16", "B1": "bf16"}
    ks = KM.group(ops, ("B1",), fm)
    hw = CM.Hardware(64, spad_bytes // 64, 51.2, 1.0, 2, "heuristic", {}, False)
    rows = [HI._row(k, hw, PRM, "s", i, 1) for i, k in enumerate(ks)]
    off = [r["fill_bytes"] for r in rows]
    HI.apply_stage_terms(ks, rows, hw, replace(HI.LEVELS["checked"], prefetch=True, onchip_acc=onchip))
    return ks, rows, off, hw


class PrefetchResident(unittest.TestCase):
    def test_resident_buffer_alone_refuses_prefetch(self):
        ks, rows, off, hw = prefetch_case(32 << 10, False)
        self.assertLess(rows[2]["fill_bytes"], off[2])                  # prefetched without on-chip int32
        ks, rows, off, hw = prefetch_case(32 << 10, True)
        self.assertEqual(HI.onchip_candidates(ks, hw), [0])
        self.assertEqual(rows[1]["resident"], 64 * 64 * 4)
        self.assertEqual(rows[2]["fill_bytes"], off[2])                 # refused: resident + stream + tile > spad

    def test_previous_footprint_alone_refuses_prefetch(self):
        ks, rows, off, hw = prefetch_case(12 << 10, False)
        self.assertEqual(rows[2]["fill_bytes"], off[2])


class Boundary(unittest.TestCase):
    def test_boundary_none_for_equal_formats(self):
        for s in ("bf16", SCHEME, "W4A16"):
            self.assertIsNone(HI.boundary_kernel("pi05", s, s))
        self.assertIsNone(HI.boundary_kernel("pi05", "bf16", "W4A16"))     # both bf16 interface

    def test_boundary_converts(self):
        k = HI.boundary_kernel("pi05", SCHEME, "bf16")
        self.assertIsNotNone(k)
        n = RT.MODELS["pi05"]["interface_elems"]
        hw = hw_at(64, 64)
        c = CM.kernel_cost(k, hw, PRM)
        self.assertEqual(c["bytes"], n * (1 + 2))
        self.assertEqual(k.elem, 2 * n)
        self.assertEqual(HI.boundary_kernel("pi05", "bf16", SCHEME).elem, 3 * n)
        self.assertEqual(len(HI.boundary_rows("pi05", "bf16", SCHEME, hw, PRM)), 1)


if __name__ == "__main__":
    unittest.main()
