"""Part 3b: exposed fill, single-buffered operands and per-buffer bytes in the cost model.

tests/data/p3b_ref_kernels.json holds per-kernel cycles and bytes of the part-3a cost model, dumped by
tests/data/gen_p3b_ref_kernels.py from cost_model.py before the part-3b change (commit 6331758)."""
import json
import math
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src" / "p3_quant"), str(REPO / "src" / "p2_dse"), str(REPO / "src" / "common")]
import cost_model as CM  # noqa: E402
import dse_quant as DQ  # noqa: E402
import kernels as KM  # noqa: E402
import mapping  # noqa: E402
import stages as ST  # noqa: E402

REF = json.loads((REPO / "tests" / "data" / "p3b_ref_kernels.json").read_text())
PRM = CM.load_params()
SCHEMES = ("W8A8 static attn-int8 rescale-vector", "bf16")


def gemm_kernel(M, N, K):
    ops = [KM.Op(0, "mm.default", "gemm", M * N, [("I0", M * K * 4), ("W0", K * N * 4)], [("B0", M * N * 4)],
                 {"M": M, "N": N, "K": K})]
    return KM.group(ops, ("B0",))[0]


class OffReproduces3a(unittest.TestCase):
    def test_off_reproduces_3a(self):
        self.assertFalse(PRM.fill)
        for m in ("pi05", "robodual"):
            for s in SCHEMES:
                stg = ST.stage_kernels_q(m, s)
                for n, kb in ((64, 64), (32, 256)):
                    for pol in ("heuristic", "min_traffic"):
                        hw = CM.Hardware(n, kb << 10, 51.2, 1.0, DQ.elem_bytes(s), pol, {}, False)
                        for st, (ks, _) in stg.items():
                            ref = REF[f"{m}|{s}|{n}x{kb}|{pol}|{st}"]
                            self.assertEqual(len(ref), len(ks))
                            costs = [CM.kernel_cost(k, hw, PRM) for k in ks]
                            with self.subTest(model=m, scheme=s, hw=(n, kb), policy=pol, stage=st):
                                self.assertEqual([[c["cycles"], c["bytes"]] for c in costs], ref)
                                self.assertTrue(all(c["nodb_bytes"] == 0 for c in costs))
                                sc = CM.stage_cost(ks, hw, PRM)
                                cyc = byt = 0.0     # sequential, as stage_cost (sum() is compensated)
                                for r in ref:
                                    cyc += r[0]
                                    byt += r[1]
                                self.assertEqual((sc["cycles"], sc["bytes"]), (cyc, byt))


class ByBuffer(unittest.TestCase):
    def test_by_buffer_sums_to_bytes(self):
        for m in ("pi05", "robodual"):
            for s in SCHEMES:
                for pol in ("min_traffic", "min_traffic_any_db"):
                    hw = CM.Hardware(64, 64 << 10, 51.2, 1.0, DQ.elem_bytes(s), pol, {}, False)
                    for st, (ks, _) in ST.stage_kernels_q(m, s).items():
                        for i, k in enumerate(ks):
                            c = CM.kernel_cost(k, hw, PRM)
                            with self.subTest(model=m, scheme=s, policy=pol, stage=st, kernel=i, kind=k.kind):
                                self.assertAlmostEqual(sum(c["by_buffer"].values()), c["bytes"],
                                                       delta=1e-9 * max(c["bytes"], 1))
                                self.assertLessEqual(c["nodb_bytes"], c["bytes"])

    def test_gemm_roles(self):
        M, N, K = 50, 1024, 4096
        hw = CM.Hardware(64, 64 << 10, 51.2, 1.0, 4, "min_traffic", {}, False)
        c = CM.kernel_cost(gemm_kernel(M, N, K), hw, PRM)
        t = mapping.min_traffic_tile(M, N, K, 64, 64 << 10, 4)
        self.assertEqual(c["by_buffer"], {"I0": 4 * M * K * math.ceil(N / t.n),
                                          "W0": 4 * K * N * math.ceil(M / t.m), "B0": 4 * M * N})


class ForcedTilesWithDse(unittest.TestCase):
    def test_forced_tile_bytes_match_by_buffer_after_dse_import(self):
        """dse.py replaces CM.gemm_cost by a cached version; it must still honour a forced tile (hw.tiles)."""
        import dse  # noqa: F401  (monkeypatches CM.gemm_cost)
        M, N, K = 50, 4096, 1024
        forced = {f"{M}_{N}_{K}": {"TILE_M": 64, "TILE_N": 256, "TILE_K": 512}}
        hw = CM.Hardware(64, 64 << 10, 51.2, 1.0, 4, "min_traffic", forced, False)
        c = CM.kernel_cost(gemm_kernel(M, N, K), hw, PRM)
        self.assertAlmostEqual(c["bytes"], sum(c["by_buffer"].values()), delta=1e-6 * c["bytes"])


class Fill(unittest.TestCase):
    def test_fill_adds_first_tile_time(self):
        M, N, K = 50, 1024, 4096
        forced = {f"{M}_{N}_{K}": {"TILE_M": 64, "TILE_N": 256, "TILE_K": 512}}
        hw = CM.Hardware(64, 64 << 10, 51.2, 1.0, 4, "min_traffic", forced, False)
        k = gemm_kernel(M, N, K)
        base = CM.Params(eta=0.5, lat=100.0)
        on = CM.Params(eta=0.5, lat=100.0, fill=True)
        a, b = CM.kernel_cost(k, hw, base), CM.kernel_cost(k, hw, on)
        # first X tile 50 x 512, first W tile 512 x 256, last Y tile 50 x 256 (M clipped from the 64-row tile), fp32
        expect = 50 * 512 * 4 + 512 * 256 * 4 + 50 * 256 * 4
        self.assertEqual(expect, 677888)
        self.assertEqual(a["fill_bytes"], expect)
        self.assertEqual(b["fill_bytes"], expect)
        self.assertEqual(b["bytes"], a["bytes"])
        # memory-bound here: the fill is part of the stream, so exposing it moves it out of the max and adds nothing
        # (MAESTRO: first iteration additive, steady state max over the rest; before 2026-11-29 it was counted twice)
        bw = 0.5 * 51.2
        self.assertGreater(a["bytes"] / bw, a["compute"] + expect / bw)
        self.assertAlmostEqual(b["cycles"], a["cycles"], places=6)

    def test_fill_exposed_when_compute_bound(self):
        M, N, K = 50, 1024, 4096
        forced = {f"{M}_{N}_{K}": {"TILE_M": 64, "TILE_N": 256, "TILE_K": 512}}
        hw = CM.Hardware(64, 64 << 10, 51200.0, 1.0, 4, "min_traffic", forced, False)    # DRAM 1000x faster
        k = gemm_kernel(M, N, K)
        a = CM.kernel_cost(k, hw, CM.Params(eta=0.5, lat=100.0))
        b = CM.kernel_cost(k, hw, CM.Params(eta=0.5, lat=100.0, fill=True))
        bw = 0.5 * 51200.0
        self.assertGreater(a["compute"], a["bytes"] / bw)
        self.assertAlmostEqual(b["cycles"] - a["cycles"], 677888 / bw, places=6)

    def test_fill_plus_nodb_within_bytes_on_real_stages(self):
        hw = CM.Hardware(64, 64 << 10, 51.2, 1.0, 2, "min_traffic_any_db", {}, False)
        prm = CM.Params(fill=True)
        n = 0
        for key in ("smolvla", "pi05"):
            for st, (ks, _) in ST.stage_kernels_q(key, "bf16").items():
                for k in ks:
                    c = CM.kernel_cost(k, hw, prm)
                    n += 1
                    self.assertLessEqual(c["fill_bytes"] + c["nodb_bytes"], c["bytes"] * (1 + 1e-9) + 1e-6,
                                         (key, st, k.kind, k.dims))
        self.assertGreater(n, 50)

    def test_c_tile_per_tile_iteration(self):
        M, N, K = 50, 1024, 4096
        forced = {f"{M}_{N}_{K}": {"TILE_M": 64, "TILE_N": 256, "TILE_K": 512}}
        hw = CM.Hardware(64, 64 << 10, 51.2, 1.0, 4, "min_traffic", forced, False)
        k = gemm_kernel(M, N, K)
        base = CM.Params(eta=0.5, lat=100.0)
        on = CM.Params(eta=0.5, lat=100.0, c_tile=300.0)
        a, b = CM.kernel_cost(k, hw, base), CM.kernel_cost(k, hw, on)
        iters = 1 * 4 * 8                                  # ceil(50/64) * ceil(1024/256) * ceil(4096/512)
        self.assertEqual(a["tile_iters"], iters)
        self.assertAlmostEqual(b["cycles"] - a["cycles"], 300.0 * iters, places=6)
        self.assertEqual(b["bytes"], a["bytes"])
        self.assertEqual(CM.Params().c_tile, 0.0)
        # a bmm multiplies by its batch; vector kernels and flash attention get none
        ks, _ = ST.stage_kernels_q("pi05", "bf16")["vision"]
        hw2 = CM.Hardware(64, 64 << 10, 51.2, 1.0, 4, "min_traffic", {}, False)
        for kk in ks:
            if kk.kind in ("vector", "copy", "attention"):
                self.assertEqual(CM.kernel_cost(kk, hw2, on)["cycles"], CM.kernel_cost(kk, hw2, base)["cycles"])

    def test_vector_fill_zero_and_attention_fill(self):
        hw = CM.Hardware(64, 64 << 10, 51.2, 1.0, 4, "min_traffic", {}, False)
        ks, _ = ST.stage_kernels_q("pi05", "bf16")["vision"]
        att = [k for k in ks if k.kind == "attention"]
        vec = [k for k in ks if k.kind in ("vector", "copy")]
        self.assertTrue(att and vec)
        self.assertTrue(all(CM.kernel_cost(k, hw, PRM)["fill_bytes"] == 0 for k in vec))
        k = att[0]
        d = k.dims
        eb = CM.FORMAT_BYTES["bf16"]
        hw2 = CM.Hardware(64, 64 << 10, 51.2, 1.0, eb, "min_traffic", {}, False)
        exp = eb * d["E"] * (2 * min(64, d["L"]) + 2 * min(64, d["S"]))
        self.assertEqual(CM.kernel_cost(k, hw2, PRM)["fill_bytes"], exp)


class NoDb(unittest.TestCase):
    def test_nodb_exposed(self):
        M, N, K = 968, 2048, 2048
        hw = CM.Hardware(64, 64 << 10, 51.2, 1.0, 4, "min_traffic_any_db", {}, False)
        k = gemm_kernel(M, N, K)
        prm = CM.Params(eta=0.8, lat=50.0)
        c = CM.kernel_cost(k, hw, prm)
        t, db = mapping.min_traffic_any_db(M, N, K, 64, 64 << 10, 4)
        self.assertFalse(all(db))
        nodb = mapping.nodb_bytes(M, N, K, t, db, (4, 4, 4))
        self.assertGreater(nodb, 0)
        self.assertEqual(c["nodb_bytes"], nodb)
        bw = 0.8 * 51.2
        compute = CM._array(M, N, K, t, hw)
        self.assertEqual(c["compute"], compute)
        self.assertAlmostEqual(c["cycles"], max(compute, (c["bytes"] - nodb) / bw) + nodb / bw + 50.0, places=6)
        # not overlapped: never faster than the same bytes fully overlapped
        self.assertGreaterEqual(c["cycles"], max(compute, c["bytes"] / bw) + 50.0 - 1e-9)

    def test_default_policies_have_no_nodb(self):
        k = gemm_kernel(968, 2048, 2048)
        for pol in ("heuristic", "min_traffic"):
            hw = CM.Hardware(64, 64 << 10, 51.2, 1.0, 4, pol, {}, False)
            self.assertEqual(CM.kernel_cost(k, hw, PRM)["nodb_bytes"], 0)

    def test_fmts_nodb_uses_formats(self):
        s = "W8A8 static attn-int8 rescale-vector"
        hw = CM.Hardware(64, 8 << 10, 51.2, 1.0, 2, "min_traffic_any_db", {}, False)
        seen = 0
        for st, (ks, _) in ST.stage_kernels_q("pi05", s).items():
            for k in ks:
                if k.kind in ("gemm", "bmm") and k.dims["M"] * k.dims["N"] > 1e6:
                    c = CM.kernel_cost(k, hw, PRM)
                    seen += c["nodb_bytes"] > 0
                    self.assertLessEqual(c["nodb_bytes"], c["bytes"])
        self.assertGreater(seen, 0)


if __name__ == "__main__":
    unittest.main()
