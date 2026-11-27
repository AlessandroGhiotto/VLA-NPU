"""Part 3a: per-buffer formats in kernel grouping, GEMM mapping and the cost model (src/p3_quant/stages.py).

tests/data/p3_baseline.json was written with the part-2 code before these changes: stage cycles and bytes of every
model on Hardware(64, 65536, 51.2, 1.0, eb, "min_traffic") for eb in 4, 2, 1, with configs/p2/cost_params.json, and
(`_mapping`) the old mapping results on 20 random shapes."""
import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src" / "p3_quant"), str(REPO / "src" / "p2_dse"), str(REPO / "src" / "common")]
import cost_model as CM  # noqa: E402
import formats as F  # noqa: E402
import mapping  # noqa: E402
import realtime as R  # noqa: E402
import stages as ST  # noqa: E402

BASE = json.loads((REPO / "tests" / "data" / "p3_baseline.json").read_text())
PRM = CM.load_params(REPO / "configs" / "p2" / "cost_params.json")


def hw(eb, **kw):
    return CM.Hardware(64, 65536, 51.2, 1.0, eb, "min_traffic", **kw)


class BaselineRegression(unittest.TestCase):
    def test_uniform_schemes_reproduce_part2(self):
        for scheme in ("fp32", "bf16", "int8 (part 2)"):
            eb = F.FORMAT_BYTES[F.SCHEMES[scheme].uniform]
            for key in R.MODELS:
                for st, (ks, _) in ST.stage_kernels_q(key, scheme).items():
                    with self.subTest(scheme=scheme, model=key, stage=st):
                        c = CM.stage_cost(ks, hw(eb), PRM)
                        ref = BASE[key][st][str(eb)]
                        self.assertEqual(c["cycles"], ref["cycles"])
                        self.assertEqual(c["bytes"], ref["bytes"])

    def test_formats_set_on_kernels(self):
        ks, _ = ST.stage_kernels_q("pi05", "bf16")["denoise"]
        self.assertTrue(all(k.fmts for k in ks))


class Mapping(unittest.TestCase):
    def test_op_bytes_none_equals_old(self):
        for r in BASE["_mapping"]:
            M, N, K, lanes, spl, eb = r["args"]
            with self.subTest(args=r["args"]):
                c = mapping.candidates(M, N, K, lanes, spl, eb, op_bytes=None)
                self.assertEqual([[u, [t.m, t.n, t.k]] for u, t in c], r["candidates"])
                h = mapping.heuristic_tile(M, N, K, lanes, spl, eb, op_bytes=None)
                t = mapping.min_traffic_tile(M, N, K, lanes, spl, eb, op_bytes=None, out_bytes=None)
                self.assertEqual([h.m, h.n, h.k], r["heuristic"])
                self.assertEqual([t.m, t.n, t.k], r["min_traffic"])
                self.assertEqual(mapping.dram_bytes(M, N, K, h, eb, op_bytes=None), r["dram_heuristic"])
                self.assertEqual(mapping.dram_bytes(M, N, K, t, eb, op_bytes=None), r["dram_min_traffic"])
                # op_bytes = (eb, eb, eb) is the same as elem_bytes = eb
                self.assertEqual(mapping.candidates(M, N, K, lanes, spl, op_bytes=(eb, eb, eb)), c)
                self.assertEqual(mapping.min_traffic_tile(M, N, K, lanes, spl, op_bytes=(eb, eb, eb)), t)

    def test_int8_gemm_bytes_half_of_bf16(self):
        tile = mapping.Tile(256, 256, 256)
        i8 = sum(mapping.dram_bytes(1024, 1024, 1024, tile, op_bytes=(1, 1, 1)).values())
        b16 = sum(mapping.dram_bytes(1024, 1024, 1024, tile, op_bytes=(2, 2, 2)).values())
        self.assertEqual(2 * i8, b16)

    def test_accumulator_rejects_tile(self):
        one = {t for _, t in mapping.candidates(1024, 1024, 1024, 64, 65536, op_bytes=(1, 1, 1))}
        acc = {t for _, t in mapping.candidates(1024, 1024, 1024, 64, 65536, op_bytes=(1, 1, 4))}
        self.assertTrue(acc < one)
        self.assertTrue(one - acc)


class VectorWidth(unittest.TestCase):
    def test_vec_lanes_halves_vector_compute_only(self):
        prm = CM.Params()
        ks, _ = ST.stage_kernels_q("pi05", "W8A8 static attn-int8 rescale-vector")["denoise"]
        kinds = set()
        for k in ks:
            a, b = CM.kernel_cost(k, hw(2), prm), CM.kernel_cost(k, hw(2, vec_lanes=128), prm)
            kinds.add(k.kind)
            if k.kind == "vector":
                self.assertAlmostEqual(b["compute"], a["compute"] / 2)
            elif k.kind in ("gemm", "bmm"):
                self.assertEqual(b["cycles"], a["cycles"])
        self.assertTrue({"vector", "gemm"} <= kinds)

    def test_vec_lanes_none_is_lanes(self):
        k = ST.stage_kernels_q("pi05", "bf16")["denoise"][0]
        for x in k:
            self.assertEqual(CM.kernel_cost(x, hw(2), PRM), CM.kernel_cost(x, hw(2, vec_lanes=64), PRM))


def count(key, scheme, stage, kind):
    return sum(k.kind == kind for k in ST.stage_kernels_q(key, scheme)[stage][0])


class Schemes(unittest.TestCase):
    def test_conversion_kernels(self):
        vec = "W8A8 static attn-int8 rescale-vector"
        arr = "W8A8 static attn-int8 rescale-array"
        self.assertGreater(count("pi05", vec, "denoise", "vector"), count("pi05", "int8 (part 2)", "denoise", "vector"))
        self.assertEqual(count("pi05", arr, "denoise", "gemm"), count("pi05", vec, "denoise", "gemm"))
        self.assertLess(count("pi05", arr, "denoise", "vector"), count("pi05", vec, "denoise", "vector"))

    def test_epilogue_joins_gemm(self):
        for k in ST.stage_kernels_q("pi05", "W8A8 static attn-int8 rescale-array")["denoise"][0]:
            if any(o.epilogue for o in k.ops):
                self.assertIn(k.kind, ("gemm", "bmm"))
                self.assertFalse(k.ops[0].epilogue)

    def test_int8_weights_cost_less_than_bf16(self):
        b16 = CM.stage_cost(ST.stage_kernels_q("pi05", "bf16")["denoise"][0], hw(2), PRM)
        w8 = CM.stage_cost(ST.stage_kernels_q("pi05", "W8A16")["denoise"][0], hw(2), PRM)
        w4 = CM.stage_cost(ST.stage_kernels_q("pi05", "W4A16")["denoise"][0], hw(2), PRM)
        self.assertLess(w8["bytes"], b16["bytes"])
        self.assertLess(w4["bytes"], w8["bytes"])

    def test_interface_bytes(self):
        n = R.MODELS["pi05"]["interface_elems"]
        self.assertEqual(ST.interface_bytes("pi05", "W8A8 static attn-int8 rescale-vector"), n * 1)
        self.assertEqual(ST.interface_bytes("pi05", "W8A8 static attn-bf16 rescale-vector"), n * 2)


if __name__ == "__main__":
    unittest.main()
