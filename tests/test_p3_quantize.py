import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "p2_dse"))
sys.path.insert(0, str(REPO / "src" / "p3_quant"))
import formats as F  # noqa: E402
import kernels  # noqa: E402
from kernels import Op  # noqa: E402
import quantize as Q  # noqa: E402

M, D, FF, HEADS = 4, 8, 16, 2


def b(name, elems):
    return (name, elems * 4)


def block_ops():
    """One pre-norm transformer block: norm, Q/K/V mm, bmm QK^T, softmax, bmm PV, mm out, residual add, norm,
    addmm up, gelu, mm down, add. Stage input I0, output B13."""
    x = M * D
    s = HEADS * M * M
    return [
        Op(0, "native_layer_norm.default", "vector", x, [b("I0", x), b("W0", D), b("W1", D)], [b("B0", x)]),
        Op(1, "mm.default", "gemm", x, [b("B0", x), b("W2", D * D)], [b("B1", x)], {"M": M, "N": D, "K": D}),
        Op(2, "mm.default", "gemm", x, [b("B0", x), b("W3", D * D)], [b("B2", x)], {"M": M, "N": D, "K": D}),
        Op(3, "mm.default", "gemm", x, [b("B0", x), b("W4", D * D)], [b("B3", x)], {"M": M, "N": D, "K": D}),
        Op(4, "bmm.default", "gemm", s, [b("B1", x), b("B2", x)], [b("B4", s)],
           {"M": M, "N": M, "K": D // HEADS, "batch": HEADS}),
        Op(5, "_softmax.default", "reduction", s, [b("B4", s)], [b("B5", s)]),
        Op(6, "bmm.default", "gemm", x, [b("B5", s), b("B3", x)], [b("B6", x)],
           {"M": M, "N": D // HEADS, "K": M, "batch": HEADS}),
        Op(7, "mm.default", "gemm", x, [b("B6", x), b("W5", D * D)], [b("B7", x)], {"M": M, "N": D, "K": D}),
        Op(8, "add.Tensor", "vector", x, [b("I0", x), b("B7", x)], [b("B8", x)]),
        Op(9, "native_layer_norm.default", "vector", x, [b("B8", x), b("W6", D), b("W7", D)], [b("B9", x)]),
        Op(10, "addmm.default", "gemm", M * FF, [b("W8", FF), b("B9", x), b("W9", D * FF)], [b("B10", M * FF)],
           {"M": M, "N": FF, "K": D}),
        Op(11, "gelu.default", "vector", M * FF, [b("B10", M * FF)], [b("B11", M * FF)]),
        Op(12, "mm.default", "gemm", x, [b("B11", M * FF), b("W10", FF * D)], [b("B12", x)],
           {"M": M, "N": D, "K": FF}),
        Op(13, "add.Tensor", "vector", x, [b("B8", x), b("B12", x)], [b("B13", x)]),
    ]


def mlp_ops():
    """No attention: norm, addmm up, gelu, mm down, residual add."""
    return [o for o in block_ops() if o.idx >= 9]


def names(ops, name):
    return [o for o in ops if o.op == name]


def producer(ops, buf):
    return next(o for o in ops if any(x == buf for x, _ in o.outs))


def all_bufs(ops):
    return {x for o in ops for x, _ in o.ins + o.outs}


W8A8 = [s for s in F.SCHEMES if s.startswith("W8A8")]


class QuantizeBlockTest(unittest.TestCase):
    def run_scheme(self, name, ops=None):
        ops = block_ops() if ops is None else ops
        out, fmts = Q.quantize_stage(ops, ["B13"], F.SCHEMES[name])
        self.assertEqual(all_bufs(out), set(fmts))
        return out, fmts

    def test_static_attn_int8_vector(self):
        out, fmts = self.run_scheme("W8A8 static attn-int8 rescale-vector")
        self.assertEqual(len(names(out, "rescale")), 8)
        quant = names(out, "quantize")
        self.assertEqual(len(quant), 4)
        self.assertEqual(sorted(o.ins[0][0] for o in quant), ["B0", "B11", "B5", "B9"])
        self.assertEqual(names(out, "amax"), [])
        self.assertEqual(names(out, "dequantize"), [])
        for x in ("B1", "B2", "B3", "B6"):           # Q, K, V and the PV output (read by mm out)
            self.assertEqual(fmts[x], "int8")
            self.assertEqual(producer(out, x).op, "rescale")
            self.assertEqual(fmts[f"{x}.acc"], "int32")
        for x in ("B4", "B7", "B10", "B12"):         # read by softmax, add, gelu, add
            self.assertEqual(fmts[x], "bf16")
        self.assertEqual(fmts["I0"], "bf16")
        for w in ("W2", "W3", "W4", "W5", "W9", "W10"):
            self.assertEqual(fmts[w], "int8")
        self.assertEqual(fmts["W8"], "int32")         # addmm bias, added into the accumulator
        for w in ("W0", "W1", "W6", "W7"):
            self.assertEqual(fmts[w], "bf16")
        # GEMMs read the int8 copies
        mm_q = next(o for o in out if o.idx == 1 and o.kind == "gemm")
        self.assertEqual(mm_q.ins[0][0], "B0.q")
        self.assertEqual(mm_q.outs[0][0], "B1.acc")
        self.assertTrue(all(not o.epilogue for o in out))

    def test_static_attn_bf16(self):
        out, fmts = self.run_scheme("W8A8 static attn-bf16 rescale-vector")
        for x in ("B1", "B2", "B3"):
            self.assertEqual(fmts[x], "bf16")
            self.assertEqual(producer(out, x).op, "rescale")
        bmms = [o for o in out if o.base == "bmm"]
        self.assertEqual(len(bmms), 2)
        for o in bmms:
            for x, _ in o.ins:
                self.assertEqual(fmts[x], "bf16")
                self.assertNotEqual(producer(out, x).op, "quantize")
        self.assertEqual(len(names(out, "rescale")), 6)   # bmm ops write bf16 directly
        self.assertEqual(fmts["B4"], "bf16")
        self.assertEqual(producer(out, "B4").base, "bmm")
        # PV output (bf16) read by mm out: quantized
        self.assertEqual(producer(out, "B6").base, "bmm")
        self.assertIn("B6", [o.ins[0][0] for o in names(out, "quantize")])

    def test_dynamic(self):
        for name in ("W8A8 dynamic attn-int8 rescale-vector", "W8A8 dynamic attn-bf16 rescale-array"):
            out, fmts = self.run_scheme(name)
            quant, amax = names(out, "quantize"), names(out, "amax")
            self.assertGreater(len(quant), 0)
            self.assertEqual(len(amax), len(quant))
            self.assertEqual(sorted(o.ins[0][0] for o in amax), sorted(o.ins[0][0] for o in quant))
            for qo in quant:
                self.assertIn(f"{qo.ins[0][0]}.amax", [x for x, _ in qo.ins])
            self.assertEqual(names(out, "rescale"), [])
            self.assertGreater(len(names(out, "rescale_dyn")), 0)
            for o in amax:
                self.assertEqual(o.kind, "reduction")

    def test_rescale_array_epilogue(self):
        for name in W8A8:
            if not name.endswith("rescale-array"):
                continue
            out, _ = self.run_scheme(name)
            res = [(i, o) for i, o in enumerate(out) if o.base.startswith("rescale")]
            self.assertGreater(len(res), 0)
            for i, o in res:
                self.assertTrue(o.epilogue)
                self.assertEqual(out[i - 1].kind, "gemm")
                self.assertEqual(out[i - 1].outs[0][0], o.ins[0][0])

    def test_weight_only_and_uniform(self):
        for name, wfmt in (("W4A16", "int4"), ("W8A16", "int8"), ("bf16", "bf16")):
            ops = block_ops()
            out, fmts = self.run_scheme(name, ops)
            self.assertEqual(out, block_ops())
            for w in ("W2", "W3", "W4", "W5", "W9", "W10"):
                self.assertEqual(fmts[w], wfmt)
            for x in all_bufs(out):
                if not x.startswith("W") or x in ("W0", "W1", "W6", "W7", "W8"):
                    self.assertEqual(fmts[x], "bf16", x)
        for name in ("fp32", "int8 (part 2)"):
            out, fmts = self.run_scheme(name)
            self.assertEqual(out, block_ops())
            self.assertEqual(set(fmts.values()), {F.SCHEMES[name].uniform})

    # Review Focus cases

    def test_input_read_by_mm_and_add(self):
        ops = [Op(0, "mm.default", "gemm", 32, [b("I0", 32), b("W0", 64)], [b("B0", 32)], {"M": 4, "N": 8, "K": 8}),
               Op(1, "add.Tensor", "vector", 32, [b("I0", 32), b("B0", 32)], [b("B1", 32)])]
        for name in W8A8:
            out, fmts = Q.quantize_stage(ops, ["B1"], F.SCHEMES[name])
            self.assertEqual(fmts["I0"], "bf16")
            quant = names(out, "quantize")
            self.assertEqual([o.ins[0][0] for o in quant], ["I0"])
            self.assertEqual(out[-1].ins[0][0], "I0")     # the add reads the bf16 buffer
            self.assertEqual(names(out, "dequantize"), [])

    def test_gemm_output_read_by_gemm_and_norm(self):
        ops = [Op(0, "mm.default", "gemm", 32, [b("I0", 32), b("W0", 64)], [b("B0", 32)], {"M": 4, "N": 8, "K": 8}),
               Op(1, "mm.default", "gemm", 32, [b("B0", 32), b("W1", 64)], [b("B1", 32)], {"M": 4, "N": 8, "K": 8}),
               Op(2, "native_layer_norm.default", "vector", 32, [b("B0", 32), b("W2", 8)], [b("B2", 32)])]
        out, fmts = Q.quantize_stage(ops, ["B1", "B2"], F.SCHEMES["W8A8 static attn-int8 rescale-vector"])
        self.assertEqual(fmts["B0"], "bf16")
        self.assertEqual(len([o for o in names(out, "rescale") if o.outs[0][0] == "B0"]), 1)
        self.assertEqual(fmts["I0"], "int8")         # stage input read only by a GEMM: stored int8
        self.assertEqual([o.ins[0][0] for o in names(out, "quantize")], ["B0"])

    def test_copy_keeps_int8(self):
        ops = [Op(0, "mm.default", "gemm", 32, [b("I0", 32), b("W0", 64)], [b("B0", 32)], {"M": 4, "N": 8, "K": 8}),
               Op(1, "clone.default", "copy", 32, [b("B0", 32)], [b("B1", 32)]),
               Op(2, "mm.default", "gemm", 32, [b("B1", 32), b("W1", 64)], [b("B2", 32)], {"M": 4, "N": 8, "K": 8}),
               Op(3, "clone.default", "copy", 32, [b("I1", 32)], [b("B3", 32)]),
               Op(4, "mm.default", "gemm", 32, [b("B3", 32), b("W2", 64)], [b("B4", 32)], {"M": 4, "N": 8, "K": 8})]
        out, fmts = Q.quantize_stage(ops, ["B2", "B4"], F.SCHEMES["W8A8 static attn-int8 rescale-vector"])
        for x in ("I0", "B0", "B1", "I1", "B3"):
            self.assertEqual(fmts[x], "int8", x)
        self.assertEqual(names(out, "quantize"), [])
        self.assertEqual(names(out, "dequantize"), [])
        clones = [o for o in out if o.kind == "copy"]
        self.assertEqual([o.ins[0][0] for o in clones], ["B0", "I1"])

    def test_no_attention_attention_format_irrelevant(self):
        for scales in ("static", "dynamic"):
            for where in ("vector", "array"):
                a = Q.quantize_stage(mlp_ops(), ["B13"], F.SCHEMES[f"W8A8 {scales} attn-int8 rescale-{where}"])
                c = Q.quantize_stage(mlp_ops(), ["B13"], F.SCHEMES[f"W8A8 {scales} attn-bf16 rescale-{where}"])
                self.assertEqual(a, c)

    def test_conversion_ops_lane_ops(self):
        self.assertEqual(kernels.LANE_OPS["quantize"], (3, 0))
        self.assertEqual(kernels.LANE_OPS["rescale"], (5, 0))
        self.assertEqual(kernels.LANE_OPS["rescale_dyn"], (6, 0))
        self.assertEqual(kernels.LANE_OPS["dequantize"], (2, 0))
        self.assertEqual(kernels.LANE_OPS["amax"], (1, 0))
        self.assertFalse(Op(0, "x", "vector", 1, [], []).epilogue)


class BoundaryTest(unittest.TestCase):
    S = F.SCHEMES["W8A8 static attn-int8 rescale-vector"]

    def test_output_from_mm(self):
        ops = [o for o in block_ops() if o.idx <= 12]          # stage output B12, written by mm down
        for bnd in ("bf16", "int8"):
            out, fmts = Q.quantize_stage(ops, ["B12"], self.S, boundary=bnd)
            self.assertEqual(fmts["B12"], bnd)
            p = producer(out, "B12")
            self.assertEqual(p.op, "rescale")
            self.assertEqual(out[out.index(p) - 1].outs[0][0], "B12.acc")
            self.assertEqual(all_bufs(out), set(fmts))

    def test_output_from_vector(self):
        out, fmts = Q.quantize_stage(block_ops(), ["B13"], self.S, boundary="int8")
        self.assertEqual(fmts["B13"], "int8")
        self.assertEqual(producer(out, "B13").op, "quantize")
        self.assertEqual(producer(out, "B13").ins[0][0], "B13.pre")
        self.assertEqual(fmts["B13.pre"], "bf16")
        out, fmts = Q.quantize_stage(block_ops(), ["B13"], self.S, boundary="bf16")
        self.assertEqual(out, Q.quantize_stage(block_ops(), ["B13"], self.S)[0])

    def test_output_read_inside_stage(self):
        # B8 (residual add) is a stage output and is read later by the norm and the last add: they read B8.pre
        out, fmts = Q.quantize_stage(block_ops(), ["B8", "B13"], self.S, boundary="int8")
        self.assertEqual(fmts["B8"], "int8")
        later = [o for o in out if o.idx in (9, 13) and o.kind == "vector" and o.op != "quantize"]
        for o in later:
            self.assertIn("B8.pre", [x for x, _ in o.ins])
        self.assertEqual(names(out, "dequantize"), [])

    def test_raw_inputs_false(self):
        ops = [Op(0, "mm.default", "gemm", 32, [b("I0", 32), b("W0", 64)], [b("B0", 32)], {"M": 4, "N": 8, "K": 8})]
        out, fmts = Q.quantize_stage(ops, ["B0"], self.S, boundary="bf16")
        self.assertEqual(fmts["I0"], "int8")                 # raw_inputs True: consumer rule
        out, fmts = Q.quantize_stage(ops, ["B0"], self.S, boundary="bf16", raw_inputs=False)
        self.assertEqual(fmts["I0"], "bf16")
        self.assertEqual([o.ins[0][0] for o in names(out, "quantize")], ["I0"])
        self.assertEqual(fmts["W0"], "int8")

    def test_uniform_ignores_boundary(self):
        for name in ("fp32", "bf16", "int8 (part 2)"):
            ops = block_ops()
            out, fmts = Q.quantize_stage(ops, ["B13"], F.SCHEMES[name], boundary="int8", raw_inputs=False)
            self.assertIs(out, ops)
            self.assertEqual(set(fmts.values()), {name if name != "int8 (part 2)" else "int8"})

    def test_pi05_prefix_and_denoise(self):
        d = REPO / "results" / "p2_workloads" / "pi05"
        meta = json.loads((d / "stages.json").read_text())
        bnd = F.interface_format(self.S)
        self.assertEqual(bnd, "int8")
        out, fmts = Q.quantize_stage(kernels.load_ops(d / "ops_prefix.csv"), meta["prefix"]["outputs"], self.S,
                                     boundary=bnd)
        for y in meta["prefix"]["outputs"]:
            self.assertEqual(fmts[y], "int8", y)
        self.assertEqual(all_bufs(out), set(fmts))
        ops = kernels.load_ops(d / "ops_denoise.csv")
        out, fmts = Q.quantize_stage(ops, meta["denoise"]["outputs"], self.S, boundary=bnd, raw_inputs=False)
        inputs = {x for o in ops for x, _ in o.ins if x.startswith("I")}
        self.assertGreater(len(inputs), 0)
        for x in inputs:
            self.assertEqual(fmts[x], "int8", x)
        for y in meta["denoise"]["outputs"]:
            self.assertEqual(fmts[y], "int8", y)
        for o in out:
            if o.kind in ("vector", "reduction") and o.base not in ("rescale", "quantize", "amax", "dequantize"):
                for x, _ in o.ins:
                    self.assertEqual(fmts[x], "bf16", (o.op, x))


class QuantizeRealStageTest(unittest.TestCase):
    def test_pi05_denoise(self):
        d = REPO / "results" / "p2_workloads" / "pi05"
        ops = kernels.load_ops(d / "ops_denoise.csv")
        outputs = json.loads((d / "stages.json").read_text())["denoise"]["outputs"]
        n_mm = sum(o.base in ("mm", "addmm") for o in ops)
        n_bmm = sum(o.base == "bmm" for o in ops)
        n_copy = sum(o.kind == "copy" for o in ops)
        for name, s in F.SCHEMES.items():
            out, fmts = Q.quantize_stage(ops, outputs, s)
            bufs = all_bufs(out)
            self.assertEqual(bufs, set(fmts), name)
            self.assertTrue(all(f in F.FORMAT_BYTES for f in fmts.values()), name)
            self.assertEqual(sum(o.kind == "copy" for o in out), n_copy, name)
            if name in W8A8:
                n_res = sum(o.base in ("rescale", "rescale_dyn") for o in out)
                # bmm ops are int8-MAC (rescaled) only with int8 attention; with bf16 attention they write bf16
                self.assertEqual(n_res, n_mm + (n_bmm if s.attention == "int8" else 0), name)
                if s.scales == "dynamic":
                    self.assertEqual(len(names(out, "amax")), len(names(out, "quantize")), name)
                # every op that consumes a buffer finds it in the format it wants
                for o in out:
                    if o.kind in ("gemm", "attention"):
                        for x, _ in o.ins:
                            self.assertIn(fmts[x], ("int8", "bf16", "int32"), (name, o))
                        a = o.ins[1][0] if o.base == "addmm" else o.ins[0][0]
                        self.assertNotEqual(fmts[a], "int32", (name, o))
                    if o.kind in ("vector", "reduction") and o.base not in ("rescale", "rescale_dyn",
                                                                           "quantize", "amax", "dequantize"):
                        for x, _ in o.ins:
                            self.assertEqual(fmts[x], "bf16", (name, o))


if __name__ == "__main__":
    unittest.main()
