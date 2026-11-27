"""Fake-quant wrapper (src/p3_quant/fakequant.py) against the quantization pass (src/p3_quant/quantize.py).

Runs with the host venv (torch on meta tensors):
  external/venv-p2/bin/python -m unittest tests.test_p3_fakequant
and is skipped under the system python (no torch).

For one π0.5 expert layer (record_pi05.ExpertLayer, attention decomposed into bmm + softmax as on PyTorchSim), the
number of conversion kernels (kernels.group kernels holding at least one conversion op) in the recorded graph of
wrap(layer, s) is compared with the number in quantize_stage of the plain layer's graph. The wrapper converts
locally (each wrapped Linear quantizes its input and rescales its output to bf16; the wrapped attention quantizes
its inputs), while quantize_stage stores each buffer in the format its consumers want. The known differences,
each one kernel:
  A. cond, the stage input read only by the adaRMS dense GEMMs: quantize_stage stores it in int8 (no conversion);
     the wrapper quantizes it at each dense Linear. The first quantize joins the first norm's apply kernel, which
     has no conversion in quantize_stage: +1. (The second one joins a kernel that already converts.)
  B. attn-int8 only: quantize_stage quantizes the new K inside the RoPE kernel, before the KV-cache cat; the
     wrapper quantizes the concatenated K in the attention (with Q and V, in the kernel quantize_stage uses for Q):
     -1.
  C. attn-int8 only: quantize_stage rescales the PV output straight to int8 (its consumer, the clone before the
     output projection, feeds an int8 GEMM); the wrapper rescales it to bf16 and the output projection quantizes
     the clone's output in a kernel of its own: +1.
So the wrapper has 1 more conversion kernel than quantize_stage with both attention formats (attn-int8: +1 -1 +1).
"""
import importlib.util
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HAVE_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None

DIFF = {"W8A8 static attn-int8 rescale-vector": +1 - 1 + 1,     # A, B, C
        "W8A8 static attn-bf16 rescale-vector": +1}             # A


@unittest.skipUnless(HAVE_TORCH, "needs torch and transformers (external/venv-p2/bin/python)")
class FakeQuantKernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for p in ("src/common", "src/p2_workloads", "src/p2_dse", "src/p3_quant"):
            sys.path.insert(0, str(REPO / p))
        argv, sys.argv = sys.argv, [sys.argv[0]]               # record_pi05 parses its flags at import
        try:
            import record_pi05
        finally:
            sys.argv = argv
        import torch
        import record_common as RC
        import record_ops
        cls.P, cls.RC, cls.record_ops, cls.torch = record_pi05, RC, record_ops, torch

    def layer(self):
        P, m = self.P, self.RC.meta
        with self.torch.device("meta"):
            lay = P.ExpertLayer().eval()
        hd, w = P.E["head_dim"], P.E["width"]
        args = (m(1, P.H, w), m(1, w), m(1, 1, P.L, hd), m(1, 1, P.L, hd), m(1, 1, P.H, hd), m(1, 1, P.H, hd),
                m(1, 1, P.H, P.L + P.H))
        return lay, args

    def counts(self, name):
        import fakequant as FQ
        import formats
        import kernels as KM
        import quantize as Q
        s = formats.SCHEMES[name]
        lay, args = self.layer()
        with self.RC.sdpa_policy(fused=False):
            rows, outs = self.record_ops.record(lay, args, device="meta")
        qops, _ = Q.quantize_stage(FQ.to_ops(rows), outs, s)
        n_q = sum(FQ.is_conversion_kernel(k) for k in KM.group(qops, outs))
        wrapped = FQ.wrap(lay, s)
        with self.RC.sdpa_policy(fused=False), FQ.attention(wrapped):
            rows, outs = FQ.record(wrapped, args, device="meta")
        tagged = {int(r["idx"]) for r in rows if r["fq"]}
        self.assertTrue(tagged)
        n_fq = sum(FQ.is_conversion_kernel(k, tagged) for k in KM.group(FQ.to_ops(rows), outs))
        return n_q, n_fq, rows

    def test_attn_int8(self):
        name = "W8A8 static attn-int8 rescale-vector"
        n_q, n_fq, rows = self.counts(name)
        self.assertEqual(n_fq, n_q + DIFF[name])
        kinds = {r["fq"] for r in rows if r["fq"]}
        self.assertEqual(kinds, {"quantize", "rescale"})
        # every bmm reads quantized operands: 2 bmm x 2 operands, from quantize ops
        prod = {b: r for r in rows for b in [x.split(":")[0] for x in r["outs"].split(";")]}
        for r in rows:
            if r["op"].startswith("bmm"):
                for x in r["ins"].split(";"):
                    src = prod[x.split(":")[0]]
                    while src["kind"] == "copy":                # GQA expand + reshape copies the quantized K/V
                        src = prod[src["ins"].split(";")[0].split(":")[0]]
                    self.assertEqual(src["fq"], "quantize", r)

    def test_attn_bf16(self):
        name = "W8A8 static attn-bf16 rescale-vector"
        n_q, n_fq, rows = self.counts(name)
        self.assertEqual(n_fq, n_q + DIFF[name])
        bmm_in = {x.split(":")[0] for r in rows if r["op"].startswith("bmm") for x in r["ins"].split(";")}
        self.assertFalse(any(r["fq"] for r in rows for x in r["outs"].split(";") if x.split(":")[0] in bmm_in))

    def test_quantize_ops(self):
        """quantize = mul, round, clamp; rescale = mul, add."""
        _, _, rows = self.counts("W8A8 static attn-bf16 rescale-vector")
        seq = [(r["fq"], r["op"].split(".")[0]) for r in rows if r["fq"]]
        i = 0
        while i < len(seq):
            kind = seq[i][0]
            n = 3 if kind == "quantize" else 2
            self.assertEqual([b for _, b in seq[i:i + n]],
                             ["mul", "round", "clamp"] if kind == "quantize" else ["mul", "add"])
            i += n


if __name__ == "__main__":
    unittest.main()
