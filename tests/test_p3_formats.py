import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "p3_quant"))
import formats as F  # noqa: E402


class FormatsTest(unittest.TestCase):
    def test_format_bytes(self):
        self.assertEqual(F.FORMAT_BYTES, {"fp32": 4, "bf16": 2, "int32": 4, "int8": 1, "int4": 0.5})

    def test_scheme_names(self):
        w8a8 = {f"W8A8 {s} attn-{a} rescale-{w}" for s in ("static", "dynamic")
                for a in ("int8", "bf16") for w in ("vector", "array")}
        self.assertEqual(len(w8a8), 8)
        self.assertEqual(set(F.SCHEMES), {"fp32", "bf16", "int8 (part 2)", "W8A16", "W4A16"} | w8a8)
        self.assertEqual(len(F.SCHEMES), 13)

    def test_mac_formats(self):
        S = F.SCHEMES
        self.assertEqual(S["W8A8 static attn-int8 rescale-array"].mac_formats, {"int8"})
        self.assertEqual(S["W8A8 static attn-bf16 rescale-array"].mac_formats, {"int8", "bf16"})
        w4 = S["W4A16"]
        self.assertEqual(w4.mac_formats, {"bf16"})
        self.assertTrue(w4.dequantizer)
        self.assertEqual(w4.group, 128)
        self.assertTrue(S["W8A16"].dequantizer)

    def test_rescale_unit_and_uniform(self):
        for n, s in F.SCHEMES.items():
            self.assertEqual(s.rescale_unit, n.endswith("rescale-array"))
            if n in ("fp32", "bf16", "int8 (part 2)"):
                self.assertEqual(s.uniform, n.split()[0])
                self.assertEqual(s.mac_formats, {s.uniform})
                self.assertFalse(s.dequantizer)
            else:
                self.assertIsNone(s.uniform)
            self.assertEqual(s.dequantizer, n in ("W8A16", "W4A16"))

    def test_interface_format(self):
        S = F.SCHEMES
        self.assertEqual(F.interface_format(S["fp32"]), "fp32")
        self.assertEqual(F.interface_format(S["int8 (part 2)"]), "int8")
        self.assertEqual(F.interface_format(S["W8A8 dynamic attn-bf16 rescale-vector"]), "bf16")
        self.assertEqual(F.interface_format(S["W8A8 dynamic attn-int8 rescale-vector"]), "int8")
        self.assertEqual(F.interface_format(S["W4A16"]), "bf16")


if __name__ == "__main__":
    unittest.main()
