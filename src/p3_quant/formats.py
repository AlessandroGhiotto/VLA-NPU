"""Number formats and quantization schemes (part 3a)."""
from dataclasses import dataclass

FORMAT_BYTES = {"fp32": 4, "bf16": 2, "int32": 4, "int8": 1, "int4": 0.5}


@dataclass(frozen=True)
class Scheme:
    name: str
    weights: str
    acts: str
    attention: str
    rescale: str | None
    scales: str | None
    group: int | None
    uniform: str | None

    @property
    def mac_formats(self) -> frozenset:
        return frozenset({self.acts, self.attention})

    @property
    def rescale_unit(self) -> bool:
        return self.rescale == "array"

    @property
    def dequantizer(self) -> bool:
        return self.uniform is None and self.acts == "bf16" and self.weights != "bf16"


def _uniform(name, fmt):
    return Scheme(name, fmt, fmt, fmt, None, None, None, fmt)


def _build():
    s = [_uniform("fp32", "fp32"), _uniform("bf16", "bf16"), _uniform("int8 (part 2)", "int8")]
    for scales in ("static", "dynamic"):
        for attn in ("int8", "bf16"):
            for where in ("vector", "array"):
                s.append(Scheme(f"W8A8 {scales} attn-{attn} rescale-{where}",
                                "int8", "int8", attn, where, scales, None, None))
    s.append(Scheme("W8A16", "int8", "bf16", "bf16", None, None, None, None))
    s.append(Scheme("W4A16", "int4", "bf16", "bf16", None, None, 128, None))
    return {x.name: x for x in s}


SCHEMES = _build()

# Schemes with accuracy evidence on VLA models. W8A8 with dynamic scales and bf16 attention: VLAQuantBench (π0 / π0.5
# on LIBERO), and 20 of 20 SmolVLA observations within our noise floor (results/p4_ideas/accuracy_gate.csv). Weight-only
# int8 / int4: OpenVLA's and AWQ's results. Static activation scales are left out (8 and 6 of 20 in the same test), and
# so are dynamic scales with int8 attention (no accuracy result found).
SUPPORTED = ("fp32", "bf16", "W8A8 dynamic attn-bf16 rescale-vector", "W8A8 dynamic attn-bf16 rescale-array",
             "W8A16", "W4A16")


def interface_format(s: Scheme) -> str:
    """Format of the System-2 -> System-1 interface tensor."""
    if s.uniform:
        return s.uniform
    return s.attention if s.rescale else "bf16"
