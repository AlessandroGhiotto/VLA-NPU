"""Kernels of every recorded stage under a quantization scheme (part 3a).

stage_kernels_q runs the quantization pass (quantize.py) on each stage's op list and groups the result into kernels
that carry the format of every buffer (kernels.group with fmts). Stage outputs (KV caches, the System-2 -> System-1
interface, the hidden state handed to the next stage) are stored in the scheme's interface format; stage inputs of
the vision / encoder stages (images, from the camera) follow the consumer rule, every other stage input is a
boundary tensor in the interface format. With a uniform scheme the kernels cost what realtime.stage_kernels costs
on Hardware(elem_bytes = that format's bytes)."""
import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "p2_dse"), str(ROOT / "common")]
import kernels as KM  # noqa: E402
import realtime as R  # noqa: E402
from formats import FORMAT_BYTES, SCHEMES, interface_format  # noqa: E402
from quantize import quantize_stage  # noqa: E402


@lru_cache(maxsize=None)
def stage_kernels_q(key: str, scheme_name: str) -> dict:
    """{stage: (kernels, multiplier)} of model `key` (realtime.MODELS) under scheme `scheme_name` (formats.SCHEMES)."""
    s = SCHEMES[scheme_name]
    work = R.WORK / R.MODELS[key]["work"]
    meta = {st: v for st, v in json.loads((work / "stages.json").read_text()).items() if not st.startswith("_")}
    out = {}
    for st, v in meta.items():
        ops, fmts = quantize_stage(KM.load_ops(work / f"ops_{st}.csv"), v["outputs"], s,
                                   boundary=interface_format(s), raw_inputs=("vision" in st or "encode" in st))
        out[st] = (KM.group(ops, v["outputs"], fmts), v["multiplier"])
    return out


def interface_bytes(key: str, scheme_name: str) -> float:
    """Bytes of one System-2 -> System-1 interface transfer: interface_elems in the scheme's interface format."""
    return R.MODELS[key]["interface_elems"] * FORMAT_BYTES[interface_format(SCHEMES[scheme_name])]
