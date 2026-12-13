"""Part 3b's chosen designs for the part-4 feasibility tests (host python3).

parse_engine(label)   EngineSpec of a dse_quant.label / dse_mem.label string ("64x64 <scheme> vec x1 2 MB 25.6 GB/s
                      min_traffic[ L2 1 MB]"; the scheme may be "<s2 scheme> / <s1 scheme>" on one engine).
chosen(model_name)    feasible rows of results/p3_mem/designs.csv at one level, no workload option.
hardware(spec, f)     cost_model.Hardware of an engine as dse_mem builds it (bandwidth and clock filled in).
"""
from __future__ import annotations

import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / d) for d in ("p3_mem", "p3_quant", "p2_dse", "common")]
import cost_model as CM  # noqa: E402
from formats import FORMAT_BYTES, SCHEMES  # noqa: E402

DESIGNS = ROOT / "results" / "p3_mem" / "designs.csv"
_LABEL = re.compile(r"^(\d+)x(\d+) (.+) vec x(\d+) ([\d.]+) MB ([\d.]+) GB/s (\S+)(?: L2 ([\d.]+) MB)?$")


@dataclass(frozen=True)
class EngineSpec:
    n: int
    scheme: str
    vec_mult: int
    spad_mb: float
    bw_gbs: float
    tiling: str
    l2_mb: float = 0.0

    def scheme_of(self, system: str) -> str:
        """The scheme a system runs under on this engine ("A / B" = S2 under A, S1 under B)."""
        parts = [p.strip() for p in self.scheme.split(" / ")]
        return parts[0] if system == "S2" or len(parts) == 1 else parts[1]


def parse_engine(label: str) -> EngineSpec:
    m = _LABEL.match(label.strip())
    if not m or m.group(1) != m.group(2):
        raise ValueError(f"not an engine label: {label!r}")
    return EngineSpec(int(m.group(1)), m.group(3), int(m.group(4)), float(m.group(5)), float(m.group(6)),
                      m.group(7), float(m.group(8) or 0.0))


def chosen(model_name: str, level: str = "all", path: Path = DESIGNS) -> list[dict]:
    with open(path) as fh:
        return [r for r in csv.DictReader(fh) if r["model"] == model_name and r["feasible"] == "True"
                and r["level"] == level and not r["options"]]


def engine_of(row: dict, system: str) -> EngineSpec:
    """The engine a system runs on in a design row (s1_engine "same" = the S2 engine)."""
    lab = row["s2_engine"] if system == "S2" or row["s1_engine"] == "same" else row["s1_engine"]
    return parse_engine(lab)


def clock_of(row: dict, system: str) -> float:
    return float(row["s2_clock_ghz"] if system == "S2" else row["s1_clock_ghz"])


def hardware(spec: EngineSpec, clock_ghz: float, scheme: str | None = None) -> CM.Hardware:
    """dse_mem's Hardware for the engine: scratchpad per lane = spad / N, element bytes of the scheme
    (dse_quant.elem_bytes), the tiling name as policy."""
    u = SCHEMES[scheme or spec.scheme_of("S2")].uniform
    eb = FORMAT_BYTES[u] if u else 2
    return CM.Hardware(spec.n, int(spec.spad_mb * 2 ** 20) // spec.n, spec.bw_gbs, clock_ghz, eb, spec.tiling, {},
                       False, vec_lanes=None if spec.vec_mult == 1 else spec.n * spec.vec_mult)
