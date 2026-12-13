"""Energy and area parameters of the design-space explorations (parts 2-4).

load_energy(): the JSON file named by the environment variable ENERGY_PARAMS, else configs/p2/energy.json (the
literature constants of part 2). configs/p4/energy_synth.json (src/p4_rtl/make_energy.py) replaces the int8 PE,
MAC, rescale-lane and logic-leakage values by the ASAP7 synthesis and power results of part 4.
leakage_w(): static power of a chip; with logic_leakage_w_per_mm2 in the file, logic and SRAM leak at different
rates, otherwise the whole area leaks at leakage_w_per_mm2 (the part 2-3 rule).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "configs" / "p2" / "energy.json"


def load_energy() -> dict:
    p = os.environ.get("ENERGY_PARAMS")
    path = Path(p) if p else DEFAULT
    if not path.is_absolute():
        path = ROOT / path
    return json.loads(path.read_text())


def leakage_w(en: dict, area_mm2: float, logic_mm2: float) -> float:
    """Leakage in W of a chip of area_mm2, of which logic_mm2 is logic (the rest SRAM, PHY)."""
    if "logic_leakage_w_per_mm2" in en:
        # an engine with no PE for its schemes has inf area and inf logic: inf leakage (not inf - inf = NaN)
        rest = np.subtract(area_mm2, logic_mm2, where=np.isfinite(logic_mm2),
                           out=np.full(np.broadcast_shapes(np.shape(area_mm2), np.shape(logic_mm2)), np.inf))
        out = np.multiply(logic_mm2, en["logic_leakage_w_per_mm2"]) + rest * en["leakage_w_per_mm2"]
        return float(out) if np.ndim(out) == 0 else out
    return area_mm2 * en["leakage_w_per_mm2"]
