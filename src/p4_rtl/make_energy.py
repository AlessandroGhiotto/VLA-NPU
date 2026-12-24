"""Energy parameter file from the part-4 ASAP7 results (Track A, Task 14).

  make_energy.py   -> configs/p4/energy_synth.json

A copy of configs/p2/energy.json in which these keys come from synthesis (results/p4_rtl/synth.csv) and gate-level
power (results/p4_rtl/power.csv), at the largest N with power rows:
  pe_mm2.int8               PE array area of ws_core / N^2 (Yosys, ASAP7); pe_mm2['int8+bf16'] follows it (part 3a
                            rule: int8 PE + bf16 PE);
  mac_pj.int8               mean pj_per_mac_core of the real SmolVLA cases: all standard cells of the core (PEs, skews
                            and de-skew, accumulate adders, sequencer, clock tree; the SRAM macros apart) per MAC.
                            The DSE has no other term for the array: the skews, the de-skew and the clock tree grow
                            with N^2 like the PEs (the PEs alone, pj_per_mac, are given in _doc);
  rescale_lane_mm2          one rescale lane after place and route;
  int_lane_op_pj            the lane's energy per rescale (real bf16 case), its clock tree included;
  logic_leakage_w_per_mm2   leakage of the core's standard cells / their area (new key; energy.leakage_w uses it
                            for logic, leakage_w_per_mm2 stays for SRAM and PHY).
Voltage: power.csv is at the TT corner, 0.70 V; the DSE's reference is V(1 GHz) = 0.733 V (realtime.DVFS), so energies
scale by (0.733 / 0.70)^2 and leakage by 0.733 / 0.70. The replaced values are kept under _literature.
"""
from __future__ import annotations

import copy
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "configs" / "p2" / "energy.json"
OUT = ROOT / "configs" / "p4" / "energy_synth.json"
SYNTH = ROOT / "results" / "p4_rtl" / "synth.csv"
POWER = ROOT / "results" / "p4_rtl" / "power.csv"
V_REF, V_TT = 0.733, 0.70


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def build(base: dict, synth: list[dict], power: list[dict]) -> dict:
    ev = (V_REF / V_TT) ** 2
    lv = V_REF / V_TT
    core = [r for r in power if r["design"] == "ws_core"]
    n = max(int(r["n"]) for r in core)
    real = [r for r in core if int(r["n"]) == n and r["case"].startswith("smolvla_")]
    syn = next(r for r in synth if r["design"] == "ws_core" and int(r["n"]) == n and r["stage"] == "synth")
    lane_syn = next(r for r in synth if r["design"] == "rescale_lane" and r["stage"] == "final")
    lane = next(r for r in power if r["design"] == "rescale_lane" and r["case"] == "bf16_real")
    mac = sum(float(r["pj_per_mac_core"]) for r in real) / len(real)
    mac_pe = sum(float(r["pj_per_mac"]) for r in real) / len(real)
    leak_mw = sum(float(r["p_leak_mw"]) for r in real) / len(real)
    lane_pj = float(lane["pj_per_rescale_op"])
    out = copy.deepcopy(base)
    out["pe_mm2"]["int8"] = float(syn["area_um2_array"]) / n ** 2 * 1e-6
    out["pe_mm2"]["int8+bf16"] = out["pe_mm2"]["int8"] + base["pe_mm2"]["bf16"]     # part 3a rule: the sum of the two
    out["mac_pj"]["int8"] = mac * ev
    out["rescale_lane_mm2"] = float(lane_syn["area_um2_total"]) * 1e-6
    out["int_lane_op_pj"] = lane_pj * ev
    out["logic_leakage_w_per_mm2"] = leak_mw * 1e-3 / (float(syn["area_um2_total"]) * 1e-6) * lv
    out["_literature"] = {"pe_mm2": {"int8": base["pe_mm2"]["int8"], "int8+bf16": base["pe_mm2"]["int8+bf16"]}, "mac_pj": {"int8": base["mac_pj"]["int8"]},
                          "rescale_lane_mm2": base["rescale_lane_mm2"], "int_lane_op_pj": base["int_lane_op_pj"]}
    out["_doc"] = (
        f"Part 4 (src/p4_rtl/make_energy.py): configs/p2/energy.json with five values from ASAP7 (7 nm predictive "
        f"PDK, RVT cells) via ORFS and gate-level power at the TT corner (0.70 V, 25 C) scaled to the DSE's "
        f"reference V(1 GHz) = 0.733 V (energy x (0.733/0.70)^2 = {ev:.4f}, leakage x {lv:.4f}). Sources: "
        f"results/p4_rtl/synth.csv (ws_core N = {n} synthesis: PE array area / N^2; rescale_lane after routing) and "
        f"results/p4_rtl/power.csv (ws_core N = {n}: mean energy per MAC of all the core's standard cells (PEs, skews, "
        f"de-skew, accumulate adders, sequencer, clock tree) over the {len(real)} real SmolVLA cases; the PEs alone "
        f"give {mac_pe * ev:.4f} pJ per MAC at 0.733 V; rescale lane, real bf16 case, clock tree included; "
        f"standard-cell leakage of "
        f"the core / its logic area -> logic_leakage_w_per_mm2, used by energy.leakage_w for logic while "
        f"leakage_w_per_mm2 stays for SRAM and PHY). Still literature (see _doc_p2): every fp32 and bf16 value, "
        f"lane_op_pj, sram and dram energies, sram_mm2_per_mb, lane_mm2, dram PHY area, dequantizer. Replaced values "
        f"under _literature.")
    out["_caveat"] = (
        "Do not compare number formats by power or energy with this file: mac_pj.int8 is the whole core (registers, "
        "skews, sequencer, clock tree) while bf16 and fp32 are the arithmetic only, so int8 looks more expensive than "
        "bf16. Also, int_lane_op_pj is the energy of one whole rescale, but hw_cost charges it 5-6 times per rescale "
        "(under 1% of the energy), and pe_mm2.int8 leaves out about 13% of core area outside the PEs. Least-area "
        "design choices do not depend on the energies.")
    out["_doc_p2"] = base.get("_doc", "")
    return out


def main(argv=None):
    out = build(json.loads(BASE.read_text()), _rows(SYNTH), _rows(POWER))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    for k in ("pe_mm2", "mac_pj", "rescale_lane_mm2", "int_lane_op_pj", "logic_leakage_w_per_mm2"):
        print(k, out[k], "(literature:", out["_literature"].get(k, "-"), ")")
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
