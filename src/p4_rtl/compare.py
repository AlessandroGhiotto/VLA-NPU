"""Part 4a Task 16: what the synthesized energy file and the clock cap change in the part-2/3 design choices.

Reruns (src/p4_rtl/plots and internal/archive/progress.md §24.3f), all with DSE_CLOCKS = 0.5, 1.0, 1.5 GHz and the part-3
bounds of the memory sweep (DRAM <= 100 GB/s, so at most the 51.2 GB/s point of the grid; L2 <= 8 MB):
  results/p4_rtl/ref/...      configs/p2/energy.json (the literature constants)
  results/p4_rtl/main/...     configs/p4/energy_synth.json (synthesized PE / lane area and energy, split leakage)
  results/p4_rtl/capped/...   energy_synth.json and DSE_CLOCK_CAP_GHZ = 0.8 (the TT-corner clock of the tile)
Outputs (results/p4_rtl/):
  dse_change.csv   ref vs main per part, model, point, k, kind: design label (engines and clocks), area, power,
                   changed (label differs), engines_changed (engines differ, clocks ignored); the energy file
                   alone, same clock grid
  dse_capped.csv   main vs capped
  space_size.csv   the main rerun's space_size.csv files, one `part` column added
  baseline.csv     per-MAC area and energy of our tile against TPUv1, Gemmini, Horowitz and the old constants
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "p4_rtl"
PARTS = ("p2_dse", "p3_quant", "p3_mem_bw100_l2_8")
KEYS = ("precisions", "scheme_set", "level", "options", "model", "point", "k", "design")
V_FACTOR = (0.733 / 0.70) ** 2


def _label(r):
    return f"{r['s2_engine']} | {r['s1_engine']} @ {r['s2_clock_ghz']}/{r['s1_clock_ghz']} GHz"


def _key(r):
    return tuple((k, r[k]) for k in KEYS if k in r)


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def compare(old, new, part):
    """One row per design key of `old` (and keys only in `new`): old / new label, area, power, changed."""
    nmap = {_key(r): r for r in new}
    out, seen = [], set()
    for r in old:
        k = _key(r)
        seen.add(k)
        n = nmap.get(k)
        out.append(_pair(part, k, r, n))
    for k, n in nmap.items():
        if k not in seen:
            out.append(_pair(part, k, None, n))
    return out


def _side(r):
    if r is None:
        return "", "", None, None
    if r.get("feasible", "True") != "True":
        return "infeasible", "infeasible", None, None
    return _label(r), f"{r['s2_engine']} | {r['s1_engine']}", _num(r.get("area_mm2")), _num(r.get("power_w"))


def _pair(part, key, o, n):
    ol, oe, oa, op = _side(o)
    nl, ne, na, np_ = _side(n)
    return {"part": part, **dict(key), "old_design": ol, "new_design": nl, "old_area_mm2": oa, "new_area_mm2": na,
            "old_power_w": op, "new_power_w": np_, "changed": ol != nl, "engines_changed": oe != ne}


def _rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def _write(path, rows):
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def compare_runs(old_tag, new_tag):
    out = []
    for part in PARTS:
        o, n = RES / old_tag / part / "designs.csv", RES / new_tag / part / "designs.csv"
        if o.exists() and n.exists():
            out += compare(_rows(o), _rows(n), part)
    return out


def baseline():
    """Per-MAC area and energy of our tile against published designs (values as published; derived ones say how)."""
    syn = {(r["design"], r["n"], r.get("stage", "")): r for r in _rows(RES / "synth.csv")}
    s8 = next(r for (d, n, st), r in syn.items() if d == "ws_core" and n == "8" and st == "synth")
    pw = [r for r in _rows(RES / "power.csv") if r["design"] == "ws_core" and r["n"] == "8"
          and r["case"].startswith("smolvla")]
    pe = sum(float(r["pj_per_mac"]) for r in pw) / len(pw)
    core = sum(float(r["pj_per_mac_core"]) for r in pw) / len(pw)
    old = json.loads((ROOT / "configs" / "p2" / "energy.json").read_text())
    a_pe = float(s8["area_um2_array"]) / 64
    return [
        {"design": "this work, ws_core N = 8, PE only", "node": "ASAP7 (7 nm predictive), TT 0.70 V",
         "area_um2_per_mac": round(a_pe, 1), "pj_per_mac": round(pe, 4), "pj_per_mac_at_0_733v": round(pe * V_FACTOR, 4),
         "source": "results/p4_rtl/synth.csv (Yosys area / 64), power.csv (mean of 4 real SmolVLA layers, gate level)"},
        {"design": "this work, ws_core N = 8, whole core", "node": "ASAP7 (7 nm predictive), TT 0.70 V",
         "area_um2_per_mac": round(float(s8["area_um2_total"]) / 64, 1), "pj_per_mac": round(core, 4),
         "pj_per_mac_at_0_733v": round(core * V_FACTOR, 4),
         "source": "same; all standard cells incl. skews, accumulate adders, sequencer, clock tree; SRAM macros apart"},
        {"design": "literature constants (configs/p2/energy.json)", "node": "7 nm class, 0.733 V",
         "area_um2_per_mac": old["pe_mm2"]["int8"] * 1e6, "pj_per_mac": old["mac_pj"]["int8"],
         "pj_per_mac_at_0_733v": old["mac_pj"]["int8"],
         "source": "Horowitz 2014 scaled by ~1/4; TPUv1 PE area scaled to 7 nm (energy.json _doc)"},
        {"design": "Horowitz, int8 multiply + 8-bit add", "node": "45 nm, 0.9 V", "area_um2_per_mac": 282 + 36,
         "pj_per_mac": 0.2 + 0.03, "pj_per_mac_at_0_733v": None,
         "source": "M. Horowitz, ISSCC 2014: 8-bit multiply 0.2 pJ / 282 um2, 8-bit add 0.03 pJ / 36 um2 "
                   "(a 32-bit accumulate add is 0.1 pJ / 137 um2)"},
        {"design": "Google TPUv1, matrix unit (256 x 256 int8)", "node": "28 nm, 700 MHz",
         "area_um2_per_mac": round(0.24 * 331e6 / 65536), "pj_per_mac": round(40 / (65536 * 0.7e9) * 1e12, 2),
         "pj_per_mac_at_0_733v": None,
         "source": "derived from Jouppi et al., ISCA 2017: die <= 331 mm2, matrix unit 24 % of the die, 65,536 MACs; "
                   "40 W busy die power / (65,536 MACs x 0.7 GHz), so the energy is the whole die's per MAC"},
        {"design": "Gemmini, 16 x 16 spatial array", "node": "Intel 22FFL", "area_um2_per_mac": round(116e3 / 256),
         "pj_per_mac": None, "pj_per_mac_at_0_733v": None,
         "source": "Genc et al., DAC 2021 (arXiv 1911.09925), Fig. 6: spatial array 116K um2, 11.3 % of 1,029K um2; "
                   "no absolute power given; data type not stated for this configuration"},
    ]


def main():
    ch = compare_runs("ref", "main")
    _write(RES / "dse_change.csv", ch)
    cp = compare_runs("main", "capped")
    _write(RES / "dse_capped.csv", cp)
    sizes = []
    for part in PARTS:
        p = RES / "main" / part / "space_size.csv"
        if p.exists():
            sizes += [{"part": part, **r} for r in _rows(p)]
    _write(RES / "space_size.csv", sizes)
    _write(RES / "baseline.csv", baseline())
    for name, rows in (("energy file (ref -> main)", ch), ("clock cap (main -> capped)", cp)):
        for part in PARTS:
            rs = [r for r in rows if r["part"] == part]
            print(f"{name:28s} {part:18s} {sum(r['changed'] for r in rs):4d} of {len(rs)} designs changed, "
                  f"{sum(r['engines_changed'] for r in rs):4d} with other engines")


if __name__ == "__main__":
    main()
