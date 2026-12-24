"""Parse ORFS ASAP7 runs (hw/syn/runs/asap7_<design>_n<n>/, from syn_run.py) into results/p4_rtl/synth.csv (part 4
Track A, Task 11). Standard library only.

One row per run and stage:
  stage synth  from reports/.../synth_stat.txt (Yosys, hierarchical: the PE, the array and acc_buf are kept as
               modules, so their areas are exact); no timing.
  stage grt    from logs/.../5_1_grt.json (OpenROAD after placement, clock tree and global routing; wire
               parasitics estimated from the global routes; at N = 4 its slack is 25 ps below the final one, so a
               conservative check); used for N >= 8, whose detailed routing needs more memory than the laptop has
               free during the fault campaign.
  stage final  from logs/.../6_report.json (after detailed routing); timing at the 1000 ps clock; no per-module
               split.
Timing corner: the ORFS asap7 default CORNER = BC (fast-fast libraries, 0.77 V), so wns_ps and fmax_ghz are
optimistic; the typical-corner slack (TT, 0.70 V) is in results/p4_rtl/power.csv (wns_ps_tt, Task 12).
Columns: platform, design, n, clock_ps, wns_ps, fmax_ghz (= 1 / (clock - WNS)), area_um2_total (standard cells,
without the fake register-file macros), area_um2_array (PEs and array glue), area_um2_rescale (rescale_lane only),
area_um2_control (the rest: skews, schedule, accumulate adders, acc_buf's output register), area_um2_macros (the
fakeregfile_64x64 placeholders of acc_buf; its real cost comes from CACTI, Task 13), area_um2_pe (mean PE),
n_pe, cells (standard cells), power_mw_vectorless (OpenROAD's default activity; Task 12 uses real switching), stage.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "hw" / "syn" / "runs"
OUT = ROOT / "results" / "p4_rtl" / "synth.csv"
FIELDS = ["platform", "design", "n", "clock_ps", "wns_ps", "fmax_ghz", "area_um2_total", "area_um2_array",
          "area_um2_rescale", "area_um2_control", "area_um2_macros", "area_um2_pe", "n_pe", "cells",
          "power_mw_vectorless", "stage"]
CLOCK_PS = 1000.0
MACRO = "fakeregfile"


def _num(x: str) -> float:
    return float(x)


def split_areas(modules: dict, macros: float, top: str, cells: int, total: float | None = None) -> dict:
    """modules: {module name: (local cell count, local area)} from the hierarchy table."""
    if total is None:
        total = sum(a for _, a in modules.values())
    logic = total - macros
    pes = [a for name, (_, a) in modules.items() if name == "pe" or name.startswith("pe$")]
    array = sum(pes) + sum(a for name, (_, a) in modules.items() if name.startswith("ws_array"))
    rescale = logic if top == "rescale_lane" else 0.0
    control = logic - array - rescale if top != "rescale_lane" else 0.0
    return {"area_um2_total": logic, "area_um2_array": array, "area_um2_rescale": rescale,
            "area_um2_control": control, "area_um2_macros": macros,
            "area_um2_pe": sum(pes) / len(pes) if pes else "", "n_pe": len(pes), "cells": cells}


def parse_synth_stat(path, top: str) -> dict:
    text = Path(path).read_text()
    lines = text.splitlines()
    # macro area and count: local columns of the cell lines that name the macro
    macros, n_macro = 0.0, 0
    for ln in lines:
        m = re.match(r"^\s+(\d+)\s+(\S+)\s+(\d+)\s+(\S+)\s+(" + MACRO + r"\S*)\s*$", ln)
        if m:
            n_macro += int(m.group(3))
            macros += _num(m.group(4))
    # hierarchy table: count incl., area incl., local count, local area, module
    modules, top_count, inside = {}, None, False
    for ln in lines:
        if ln.startswith("=== design hierarchy ==="):
            inside = True
            continue
        if inside:
            m = re.match(r"^\s+(\d+)\s+(\S+)\s+(\d+)\s+(\S+)\s+(\S+)\s*$", ln)
            if m and m.group(5) not in ("wires", "cells", "ports"):
                name = m.group(5)
                modules[name] = (int(m.group(3)), _num(m.group(4)))
                if name == top:
                    top_count = int(m.group(1))
            elif ln.strip().startswith("Chip area for top module") or "wires" in ln:
                break
    if not modules:                        # flat design: the top module's own section
        m = re.search(r"^\s+(\d+)\s+\S+\s+\d+\s+\S+\s+cells\s*$", text, re.M)
        cnt = int(m.group(1)) if m else 0
        area = float(re.search(r"Chip area for (?:top )?module '\\?" + re.escape(top) + r"': ([\d.]+)", text).group(1))
        modules = {top: (cnt, area)}
        top_count = cnt
    m = re.search(r"Chip area for top module '\\?" + re.escape(top) + r"': ([\d.]+)", text)
    total = float(m.group(1)) if m else None
    return split_areas(modules, macros, top, (top_count or 0) - n_macro, total)


def parse_final_report(path, clock_ps: float = CLOCK_PS, prefix: str = "finish") -> dict:
    """OpenROAD metrics of one stage: prefix finish (6_report.json) or globalroute (5_1_grt.json)."""
    d = json.loads(Path(path).read_text())
    wns = float(d[f"{prefix}__timing__setup__ws"])
    return {"wns_ps": wns, "fmax_ghz": 1000.0 / (clock_ps - wns),
            "area_um2_total": float(d[f"{prefix}__design__instance__area__stdcell"]),
            "area_um2_macros": float(d.get(f"{prefix}__design__instance__area__macros", 0.0)),
            "cells": int(d[f"{prefix}__design__instance__count__stdcell"]),
            "power_mw_vectorless": float(d[f"{prefix}__power__total"]) * 1e3}


def main(argv=None) -> list[dict]:
    rows = []
    for run in sorted(RUNS.glob("asap7_*_n*")):
        m = re.fullmatch(r"asap7_(ws_core|rescale_lane)_n(\d+)", run.name)
        if not m:
            continue
        design, n = m.group(1), int(m.group(2))
        base = {"platform": "asap7", "design": design, "n": n, "clock_ps": CLOCK_PS}
        stat = run / "reports" / "asap7" / design / "base" / "synth_stat.txt"
        if stat.exists():
            rows.append({**base, **parse_synth_stat(stat, design), "wns_ps": "", "fmax_ghz": "",
                         "power_mw_vectorless": "", "stage": "synth"})
        logs = run / "logs" / "asap7" / design / "base"
        for fname, prefix, stage in (("5_1_grt.json", "globalroute", "grt"), ("6_report.json", "finish", "final")):
            if (logs / fname).exists():
                f = parse_final_report(logs / fname, prefix=prefix)
                split = {"area_um2_array": "", "area_um2_control": "", "area_um2_pe": "", "n_pe": "",
                         "area_um2_rescale": f["area_um2_total"] if design == "rescale_lane" else ""}
                rows.append({**base, **split, **f, "stage": stage})
    for r in rows:
        for k, v in r.items():
            if isinstance(v, float):
                r[k] = round(v, 4)
    if OUT.exists():        # runs deleted from disk (N = 8 to 64) keep their saved rows
        on_disk = {(r["design"], r["n"]) for r in rows}
        with open(OUT) as f:
            rows += [{**r, "n": int(r["n"])} for r in csv.DictReader(f) if (r["design"], int(r["n"])) not in on_disk]
    order = {"synth": 0, "grt": 1, "final": 2}
    rows.sort(key=lambda r: (r["design"], r["n"], order[r["stage"]]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["design"], r["n"], r["stage"], r["area_um2_total"], r["area_um2_array"], r["area_um2_pe"],
              r["wns_ps"], r["fmax_ghz"], sep="\t")
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])
