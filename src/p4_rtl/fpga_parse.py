"""Parse the open FPGA flow's run directories (hw/fpga/runs/<family>_<design>_n<n>/, from fpga_run.py) into
results/p4_rtl/fpga.csv (part 4 Track A, Task 10). Standard library only.

Columns: family, device, design, n, luts, ffs, dsps, brams, fmax_mhz, fits, note.
  ecp5    LFE5U-85F (the largest ECP5) in CABGA381, speed grade 6 (nextpnr's default), placed and routed by
          nextpnr-ecp5 at a 100 MHz target; luts = TRELLIS_COMB (LUT4 incl. carry halves), dsps = MULT18X18D,
          brams = DP16KD (18 kbit); fmax from nextpnr; fits = nextpnr placed and routed the design.
  xilinx  UltraScale+ (Yosys synth_xilinx -family xcup), resources only, no place and route, so no fmax; luts = LUTs
          used as logic + LUTs used as memory (LUTRAM, SRL), dsps = DSP48E2, brams = RAMB36E2 + RAMB18E2 / 2;
          fits = within the Kria K26 (XCK26) resources, a reference device (no board chosen).
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "hw" / "fpga" / "runs"
OUT = ROOT / "results" / "p4_rtl" / "fpga.csv"
FIELDS = ["family", "device", "design", "n", "luts", "ffs", "dsps", "brams", "fmax_mhz", "fits", "note"]

ECP5_DEVICE = "LFE5U-85F-6 CABGA381"
XILINX_REF = {"device": "XCK26 (Kria K26)", "luts": 117120, "ffs": 234240, "dsps": 1248, "brams": 144}

# LUTs of a SLICEM taken by each Xilinx distributed-RAM / shift-register primitive
LUTRAM_LUTS = {"RAM32X1S": 1, "RAM32X1D": 2, "RAM64X1S": 1, "RAM64X1D": 2, "RAM128X1S": 2, "RAM128X1D": 4,
               "RAM256X1S": 4, "RAM256X1D": 8, "RAM32M": 4, "RAM32M16": 8, "RAM64M": 4, "RAM64M8": 8,
               "SRL16E": 1, "SRLC16E": 1, "SRLC32E": 1}


def parse_nextpnr_report(path) -> dict:
    d = json.loads(Path(path).read_text())
    u = d["utilization"]
    used = {k: int(v["used"]) for k, v in u.items()}
    fmax = min(float(v["achieved"]) for v in d["fmax"].values()) if d.get("fmax") else None
    return {"luts": used.get("TRELLIS_COMB", 0), "ffs": used.get("TRELLIS_FF", 0),
            "dsps": used.get("MULT18X18D", 0), "brams": used.get("DP16KD", 0), "fmax_mhz": fmax}


def yosys_cells(path) -> dict:
    """Cell counts of the top module (fpga_wrap) from a Yosys `stat` printout."""
    cells, inside = {}, False
    for line in Path(path).read_text().splitlines():
        if line.startswith("=== "):
            inside = line.strip() == "=== fpga_wrap ==="
            continue
        m = re.match(r"^\s+(\d+)\s+([A-Za-z_][A-Za-z0-9_$]*)\s*$", line)
        if inside and m and m.group(2) not in ("wires", "cells", "ports", "memories", "processes"):
            cells[m.group(2)] = int(m.group(1))
    return cells


def parse_yosys_stat(path) -> dict:
    c = yosys_cells(path)
    logic = sum(v for k, v in c.items() if re.fullmatch(r"LUT[1-6]", k))
    lutram = sum(v * LUTRAM_LUTS[k] for k, v in c.items() if k in LUTRAM_LUTS)
    ffs = sum(v for k, v in c.items() if k in ("FDRE", "FDSE", "FDCE", "FDPE"))
    brams = c.get("RAMB36E2", 0) + c.get("RAMB18E2", 0) / 2
    return {"luts": logic + lutram, "luts_logic": logic, "lutram": lutram, "ffs": ffs,
            "dsps": c.get("DSP48E2", 0), "brams": brams if brams % 1 else int(brams)}


def xilinx_row(design: str, n: int, r: dict) -> dict:
    fits = all(r[k] <= XILINX_REF[k] for k in ("luts", "ffs", "dsps", "brams"))
    return {"family": "xilinx", "device": XILINX_REF["device"], "design": design, "n": n, "luts": r["luts"],
            "ffs": r["ffs"], "dsps": r["dsps"], "brams": r["brams"], "fmax_mhz": "", "fits": fits,
            "note": f"synth only; {r['lutram']} LUTs as memory"}


def expected_dsps(design: str, n: int) -> int:
    """Multipliers that should map to DSPs: N^2 PEs; the tile adds per lane 4 partial products (int8 path), the
    8 x 8-bit scale-significand product and the 8 x 16-bit significand product (bf16 path)."""
    return n * n + (6 * n if design == "ws_tile" else 0)


def ecp5_row(design: str, n: int, run: Path) -> dict:
    rep = run / "report.json"
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    if meta.get("pnr_rc") == 0 and rep.exists():
        r = parse_nextpnr_report(rep)
        return {"family": "ecp5", "device": ECP5_DEVICE, "design": design, "n": n, **r,
                "fmax_mhz": round(r["fmax_mhz"], 2), "fits": True,
                "note": f"dsp expected {expected_dsps(design, n)}"}
    err = ""
    log = run / "pnr.log"
    if log.exists():
        errs = [ln.strip() for ln in log.read_text(errors="replace").splitlines() if "ERROR" in ln]
        err = errs[0] if errs else ""
    stat = run / "stat.txt"
    c = yosys_cells(stat) if stat.exists() else {}
    return {"family": "ecp5", "device": ECP5_DEVICE, "design": design, "n": n,
            "luts": c.get("LUT4", ""), "ffs": c.get("TRELLIS_FF", ""), "dsps": c.get("MULT18X18D", ""),
            "brams": c.get("DP16KD", ""), "fmax_mhz": "", "fits": False,
            "note": ("does not fit; synth counts; " + err)[:200]}


def main(argv=None) -> list[dict]:
    rows = []
    for run in sorted(RUNS.glob("*_n*")):
        m = re.fullmatch(r"(ecp5|xilinx)_(ws_core|ws_tile)_n(\d+)", run.name)
        if not m:
            continue
        family, design, n = m.group(1), m.group(2), int(m.group(3))
        if family == "ecp5":
            rows.append(ecp5_row(design, n, run))
        elif (run / "stat.txt").exists():
            rows.append(xilinx_row(design, n, parse_yosys_stat(run / "stat.txt")))
        elif (run / "meta.json").exists():
            meta = json.loads((run / "meta.json").read_text())
            rows.append({"family": "xilinx", "device": XILINX_REF["device"], "design": design, "n": n,
                         "luts": "", "ffs": "", "dsps": "", "brams": "", "fmax_mhz": "", "fits": "",
                         "note": f"synthesis stopped (rc {meta.get('synth_rc')}; memory cap of fpga_run.py)"})
    rows.sort(key=lambda r: (r["family"], r["design"], r["n"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(*(r[k] for k in FIELDS[:10]), sep="\t")
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])
