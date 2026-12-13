"""Accumulator-buffer SRAM with CACTI 7 (part 4 Track A, Task 13). Reported only.

  sram.py [--n 4 8 16 32 64]   -> results/p4_rtl/sram.csv

The tile's acc_buf holds M_MAX = 64 words of N x 32 bits with one read and one write port per cycle. CACTI 7
(github.com/HewlettPackard/cacti, cloned and built into external/cacti if missing) models it as a scratch RAM
("ram" type, direct mapped, block = one word, 1 read + 1 write port, itrs-hp cells and periphery, objective
weighting dynamic energy and area equally). The released CACTI 7 accepts nodes down to 22 nm (its 16 nm branch is
commented out in parameter.cc), so the model runs at 22 nm and is scaled to 7 nm (the ASAP7 logic node):
  area   x 0.027 / 0.092 (high-density 6T bitcell, TSMC N7 0.027 um^2 vs Intel 22 nm 0.092 um^2)
  energy x (7 / 22) x (0.7 / 0.8)^2 (C proportional to the feature size, CACTI's 22 nm hp Vdd 0.8 V vs 0.7 V)
These factors are first-order; the scaled numbers are an estimate, not a 7 nm model.
Two rows per N > 8: one RAM of N x 32 bits (banks = 1; CACTI's cycle time passes 1 ns at N = 64) and BANK_BITS-wide
banks side by side (banks = N x 32 / 256, the N = 8 RAM repeated; all banks are read and written together).
"""
from __future__ import annotations

import csv
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACTI = ROOT / "external" / "cacti"
OUT = ROOT / "results" / "p4_rtl" / "sram.csv"
RUNS = ROOT / "hw" / "syn" / "runs" / "cacti"
FIELDS = ["n", "words", "bits", "banks", "node_nm", "area_mm2", "read_pj", "write_pj", "leak_mw", "cycle_ns",
          "area_mm2_7nm", "read_pj_7nm", "write_pj_7nm", "scale_note"]
AREA_7NM = 0.027 / 0.092
VDD = {22: 0.8, 7: 0.7}
SCALE_NOTE = "CACTI 7 at 22 nm; area x bitcell ratio 0.027/0.092, energy x (7/22)(0.7/0.8)^2"
BANK_BITS = 256


def banked(bank: dict, n: int) -> dict:
    """n x 32 bits as identical BANK_BITS-wide banks (the row of one bank, from run_one)."""
    k = n * 32 // bank["bits"]
    r = dict(bank, n=n, bits=n * 32, banks=k)
    for key in ("area_mm2", "read_pj", "write_pj", "leak_mw"):
        r[key] = bank[key] * k
    return r


def ensure_cacti() -> Path:
    exe = CACTI / "cacti"
    if not exe.exists():
        if not CACTI.exists():
            subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/HewlettPackard/cacti.git",
                                   str(CACTI)])
        subprocess.check_call(["make", "-j4"], cwd=CACTI, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return exe


def config_text(template: Path, n: int, words: int = 64, node_nm: int = 22) -> str:
    word_bytes = n * 32 // 8
    sub = {
        r"^-size \(bytes\) .*": f"-size (bytes) {words * word_bytes}",
        r"^-block size \(bytes\) .*": f"-block size (bytes) {word_bytes}",
        r"^-associativity .*": "-associativity 1",
        r"^-read-write port .*": "-read-write port 0",
        r"^-exclusive read port .*": "-exclusive read port 1",
        r"^-exclusive write port .*": "-exclusive write port 1",
        r"^-technology \(u\) .*": f"-technology (u) {node_nm / 1000:.3f}",
        r"^-output/input bus width .*": f"-output/input bus width {n * 32}",
        r'^-cache type "cache"': '-cache type "ram"',
        r"^-design objective \(weight delay, dynamic power, leakage power, cycle time, area\) .*":
            "-design objective (weight delay, dynamic power, leakage power, cycle time, area) 0:50:0:0:50",
    }
    lines = []
    for ln in Path(template).read_text().splitlines():
        for pat, rep in sub.items():
            if re.match(pat, ln):
                ln = rep
                break
        lines.append(ln)
    return "\n".join(lines) + "\n"


def parse_cacti(path) -> dict:
    t = Path(path).read_text()

    def num(label):
        m = re.search(re.escape(label) + r"\s*:?\s*([-\d.eE+]+)", t)
        if not m:
            raise ValueError(f"{label} not in {path}")
        return float(m.group(1))
    return {"bytes": int(num("Total cache size (bytes):")), "node_nm": int(num("Technology size (nm):")),
            "read_pj": num("Total dynamic read energy per access (nJ):") * 1e3,
            "write_pj": num("Total dynamic write energy per access (nJ):") * 1e3,
            "leak_mw": num("Total leakage power of a bank (mW):"),
            "area_mm2": num("Data array: Area (mm2):"), "cycle_ns": num("Cycle time (ns):")}


def scale(r: dict, node_nm: int) -> dict:
    assert node_nm == 22, "scaling factors are for 22 nm"
    e = (7 / node_nm) * (VDD[7] / VDD[node_nm]) ** 2
    return {"area_mm2_7nm": r["area_mm2"] * AREA_7NM, "read_pj_7nm": r["read_pj"] * e,
            "write_pj_7nm": r["write_pj"] * e}


def run_one(n: int, words: int = 64, node_nm: int = 22) -> dict:
    exe = ensure_cacti()
    RUNS.mkdir(parents=True, exist_ok=True)
    cfg = RUNS / f"acc_n{n}.cfg"
    out = RUNS / f"acc_n{n}.out"
    cfg.write_text(config_text(CACTI / "cache.cfg", n, words, node_nm))
    with open(out, "w") as f:
        subprocess.check_call([str(exe), "-infile", str(cfg)], cwd=CACTI, stdout=f, stderr=subprocess.STDOUT)
    r = parse_cacti(out)
    return {"n": n, "words": words, "bits": n * 32, "banks": 1, **{k: r[k] for k in ("node_nm", "area_mm2",
            "read_pj", "write_pj", "leak_mw", "cycle_ns")}, **scale(r, node_nm), "scale_note": SCALE_NOTE}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", nargs="+", type=int, default=[4, 8, 16, 32, 64])
    a = ap.parse_args(argv)
    rows = [run_one(n) for n in a.n]
    bank = run_one(BANK_BITS // 32)
    for n in a.n:
        if n * 32 > BANK_BITS:
            b = banked(bank, n)
            rows.append({**b, **scale(b, b["node_nm"])})
    rows.sort(key=lambda r: (r["n"], r["banks"]))
    for r in rows:
        for k, v in r.items():
            if isinstance(v, float):
                r[k] = round(v, 6)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(*(r[k] for k in FIELDS[:-1]), sep="\t")
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])
