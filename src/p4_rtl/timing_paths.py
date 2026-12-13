"""Worst setup slack of the routed ws_core at the TT corner, split by path group (part 4 Track A).

  timing_paths.py [--n 4 8 16]  -> results/p4_rtl/timing_paths.csv

Groups (OpenSTA `report_checks -format end` per group, TT liberty files as in power.py, SPEF for N = 4, placement
parasitics for the grt netlists):
  r2r   register to register (the whole tile);
  pe    from a register of the array to a register of the array (u_array/*: the PE's MAC and the neighbour links),
        i.e. the clock the tile would reach if the sequencer's control were registered next to the array;
  in    input port to register;  out   register to output port (20 % of the period as I/O delay, constraint.sdc).
fmax = 1 / (period - slack). Runs one OpenROAD container at a time (power._docker, 5 GB).
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import power as P

OUT = P.ROOT / "results" / "p4_rtl" / "timing_paths.csv"
GROUPS = {"r2r": "-from $regs -to $regs", "pe": "-from $pe -to $pe", "in": "-from [all_inputs] -to $regs",
          "out": "-from $regs -to [all_outputs]"}
_LINE = re.compile(r"^(\S+).*?\s(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+) \((?:VIOLATED|MET)\)", re.M)


def parse_groups(log: str) -> dict:
    """{group: {"endpoint", "slack_ps"}} from the `=== GROUP <name>` sections of the OpenSTA log."""
    out = {}
    for name, body in re.findall(r"=== GROUP (\w+)\n(.*?)(?==== )", log, re.S):
        m = _LINE.search(body)
        if m:
            out[name] = {"endpoint": m.group(1), "slack_ps": float(m.group(4))}
    return out


def fmax_ghz(slack_ps: float, period_ps: float = P.CLOCK_PS) -> float:
    return 1e3 / (period_ps - slack_ps)


def run(n: int) -> list[dict]:
    if n not in P.STAGE:
        P.STAGE[n] = "grt"
    f = P.design_files("ws_core", n)
    libs = " ".join(P._cont(P.LIBDIR / x) for x in P.TT_LIBS + ["fakeregfile_64x64.lib"])
    par = f"read_spef {P._cont(f['spef'])}" if f["spef"] else \
        f"source {P.PLAT}/setRC.tcl; estimate_parasitics -placement"
    checks = "\n".join(f'puts "=== GROUP {g}"\nreport_checks {sel} -path_delay max -format end'
                       for g, sel in GROUPS.items())
    d = P.PWR / "timing"
    d.mkdir(parents=True, exist_ok=True)
    tcl = d / f"ws_core_n{n}.tcl"
    tcl.write_text(f"""foreach l {{{libs}}} {{ read_liberty $l }}
read_db {P._cont(f['odb'])}
read_sdc {P._cont(f['sdc'])}
{par}
set regs [all_registers]
set pe {{}}
foreach c $regs {{ if {{[string match "u_array/*" [get_full_name $c]]}} {{ lappend pe $c }} }}
{checks}
puts "=== END"
""")
    log = P._docker(f"openroad -no_init -exit {P._cont(tcl)}", gb=5.0)
    (d / f"ws_core_n{n}.log").write_text(log)
    return [{"design": "ws_core", "n": n, "stage": f["stage"], "corner": "TT 0.70 V",
             "parasitics": "spef" if f["spef"] else "placement", "group": g, "slack_ps": v["slack_ps"],
             "fmax_ghz": round(fmax_ghz(v["slack_ps"]), 4), "endpoint": v["endpoint"]}
            for g, v in parse_groups(log).items()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", nargs="+", type=int, default=[4, 8, 16])
    a = ap.parse_args(argv)
    rows = [r for n in a.n for r in run(n)]
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
