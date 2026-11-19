#!/usr/bin/env python3
"""Regenerate every part-2 figure from the summary CSVs (host, matplotlib) -> figures/plots/p2/*.{pdf,png}.

  python3 src/p2_alignment/plots/make_all.py

Sources: src/p2_alignment/align_gemms.py compare, validate_stages.py and validate_all.py (alignment, cost model),
src/p2_workloads/analyze_models.py (three-model views), src/p2_dse/realtime.py and dse.py (phases C and D).
"""
import runpy
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
for script in ("p2_alignment/plots/plot_alignment.py", "p2_alignment/plots/plot_cost_model.py",
               "p2_alignment/plots/plot_crossval.py",
               "p2_workloads/plots/plot_models.py", "p2_dse/plots/plot_realtime.py", "p2_dse/plots/plot_dse.py"):
    runpy.run_path(str(SRC / script), run_name="__main__")
