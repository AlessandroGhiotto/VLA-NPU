# Edge NPUs for Vision-Language-Action models

Multidisciplinary Project, MSc in High Performance Computing Engineering, Politecnico di Milano.

*Workload-Driven Exploration of Edge NPU Architectures for Vision-Language-Action (VLA) Models*

A VLA model takes camera images and an instruction, and returns the next movements of a robot. This project asks which small neural processing unit (NPU) can run such a model fast enough on the robot itself. We study five models: SmolVLA, GR00T N1.7, π0.5, RoboDual and TIC-VLA.

## Main results

| Part | Question | Answer |
|---|---|---|
| 1 | Where does the time of SmolVLA go? | In our simulations, 52 to 70% goes to the vision encoder. A small NPU (64×64 array, 51 GB/s) spends about two thirds of the time waiting for the external memory. |
| 2 | What is the smallest NPU that runs a VLA in real time? | With 8-bit numbers and no conversion costs, 2.6 to 7.4 mm² for SmolVLA, GR00T and π0.5 at the pace their authors use. |
| 3 | What changes with realistic number formats and memory? | The formats with evidence on accuracy need a chip about 1.3 times as large. With at most 102.4 GB/s of memory bandwidth and 8 MB of L2, 79 of 121 cases have a solution. One engine is usually smaller than two. |
| 4 | Which idea for a special accelerator is worth building? | None yet: protecting only the dangerous bits and reusing unchanged image areas look promising, but our tests are too weak. |

The areas are for a 7 nm chip and use published constants. The execution times come from a cost model that we checked against the PyTorchSim simulator.

## Where to read

- `briefs/`: one short document per part, and `status.tex` with the current state on one page.
- `report/main/`: the report on parts 1 to 3. `report/background/`: summaries of the papers.
- `presentations/`: the slides, `0` (literature) to `3b` (memory).
- `proposal.md`: the project proposal (in Italian).

These are LaTeX sources; they need TeX Live with `latexmk`. To build one: `cd briefs && latexmk -pdf status.tex`. The report on parts 1 to 3 is also available as a [PDF](https://github.com/AlessandroGhiotto/VLA-NPU/releases/latest/download/report.pdf).

## Folders

| Folder | Content |
|---|---|
| `src/common/` | code shared by all parts, for example how a matrix product is cut into blocks |
| `src/p1_profiling/` | part 1: SmolVLA on the PyTorchSim simulator |
| `src/p2_workloads/`, `src/p2_alignment/`, `src/p2_dse/` | part 2: operations of the five models, checks of the cost model, time limits and search |
| `src/p3_quant/`, `src/p3_mem/` | part 3: number formats, memory hierarchy |
| `src/p4_ideas/`, `src/p4_rtl/`, `hw/` | part 4: bit flips and token reuse, circuit of the array in SystemVerilog |
| `configs/` | simulated NPUs, settings of the models, SCALE-Sim |
| `results/` | summary tables (CSV); the raw simulator logs are not in git |
| `figures/` | `plots/` from the scripts, `tikz/` drawings of the slides, `papers/` figures from the papers |
| `tests/` | unit tests |
| `requirements/`, `patches/` | package versions, our change to SCALE-Sim |

## How to run

`ENVIRONMENT.md` explains the full setup. The searches, the plots and most tests need only `pip install -r requirements/host.txt`. Run everything from the root of the repository.

```bash
# check everything in one command: tests, plots, LaTeX documents (about two minutes, works on a copy)
bash tests/check_all.sh

# only the unit tests (the ones that need other tools are skipped)
python3 -m unittest discover -s tests

# searches of parts 2 and 3, in this order (about 15 minutes). They write the tables in results/:
# if the code did not change, git shows no difference there afterwards
python3 src/p2_dse/realtime.py
python3 src/p2_dse/dse.py
python3 src/p2_dse/bounds.py
python3 src/p2_alignment/dataflows.py
python3 src/p3_quant/dse_quant.py
python3 src/p3_quant/account.py
python3 src/p3_quant/blocking.py
python3 src/p3_mem/dse_mem.py
python3 src/p3_mem/l2_curve.py
python3 src/p3_mem/insights.py

# plots, from the tables in results/
for f in src/*/plots/make_all.py src/p4_ideas/memo_plots.py src/p4_rtl/plots/plot_p4.py; do python3 "$f"; done
```

New simulations need the Docker container of PyTorchSim.
