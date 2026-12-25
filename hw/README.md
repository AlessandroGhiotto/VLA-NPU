# hw/: part 4a RTL tile

SystemVerilog in `rtl/`, cocotb testbenches in `tb/`, synthesis configs in `syn/`.
Plan: `internal/archive/superpowers/plans/2026-12-12-part4a-tile-revised.md` (local).

## Toolchain (installed 2026-12-03)

| Tool | Version | Where |
|---|---|---|
| OSS CAD Suite | release 2026-12-02 (`oss-cad-suite-linux-x64-20261202.tgz`) | `external/oss-cad-suite/` (gitignored) |
| Verilator | 5.055 devel (rev v5.054-497) | OSS CAD Suite |
| Yosys | 0.71+185 (slang plugin included) | OSS CAD Suite |
| Python | 3.12.2 (host) | `hw/.venv/` (gitignored) |
| cocotb | 2.1.0 | `hw/.venv/` |
| pytest | 9.2.0 | `hw/.venv/` |
| numpy | 2.5.5 | `hw/.venv/` |
| OpenROAD-flow-scripts | `openroad/orfs:latest`, digest `sha256:256680c3b7e7fb37492392cec904c85ea53224dbbd64c2e9b504abd8620e6253` (image created 2026-12-01) | Docker image |

Install from scratch:

```bash
# OSS CAD Suite: download the linux-x64 tgz of a release from
# https://github.com/YosysHQ/oss-cad-suite-build/releases and unpack it in external/
tar xzf oss-cad-suite-linux-x64-20261202.tgz -C external/
python3 -m venv hw/.venv && hw/.venv/bin/pip install "cocotb>=2.0" pytest numpy
docker pull openroad/orfs:latest
```

## Running the RTL tests

```bash
source external/oss-cad-suite/environment   # puts verilator, yosys, gtkwave on PATH
hw/.venv/bin/pytest hw/tb -q                 # every testbench
hw/.venv/bin/pytest hw/tb/test_pe.py -q      # one testbench
```

From the project's test suite (in a shell without `source .../environment`, so that `python3` stays the host
Python; `tests/test_p4_rtl.py` is skipped when `verilator` is not on PATH):

```bash
PATH=$PWD/external/oss-cad-suite/bin:$PATH python3 -m unittest tests.test_p4_rtl -v
```

`source .../environment` also puts the OSS CAD Suite's own `python3` first on PATH. `conftest.run_sim` puts
`hw/.venv/bin` in front of it while building, because Verilator's makefile runs `python3` helper scripts with the
`PYTHONPATH` that cocotb sets for the venv's interpreter; with a different `python3` the helper fails and the build
stops at the link step with undefined `Vtop::...` symbols.

Each testbench file ends with `test_<module>_runner()`, which calls `conftest.run_sim(top, sources, test_module,
parameters, waves)`. Builds go to `hw/build/<top>_<parameters>/`. With `waves=True` Verilator writes a waveform
file into the build directory (open it with `gtkwave`, also in OSS CAD Suite).

## Synthesis (ORFS)

ORFS runs in Docker. Smoke test of the image with its own example design:

```bash
docker run --rm openroad/orfs:latest bash -c \
  "cd /OpenROAD-flow-scripts/flow && make DESIGN_CONFIG=./designs/nangate45/gcd/config.mk"
```

Checked on 2026-12-03 with `--memory 9g --memory-swap 11g --cpus 8`: the flow runs to `6_final.odb`. Inside the
image the tools are on PATH only after `source /OpenROAD-flow-scripts/env.sh` (the `make` flow does this itself).
The image's Yosys is 0.68, which has the `read_slang` SystemVerilog frontend built in (ORFS selects it with
`SYNTH_HDL_FRONTEND=slang`).
