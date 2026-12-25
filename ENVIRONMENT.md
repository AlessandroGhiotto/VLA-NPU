# Environment

How to rebuild the setup of this project on a new computer. We used a laptop with 15 GB of RAM, Ubuntu and Python 3.12.

## 1. Python on the host

The cost model, the searches, the plots and most tests need only three packages:

```bash
pip install -r requirements/host.txt
```

## 2. Downloaded code and models (`external/`)

Everything we did not write is in `external/`, which is not in git. The part of the table you need depends on what you want to run.

| Folder in `external/` | Source | Version | Needed for |
|---|---|---|---|
| `smolvla_base` | huggingface.co/lerobot/smolvla_base | `d9f33c9` | part 1 simulations, part 4 tests |
| `SCALE-Sim` | github.com/scalesim-project/SCALE-Sim | `9f98c43` + our patch | comparison of the two simulators |
| `PyTorchSim` | github.com/PSAL-POSTECH/PyTorchSim | `509f425` | only for reading: the container has its own copy |
| `openpi` | github.com/Physical-Intelligence/openpi | `215abfb` | settings of π0.5 |
| `Isaac-GR00T` | github.com/NVIDIA/Isaac-GR00T | `c56f541` | recording GR00T N1.7 |
| `RoboDual` | github.com/OpenDriveLab/RoboDual | `0fd80c6` | settings of RoboDual |
| `robodual-generalist` | huggingface.co/qwbu/RoboDual-OpenVLA-Generalist | `aa216e2`, no weights | settings of RoboDual |
| `openvla-7b` | huggingface.co/openvla/openvla-7b | `47a0ec7`, no weights | settings of RoboDual |
| `TIC-VLA` | github.com/ucla-mobility/TIC-VLA | `main` on 2026-11-20, only `ticvla/`, `configs/`, `DynaNav/ticvla.py` | settings of TIC-VLA |
| `internvl3-1b` | huggingface.co/OpenGVLab/InternVL3-1B | `4415a3b`, no weights | settings of TIC-VLA |
| `cacti` | github.com/HewlettPackard/cacti | `1ffd8df`, compiled with `make` | memory area and energy, part 4 |
| `oss-cad-suite` | github.com/YosysHQ/oss-cad-suite-build | release 2026-12-02 | circuit simulation and synthesis, part 4 (see `hw/README.md`) |

For a repository:

```bash
git clone https://github.com/scalesim-project/SCALE-Sim.git external/SCALE-Sim
git -C external/SCALE-Sim checkout 9f98c43
```

SCALE-Sim also needs our patch, which lets the array load the next weights while it computes, as PyTorchSim does:

```bash
git -C external/SCALE-Sim apply ../../patches/scalesim_dbws.patch
```

For a model on Hugging Face (add `--exclude "*.safetensors"` when the table says "no weights"):

```bash
hf download lerobot/smolvla_base --revision d9f33c9 --local-dir external/smolvla_base
```

## 3. Virtual environments

The tools need different versions of the same packages, so each one has its own environment:

| Environment | Packages | Used by |
|---|---|---|
| `external/SCALE-Sim/.venv` | `requirements/scalesim.txt` | `src/common/scalesim_run.py`, which starts it by itself |
| `external/venv-p2` | `requirements/venv-p2.txt` | `src/p2_workloads/record_*.py`, `tests/test_p3_fakequant.py` |
| `external/venv-p4` | `requirements/venv-p4.txt` | `src/p4_ideas/`, `src/p4_rtl/dump_tiles.py`, `tests/test_p4_ideas_torch.py` |
| `hw/.venv` | `requirements/hw.txt` | test benches in `hw/tb` |

```bash
python3 -m venv external/venv-p2
external/venv-p2/bin/pip install -r requirements/venv-p2.txt
```

## 4. PyTorchSim (Docker container)

Run this from the root of the repository. It needs the NVIDIA container toolkit only because of `--gpus all`.

```bash
docker run -it --ipc=host --gpus all --name torchsim \
  -v "$(pwd)":/workspace/3-MDP -w /workspace/PyTorchSim \
  ghcr.io/psal-postech/torchsim-ci:v1.1.0 bash
# inside the container:
pip install "lerobot[smolvla]==0.4.4"
```

- `-v "$(pwd)":/workspace/3-MDP` shows this repository inside the container. The simulation configs contain this path.
- The simulator itself is in `/workspace/PyTorchSim`, inside the image, at commit `f595cef`.
- Simulations can use all the memory of the laptop and freeze it. Set the limits before the first run:

```bash
docker update --memory 9g --memory-swap 11g --cpus 8 torchsim
```

One layer of SmolVLA, as a test:

```bash
docker start torchsim
docker exec torchsim bash -lc 'cd /workspace/3-MDP && python src/p1_profiling/torchsim_smolvla.py vlm_layer --mode timing'
python3 src/common/parse_togsim.py          # -> results/timing_heuristic/torchsim/phase_summary.csv
```

The layers are `patch_embed connector vision_layer vlm_layer expert_self_layer expert_cross_layer`. Run one at a time. `--mode check` compares the NPU with the CPU, but `vision_layer` does not fit in memory with it.

## 5. Settings of the laptop

### Swap file of 16 GB

```bash
sudo swapoff /swapfile 2>/dev/null
sudo rm -f /swapfile
sudo touch /swapfile
sudo chattr +C /swapfile
sudo dd if=/dev/zero of=/swapfile bs=1M count=16384 status=progress
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab   # keep it after a restart
```

### No core dumps

When many simulations crash together, saving their memory to disk freezes the laptop. This turns the saving off for every program:

```bash
sudo mkdir -p /etc/systemd/coredump.conf.d && printf '[Coredump]\nStorage=none\nProcessSizeMax=0\n' | sudo tee /etc/systemd/coredump.conf.d/no-dumps.conf
```

It works immediately. To undo it: `sudo rm /etc/systemd/coredump.conf.d/no-dumps.conf`.
