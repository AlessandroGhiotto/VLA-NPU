#!/usr/bin/env bash
# Lone GEMM jobs of p3b_tiles.txt, 2 at a time, in the torchsim container.
cd /home/ghi/Documents/HPC-PoliMi/3-MDP
grep -v '^\s*\(#\|$\)' configs/pytorchsim/jobs/p3b_tiles.txt | xargs -P 2 -L 1 bash -c 'docker exec torchsim bash -lc "cd /workspace/3-MDP && python3 src/p1_profiling/torchsim_gemm.py --config /workspace/3-MDP/$2 $1 > /dev/null 2>&1"; echo $0 $1 $2 exit $?'
