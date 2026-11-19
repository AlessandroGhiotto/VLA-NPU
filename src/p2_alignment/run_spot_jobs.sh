#!/usr/bin/env bash
# Run PyTorchSim spot-check jobs (src/p2_alignment/spot_layers.py) in parallel inside the torchsim container, each
# followed by its instruction-level replay (src/p1_profiling/replay_trace.py, per-class attribution).
#   bash src/p2_alignment/run_spot_jobs.sh <jobs.txt> <status.log> [parallelism=2]
# Each line of jobs.txt: <layer>[:fp16] <config.yml>. Output: results/<config stem>/p2_spot/<layer>[_fp16]/.
# Same host-memory watchdog as src/p1_profiling/run_jobs.sh (kills the queue below $MIN_AVAIL_MB, default 1500).
set -u
jobs=$1; status=$2; par=${3:-2}
cd /workspace/3-MDP
: > "$status"
( while sleep 5; do
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$avail" -lt "${MIN_AVAIL_MB:-1500}" ]; then
      echo "WATCHDOG host MemAvailable ${avail} MB: killing simulations" >> "$status"
      pkill -f spot_layers.py; pkill -f replay_trace.py; pkill -x Simulator; pkill -x xargs; exit
    fi
  done ) &
wd=$!
run() {
  spec=$1; config=$2; status=$3
  layer=${spec%%:*}; dtype=fp32; [ "$spec" != "$layer" ] && dtype=${spec#*:}
  name=$layer; [ "$dtype" != fp32 ] && name=${layer}_$dtype
  dir=results/$(basename "$config" .yml)/p2_spot/$name
  start=$(date +%s)
  rm -rf "$dir"
  timeout 3h python src/p2_alignment/spot_layers.py "$layer" --config "$config" --dtype "$dtype" > /dev/null 2>&1
  rc=$?
  if [ $rc = 0 ]; then
    timeout 3h python src/p1_profiling/replay_trace.py "$dir" > "$dir/replay_summary.txt" 2>&1
    rr=$?
  else
    rr=-
  fi
  echo "$name $(basename "$config" .yml) exit $rc replay $rr $(( $(date +%s) - start ))s" >> "$status"
}
export -f run
grep -v '^\s*\(#\|$\)' "$jobs" | xargs -P "$par" -L 1 bash -c 'run "$0" "$1" '"$status"
kill $wd 2>/dev/null
echo ALL_DONE >> "$status"
