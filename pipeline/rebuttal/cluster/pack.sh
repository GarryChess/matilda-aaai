#!/bin/bash
# Run several train_rb.py processes in one Slurm job, round-robin over the job's GPUs
# (small models: packing keeps GPU utilisation above the cluster's auto-cancel threshold).
#   pack.sh <runs file>   each line: <run name> <ENV=VAL ...>   (# comments ok)
# Each run writes to $RUNS/<run name>/ (log.jsonl, checkpoints, eval dumps, stdout.log).
set -uo pipefail
RUNS=$RUN_ROOT/runs
cd $RUN_ROOT/code
source $RUN_ROOT/env/venv/bin/activate
NG=$(nvidia-smi -L | wc -l)
echo "job ${SLURM_JOB_ID:-local} on $(hostname) with $NG GPU(s) at $(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
i=0; pids=()
while read -r name envs; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  mkdir -p "$RUNS/$name"
  if grep -q '"done": true' "$RUNS/$name/log.jsonl" 2>/dev/null; then echo "skip $name (done)"; continue; fi
  echo "start $name on GPU $((i % NG)): $envs"
  env CUDA_VISIBLE_DEVICES=$((i % NG)) OUT_DIR="$RUNS/$name" $envs \
      python rebuttal/train_rb.py > "$RUNS/$name/stdout.log" 2>&1 &
  pids+=($!); i=$((i + 1))
done < "$1"
# GPU utilisation trace for the whole job
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 60 \
    > "$RUN_ROOT/logs/gpu-${SLURM_JOB_ID:-local}.csv" &
smi=$!
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
kill $smi 2>/dev/null
echo "all runs finished at $(date) rc=$rc"
exit $rc
