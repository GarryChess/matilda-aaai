#!/bin/bash
# E4b Allie-Adaptive-Search: NW worker processes share one preemptible GPU (search is batch-1,
# so several processes keep it busy); requeued on preemption, finished chunks are skipped.
# Then the 200-row repeat and the summary.
#   sbatch --job-name=allie-search --gres=gpu:a100:1 rebuttal/allie/search_gpu.sbatch
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --requeue
##SBATCH --comment=<PREEMPT_COMMENT>   # placeholder: site-specific, pass --comment=$PREEMPT_COMMENT
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd $RUN_ROOT/code
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 HF_HOME=$RUN_ROOT/env/hf HF_HUB_OFFLINE=1
NW=${NW:-8}; PY=../env/allie_venv/bin/python
echo "on $(hostname) restart=${SLURM_RESTART_COUNT:-0} at $(date)"; nvidia-smi -L
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 120 & MON=$!
pids=(); for w in $(seq 0 $((NW - 1))); do $PY rebuttal/allie/search_allie.py $w $NW $([ $w = 0 ] && echo --check) & pids+=($!); done
wait "${pids[@]}"
pids=(); for w in 0 1 2 3; do REPEAT=1 $PY rebuttal/allie/search_allie.py $w 4 & pids+=($!); done
wait "${pids[@]}"; kill $MON
$PY rebuttal/allie/search_summary.py
