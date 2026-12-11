#!/bin/bash
# E4 Allie policy-only scoring on one preemptible GPU (requeued on preemption; score_allie.py skips
# finished chunks), then the summary.
#   sbatch --job-name=allie-score --gres=gpu:a100:1 rebuttal/allie/gpu.sbatch
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --requeue
##SBATCH --comment=<PREEMPT_COMMENT>   # placeholder: site-specific, pass --comment=$PREEMPT_COMMENT
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd $RUN_ROOT/code
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 HF_HOME=$RUN_ROOT/env/hf HF_HUB_OFFLINE=1
echo "on $(hostname) restart=${SLURM_RESTART_COUNT:-0} at $(date)"; nvidia-smi -L
../env/allie_venv/bin/python rebuttal/allie/score_allie.py --check
../env/allie_venv/bin/python rebuttal/allie/summarize.py
