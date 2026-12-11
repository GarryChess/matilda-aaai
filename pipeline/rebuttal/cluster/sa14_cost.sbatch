#!/bin/bash
# Search-allocation probe: timing chunks (eval/alloc_cost_task.py). Elements 0-49: Stockfish 17.1
# (top-k candidate settings, 1,000 positions / 50 chunks); 50-109: Lc0 node budgets in the Lc0
# container (300 positions / 60 chunks). One engine at a time per element, on a dedicated core.
#   sbatch --array=0-109 rebuttal/cluster/sa14_cost.sbatch
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --job-name=mr-sa14-cost
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=04:00:00
#SBATCH --requeue
##SBATCH --comment=<PREEMPT_COMMENT>   # placeholder: site-specific, pass --comment=$PREEMPT_COMMENT
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd $RUN_ROOT/code
R=$RUN_ROOT/runs/sa14_cost; mkdir -p $R
J=$R/jobs.json
k=$SLURM_ARRAY_TASK_ID
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
if [ $k -lt 50 ]; then
  ENGINE_CMD=$RUN_ROOT/env/sf/17-1/usr/games/stockfish \
    ../env/venv/bin/python eval/alloc_cost_task.py sf $J $k 50 $R/sf_$(printf %03d $k).json
else
  i=$((k - 50)); L=$RUN_ROOT/lc0
  # pin the BLAS kernel as the production Lc0 runs did (rebuttal/lc0/run.sbatch); the container's
  # auto-detection falls back to a generic kernel
  if grep -q avx512f /proc/cpuinfo; then export OPENBLAS_CORETYPE=SkylakeX; else export OPENBLAS_CORETYPE=Haswell; fi
  apptainer exec --bind $RUN_ROOT $L/lc0.sif env LC0_CMD="lc0 --weights=/nets/net.pb.gz --backend=blas" \
    python3 eval/alloc_cost_task.py lc0 $J $i 60 $R/lc0_$(printf %03d $i).json
fi
