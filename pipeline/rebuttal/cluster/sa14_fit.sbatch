#!/bin/bash
# Search-allocation probe: pool the timing chunks, then fit the allocation policies
# (eval/alloc_cost_collect.py, camera/search_alloc_fit.py) on the cluster copies of the row tables.
#   sbatch --dependency=afterok:<cost array> rebuttal/cluster/sa14_fit.sbatch
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --job-name=mr-sa14-fit
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --requeue
##SBATCH --comment=<PREEMPT_COMMENT>   # placeholder: site-specific, pass --comment=$PREEMPT_COMMENT
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd $RUN_ROOT/code
CAM=$RUN_ROOT/camera
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=32
R=$RUN_ROOT/runs/sa14_cost
[ $(ls $R/sf_*.json | wc -l) -eq 50 ] && [ $(ls $R/lc0_*.json | wc -l) -eq 60 ] || { echo "timing chunks incomplete"; exit 1; }
../env/venv/bin/python eval/alloc_cost_collect.py $RUN_ROOT/runs/sa14_cost $CAM
SA_CAMERA=$CAM SA_SQ_GLOB="$RUN_ROOT/runs/sa14_sq_*/rows.parquet" \
  ../env/venv/bin/python camera/search_alloc_fit.py
