#!/bin/bash
# Search grid step 2 as a Slurm array: element i runs chunk i (idempotent, requeue-safe).
#   sbatch --account=$SLURM_ACCOUNT -p $PARTITION --comment="$PREEMPT_COMMENT" --requeue \
#          --array=0-<chunks-1> rebuttal/searchgrid/sg_search.sbatch
#SBATCH --job-name=sg_search
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=02:00:00
#SBATCH --output=logs/sg/%x-%A_%a.out
set -euo pipefail
RUN_ROOT=${RUN_ROOT:-$RUN_ROOT}
cd $RUN_ROOT/code
i=$(printf "%05d" $SLURM_ARRAY_TASK_ID)
ENGINE_CMD=$RUN_ROOT/env/sf/17-1/usr/games/stockfish $RUN_ROOT/env/venv/bin/python \
  rebuttal/searchgrid/sg_search.py data/sg/tasks/chunk_$i.parquet data/sg/out/chunk_$i.parquet
