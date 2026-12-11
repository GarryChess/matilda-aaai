#!/bin/bash
# Search grid step 3: element 0-2 = final model seeds 0-2, 3-5 = depth-aware model seeds 0-2.
#   sbatch --account=$SLURM_ACCOUNT -p $PARTITION --comment="$PREEMPT_COMMENT" --requeue \
#          --array=0-5 rebuttal/searchgrid/sg_score.sbatch
#SBATCH --job-name=sg_score
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/sg/%x-%A_%a.out
set -euo pipefail
RUN_ROOT=${RUN_ROOT:-$RUN_ROOT}
cd $RUN_ROOT/code
i=$SLURM_ARRAY_TASK_ID
if [ $i -lt 3 ]; then MODEL=final; SEED=$i; else MODEL=depth; SEED=$((i-3)); fi
MODEL=$MODEL SEED=$SEED OMP_NUM_THREADS=8 $RUN_ROOT/env/venv/bin/python rebuttal/searchgrid/sg_score.py
