#!/bin/bash
# Famous-players appendix: famous/fm79_score.py for Matilda on the Maia-3 79M prior (array 0-2:
# runs/m79_W_s{0,1,2}/base_3k.pt); finished positions dirs and part files are skipped on requeue.
#SBATCH --job-name=fm79_score
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/fm/%x-%A_%a.out
R=${RUN_ROOT:?set RUN_ROOT}
cd $R/code
S=$SLURM_ARRAY_TASK_ID
export RUN=fm79_W_s$S INIT=$R/runs/m79_W_s$S/base_3k.pt SEED=$S MODE=eval OUT_DIR=$R/famous/tmp79_$S \
       SIDECAR=fm_sidecar_m79 EVAL_SIDECARS=fm_sidecar_m79 MASK_DIR=data/movehead_cache/fm_masks79 WORKERS=4
mkdir -p $OUT_DIR
$R/env/venv/bin/python famous/fm79_score.py
