#!/bin/bash
# Famous-players appendix: famous/fm_score.py for the 6 frozen checkpoints (array 0-5:
# Matilda e1w_W_s{0,1,2}, no-engine e1w_N_s{0,1,2}); finished positions dirs are skipped on requeue.
#SBATCH --job-name=fm_score
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/fm/%x-%A_%a.out
R=${RUN_ROOT:?set RUN_ROOT}
cd $R/code
A=$SLURM_ARRAY_TASK_ID
ARM=$([ $A -lt 3 ] && echo W || echo N); S=$((A % 3))
export RUN=fm_${ARM}_s$S INIT=$R/runs/e1w_${ARM}_s$S/base_3k.pt SEED=$S MODE=eval OUT_DIR=$R/famous/tmp_$A \
       SIDECAR=fm_sidecar_v8 EVAL_SIDECARS=fm_sidecar_v8 MASK_DIR=data/movehead_cache/fm_masks WORKERS=4
[ $ARM = N ] && export NO_ENGINE=1
mkdir -p $OUT_DIR
$R/env/venv/bin/python famous/fm_score.py
