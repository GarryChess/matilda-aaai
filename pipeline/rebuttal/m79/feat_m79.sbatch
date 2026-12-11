#!/bin/bash
# Maia-3 79M featurization (item 3 of the camera-ready audit): element k runs work-list lines
# [k*CPUS, (k+1)*CPUS), one featurize_m79.py per CPU; finished shards are skipped, so a requeued
# element redoes only what it lost.
#   sbatch --array=0-N rebuttal/m79/feat_m79.sbatch ../m79_featlist.txt
#SBATCH --job-name=m79_feat
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/m79/%x-%A_%a.out
R=$RUN_ROOT
cd $R/code
export HF_HOME=$R/env/hf_maia HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MAIA_MODEL=79m
export PYTHONPATH=$R/env/maia_venv/site:$R/code/lib:$R/env/hf_site
n=$SLURM_CPUS_PER_TASK
sed -n "$((SLURM_ARRAY_TASK_ID * n + 1)),$(((SLURM_ARRAY_TASK_ID + 1) * n))p" "$1" |
  xargs -P "$n" -L 1 bash -c '[ -f "$1" ] || '"$R"'/env/venv/bin/python rebuttal/m79/featurize_m79.py "$0" "$@"'
echo "element $SLURM_ARRAY_TASK_ID done at $(date)"
