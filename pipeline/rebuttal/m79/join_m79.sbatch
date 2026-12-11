#!/bin/bash
# m79 sidecar join as array tasks (item 3 of the camera-ready audit): element i joins the shards
# with index % N == i of the splits given; finished, loadable sidecars are skipped.
#   sbatch --array=0-23 rebuttal/m79/join_m79.sbatch style_support 24
#SBATCH --job-name=m79_join
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/m79/%x-%A_%a.out
R=$RUN_ROOT; cd $R/code
$R/env/venv/bin/python rebuttal/m79/join_m79.py --splits "$1" --mod $SLURM_ARRAY_TASK_ID --of "$2"
