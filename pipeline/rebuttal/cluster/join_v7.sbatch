#!/bin/bash
# Merged engine sidecar for the rebuttal: the July sf_sidecar plus every finished wave-7
# file -> data/movehead_cache/sf_sidecar_v7. Rerunnable: later runs fold in new files.
#   sbatch rebuttal/cluster/join_v7.sbatch
#SBATCH --job-name=mr-join7
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --requeue
##SBATCH --comment=<PREEMPT_COMMENT>   # placeholder: site-specific, pass --comment=$PREEMPT_COMMENT
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd $RUN_ROOT/code
mkdir -p data/movehead_cache/sf_sidecar_v7
rsync -a --ignore-existing data/movehead_cache/sf_sidecar/ data/movehead_cache/sf_sidecar_v7/
../env/venv/bin/python annotate/join_sf_sidecars.py --src "data/sf_out/wave7/*" --out sf_sidecar_v7
ls data/movehead_cache/sf_sidecar_v7 | wc -l
