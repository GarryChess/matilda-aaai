#!/bin/bash
# E4 CPU step: run one python script (args passed through) from code/ on a small preemptible CPU node.
#   sbatch --job-name=allie-rows rebuttal/allie/cpu.sbatch rebuttal/allie/build_rows.py
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --requeue
##SBATCH --comment=<PREEMPT_COMMENT>   # placeholder: site-specific, pass --comment=$PREEMPT_COMMENT
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd $RUN_ROOT/code
source ../env/${VENV:-venv}/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "$* on $(hostname) restart=${SLURM_RESTART_COUNT:-0} at $(date)"
python "$@"
