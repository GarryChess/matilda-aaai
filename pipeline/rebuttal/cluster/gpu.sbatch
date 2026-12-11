#!/bin/bash
# sbatch --job-name=mr-e1 --gres=gpu:2 --cpus-per-task=64 --mem=320G --time=24:00:00 \
#        rebuttal/cluster/gpu.sbatch rebuttal/cluster/runs_e1.txt
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --nodes=1
#SBATCH --constraint='h200|h100|b200'
#SBATCH --output=logs/%x-%j.out
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
bash $RUN_ROOT/code/rebuttal/cluster/pack.sh "$1"
