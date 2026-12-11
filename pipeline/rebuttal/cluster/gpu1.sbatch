#!/bin/bash
# Several train_rb.py runs packed on ONE preemptible GPU (pack.sh): the 1.7M-param head is
# loader-bound, so packing keeps utilization above the node's auto-cancel threshold.
# Requeued on preemption; every run resumes from its resume state, finished runs are skipped.
#   sbatch --job-name=mr-e1wg --gres=gpu:a100:1 rebuttal/cluster/gpu1.sbatch rebuttal/cluster/runs_e1wg.txt
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@120
##SBATCH --comment=<PREEMPT_COMMENT>   # placeholder: site-specific, pass --comment=$PREEMPT_COMMENT
#SBATCH --output=logs/%x-%j.out
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 WORKERS=6
bash $RUN_ROOT/code/rebuttal/cluster/pack.sh "$1" &
pk=$!
# early preemption notice: only pack.sh's own children (the train_rb.py runs) get TERM and save
trap 'pkill -TERM -P $pk; wait $pk' TERM
wait $pk
