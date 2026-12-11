#!/bin/bash
# Waits (on one CPU) until a file exists, then submits a job: keeps a GPU job from sitting
# idle on a dependency the scheduler cannot express (here: SIDECAR/_hi3k_ready).
#   sbatch rebuttal/cluster/when_ready.sbatch <flag file> <sbatch args...>
#SBATCH --job-name=mr-wait
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=16:00:00
#SBATCH --requeue
##SBATCH --comment=<PREEMPT_COMMENT>   # placeholder: site-specific, pass --comment=$PREEMPT_COMMENT
#SBATCH --output=logs/%x-%j.out
cd $RUN_ROOT/code
flag=$1; shift
until [ -f "$flag" ]; do sleep 120; done
[ -f "$flag.submitted" ] && exit 0  # a requeued waiter must not submit twice
sbatch "$@" && touch "$flag.submitted"
