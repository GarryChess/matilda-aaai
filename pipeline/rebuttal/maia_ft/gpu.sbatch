#!/bin/bash
# E3-6 Maia-3 fine-tune on one preemptible GPU; requeued on preemption, train_ft.py resumes
# from OUT_DIR/resume.pt (saved every CKPT_MIN and on SIGTERM).
#   sbatch --job-name=mft-s0 --gres=gpu:a100:1 rebuttal/maia_ft/gpu.sbatch maia_ft_s0 SEED=0
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@120
##SBATCH --comment=<PREEMPT_COMMENT>   # placeholder: site-specific, pass --comment=$PREEMPT_COMMENT
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
R=$RUN_ROOT
cd $R/code
source ../env/venv/bin/activate
name=$1; shift
OUT=$R/runs/$name; mkdir -p $OUT
if grep -q '"done": true' $OUT/log.jsonl 2>/dev/null; then echo "$name done"; exit 0; fi
echo "$name on $(hostname) restart=${SLURM_RESTART_COUNT:-0} at $(date): $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTHONPATH=$R/env/maia_venv/site CACHE=$R/cache/maia_ft
env OUT_DIR=$OUT "$@" python rebuttal/maia_ft/train_ft.py >> $OUT/stdout.log 2>&1 &
pid=$!
trap 'kill -TERM $pid; wait $pid' TERM
wait $pid
