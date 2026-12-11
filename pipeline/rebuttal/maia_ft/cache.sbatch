#!/bin/bash
# E3-6 prep on a preemptible CPU node: input cache (resumable per shard) -> alignment check
# -> CPU smoke of train_ft.py. The alignment result is written to cache/maia_ft/checks/.
#   sbatch --job-name=mft-cache rebuttal/maia_ft/cache.sbatch
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --requeue
##SBATCH --comment=<PREEMPT_COMMENT>   # placeholder: site-specific, pass --comment=$PREEMPT_COMMENT
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
R=$RUN_ROOT
cd $R/code
source ../env/venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 PYTHONPATH=$R/env/maia_venv/site CACHE=$R/cache/maia_ft
echo "on $(hostname) restart=${SLURM_RESTART_COUNT:-0} at $(date)"
WORKERS=$SLURM_CPUS_PER_TASK python rebuttal/maia_ft/build_cache.py || exit 1
OMP_NUM_THREADS=8 N=350 python rebuttal/maia_ft/check_align.py; echo "align exit=$?"
rm -rf $R/runs/maia_ft_smoke
OMP_NUM_THREADS=32 OUT_DIR=$R/runs/maia_ft_smoke SMOKE=2 BS=64 EPOCHS=2 WARM=5 SUB=1 \
  python rebuttal/maia_ft/train_ft.py > $R/logs/maia_ft_smoke.log 2>&1; echo "smoke exit=$?"
grep -c . $R/runs/maia_ft_smoke/log.jsonl; tail -c 600 $R/runs/maia_ft_smoke/log.jsonl
