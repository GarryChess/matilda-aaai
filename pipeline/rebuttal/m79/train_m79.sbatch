#!/bin/bash
# One m79 training run per array element (line k of runs_m79.txt, comments skipped), from the m79
# root; preemptible, requeued, and train_rb.py resumes from its <=5-min resume state.
#   sbatch --array=0 ... ; sbatch --array=1-6 --dependency=afterok:<parent> rebuttal/m79/train_m79.sbatch
#SBATCH --job-name=m79_train
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=logs/m79/%x-%A_%a.out
set -uo pipefail
cd $RUN_ROOT/m79root
source ../env/venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
line=$(grep -v '^\s*#' rebuttal/m79/runs_m79.txt | grep -v '^\s*$' | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
read -r name envs <<< "$line"
OUT=$RUN_ROOT/runs/$name
mkdir -p "$OUT"
if grep -q '"done": true' "$OUT/log.jsonl" 2>/dev/null; then echo "$name done"; exit 0; fi
echo "$name on $(hostname) restart=${SLURM_RESTART_COUNT:-0} at $(date): $envs"
env OUT_DIR="$OUT" $envs sh -c 'exec python "${SCRIPT:-rebuttal/train_rb.py}"' >> "$OUT/stdout.log" 2>&1
