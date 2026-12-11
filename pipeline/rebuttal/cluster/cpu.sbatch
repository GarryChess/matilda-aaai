#!/bin/bash
# One train_rb.py run (or SCRIPT=... from the runs line) per array element, on preemptible CPU nodes (requeued on preemption;
# train_rb.py resumes from its last resume state). Line k of the runs file = element k.
#   sbatch --job-name=mr-e1 --array=0-6 rebuttal/cluster/cpu.sbatch rebuttal/cluster/runs_e1.txt
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --requeue
##SBATCH --comment=<PREEMPT_COMMENT>   # placeholder: site-specific, pass --comment=$PREEMPT_COMMENT
#SBATCH --output=logs/%x-%A_%a.out
set -uo pipefail
cd $RUN_ROOT/code
source ../env/venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
line=$(grep -v '^\s*#' "$1" | grep -v '^\s*$' | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
read -r name envs <<< "$line"
OUT=$RUN_ROOT/runs/$name
mkdir -p "$OUT"
if grep -q '"done": true' "$OUT/log.jsonl" 2>/dev/null; then echo "$name done"; exit 0; fi
echo "$name on $(hostname) restart=${SLURM_RESTART_COUNT:-0} at $(date): $envs"
env OUT_DIR="$OUT" $envs sh -c 'exec python "${SCRIPT:-rebuttal/train_rb.py}"' >> "$OUT/stdout.log" 2>&1
