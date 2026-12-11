#!/bin/bash
# Wave-7 Stockfish annotation as a preemptible array: element k runs task-list lines
# [k*CPUS, (k+1)*CPUS) in parallel, one Stockfish per CPU. Finished outputs are skipped,
# so a requeued element only redoes the files it lost.
#   sbatch --array=0-N rebuttal/cluster/sf_array.sbatch <task list: "task.parquet out.parquet" per line>
#SBATCH --job-name=mr-sf7
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --requeue
##SBATCH --comment=<PREEMPT_COMMENT>   # placeholder: site-specific, pass --comment=$PREEMPT_COMMENT
#SBATCH --output=logs/sf7/%x-%A_%a.out
cd $RUN_ROOT/code
export ENGINE_CMD=$RUN_ROOT/env/sf/17-1/usr/games/stockfish
export DEPTH=14 TIMEOUT_S=10 NO_DUAL=1 STOCKFISH_HASH_MB=192 STOCKFISH_THREADS=1 LOG_EVERY=100000
PY=$RUN_ROOT/env/venv/bin/python
n=$SLURM_CPUS_PER_TASK
sed -n "$((SLURM_ARRAY_TASK_ID * n + 1)),$(((SLURM_ARRAY_TASK_ID + 1) * n))p" "$1" |
  xargs -P "$n" -L 1 bash -c 'mkdir -p "$(dirname "$1")"; [ -f "$1" ] || '"$PY"' rebuttal/cluster/sf_file_worker.py "$0" "$1"'
echo "element $SLURM_ARRAY_TASK_ID done at $(date)"
