#!/bin/bash
# Famous-players appendix: Stockfish 17.1 annotation array (depth 14 / 10 s by default; DEPTH/TIMEOUT_S override) (as rebuttal/cluster/sf_array.sbatch,
# with famous/fm_sf_worker.py so nodes and time per search are recorded). Finished outputs skipped.
#   sbatch --account=$SLURM_ACCOUNT -p $PARTITION --requeue --comment=$PREEMPT_COMMENT --export=ALL --array=0-N famous/fm_sf.sbatch <list>
#SBATCH --job-name=fm_sf
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --output=logs/fm/%x-%A_%a.out
cd ${RUN_ROOT:?set RUN_ROOT}/code
export ENGINE_CMD=$RUN_ROOT/env/sf/17-1/usr/games/stockfish
export DEPTH=${DEPTH:-14} TIMEOUT_S=${TIMEOUT_S:-10} NO_DUAL=1 STOCKFISH_HASH_MB=192 STOCKFISH_THREADS=1 LOG_EVERY=100000
PY=$RUN_ROOT/env/venv/bin/python
n=$SLURM_CPUS_PER_TASK
sed -n "$((SLURM_ARRAY_TASK_ID * n + 1)),$(((SLURM_ARRAY_TASK_ID + 1) * n))p" "$1" |
  xargs -P "$n" -L 1 bash -c 'mkdir -p "$(dirname "$1")"; [ -f "$1" ] || '"$PY"' famous/fm_sf_worker.py "$0" "$1"'
echo "element $SLURM_ARRAY_TASK_ID done at $(date)"
