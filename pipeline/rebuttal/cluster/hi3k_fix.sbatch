#!/bin/bash
# Corrected hi3k, step 2: Stockfish tasks for the re-featurized hi3k candidates (strict-clean
# rows) -> annotation array -> join into SIDECAR (stage "join", after the array) -> mark
# SIDECAR/_hi3k_ready so E1' may use hi3k. Submit after the hi3k re-featurization elements.
#   sbatch --dependency=afterok:<feat>_[0-32] rebuttal/cluster/hi3k_fix.sbatch sf_sidecar_v8
#SBATCH --job-name=mr-hi3kfix
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
##SBATCH --comment=<PREEMPT_COMMENT>   # placeholder: site-specific, pass --comment=$PREEMPT_COMMENT
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
R=$RUN_ROOT; SC=$1; STAGE=${2:-tasks}
cd $R/code; PY=../env/venv/bin/python
if [ "$STAGE" = tasks ]; then
  $PY rebuttal/cluster/build_tasks_all.py --out data/sf_tasks/wave8 --splits hi3k_support,hi3k_query,hi3k_heldout --npz-suffix _m3fix --all
  ls data/sf_tasks/wave8/*/task_*.parquet | sed 's|.*/wave8/\(.*\)$|'"$R"'/code/data/sf_tasks/wave8/\1 '"$R"'/code/data/sf_out/wave8/\1|' > $R/sf8_tasklist.txt
  n=$(wc -l < $R/sf8_tasklist.txt)
  S=$(sbatch --parsable --job-name=mr-sf8 --array=0-$(( (n+15)/16 - 1 )) rebuttal/cluster/sf_array.sbatch $R/sf8_tasklist.txt)
  sbatch --dependency=afterany:$S rebuttal/cluster/hi3k_fix.sbatch $SC join
  echo "tasks=$n sf=$S"
else
  missing=$(awk '{print $2}' $R/sf8_tasklist.txt | while read f; do [ -f "$f" ] || echo x; done | wc -l)
  [ "$missing" = 0 ] || { echo "missing $missing wave-8 outputs"; exit 1; }
  $PY annotate/join_sf_sidecars.py --src "data/sf_out/wave8/*" --out $SC
  touch data/movehead_cache/$SC/_hi3k_ready; echo ready
fi
