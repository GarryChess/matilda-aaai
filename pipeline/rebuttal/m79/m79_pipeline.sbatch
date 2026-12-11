#!/bin/bash
# m79 pipeline driver (item 3 of the camera-ready audit), one CPU, idempotent stages:
#   post_feat : merge part shards; if any featurization output is missing, resubmit those lines
#               and itself; else build Stockfish tasks (79M candidates), submit the depth-14 array
#               and itself as post_sf.
#   post_sf   : if any task output is missing, resubmit those and itself; else join the m79
#               sidecar, write the prior sanity check, set up the m79 root, submit the parent run
#               and the six chain runs (afterok:parent).
#   sbatch --dependency=afterany:<feat array> rebuttal/m79/m79_pipeline.sbatch post_feat
#SBATCH --job-name=m79_pipe
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/m79/%x-%j.out
set -uo pipefail
R=$RUN_ROOT; cd $R/code; PY=$R/env/venv/bin/python
SB="sbatch --parsable --account=$SLURM_ACCOUNT -p $PARTITION --requeue"
CM="--comment=$PREEMPT_COMMENT"
STAGE=$1
if [ "$STAGE" = post_feat ]; then
  for f in $(grep -- "--part" ../m79_featlist.txt | awk '{print $2}' | sort -u); do
    [ -f "$f" ] || { ls ${f%.npz}.p*of16.npz >/dev/null 2>&1 && [ $(ls ${f%.npz}.p*of16.npz | wc -l) = 16 ] && $PY rebuttal/m79/merge_parts_m79.py $f 16; }
  done
  awk '{print $2}' ../m79_featlist.txt | sort -u | while read f; do [ -f "$f" ] || echo "$f"; done > ../m79_feat_missing.txt
  if [ -s ../m79_feat_missing.txt ]; then
    grep -F -f ../m79_feat_missing.txt ../m79_featlist.txt > ../m79_featlist_retry.txt
    n=$(( ($(wc -l < ../m79_featlist_retry.txt)+15)/16 - 1 ))
    F=$($SB "$CM" --array=0-$n%200 rebuttal/m79/feat_m79.sbatch ../m79_featlist_retry.txt)
    $SB "$CM" --dependency=afterany:$F rebuttal/m79/m79_pipeline.sbatch post_feat
    echo "retry featurization: $(wc -l < ../m79_feat_missing.txt) shards, job $F"; exit 0
  fi
  echo style_query hi2800_query hi3k_query hi3k_support hi2800_support base_extra style_support | tr " " "\n" |
    xargs -P 7 -I{} $PY rebuttal/m79/build_tasks_m79.py --splits {} --out data/sf_tasks/m79/_{}
  mkdir -p data/sf_tasks/m79
  for s in style_query hi2800_query hi3k_query hi3k_support hi2800_support base_extra style_support; do
    rm -rf data/sf_tasks/m79/$s; mv data/sf_tasks/m79/_$s/$s data/sf_tasks/m79/$s
    cat data/sf_tasks/m79/_$s/overlap.json > data/sf_tasks/m79/overlap_$s.json; rm -rf data/sf_tasks/m79/_$s
  done
  ls data/sf_tasks/m79/*/task_*.parquet | awk '{o=$1; sub("/sf_tasks/","/sf_out/",o); print "'"$R"'/code/"$1, "'"$R"'/code/"o}' > ../m79_sftasks.txt
  n=$(( ($(wc -l < ../m79_sftasks.txt)+15)/16 - 1 ))
  S=$($SB "$CM" --job-name=m79_sf -o $R/logs/m79/m79_sf-%A_%a.out --array=0-$n%250 rebuttal/cluster/sf_array.sbatch ../m79_sftasks.txt)
  $SB "$CM" --dependency=afterany:$S rebuttal/m79/m79_pipeline.sbatch post_sf
  echo "tasks=$(wc -l < ../m79_sftasks.txt) sf=$S"
elif [ "$STAGE" = post_sf ]; then
  awk '{print $2}' ../m79_sftasks.txt | while read f; do [ -f "$f" ] || echo x; done | wc -l > ../m79_sf_missing.txt
  if [ "$(cat ../m79_sf_missing.txt)" != 0 ]; then
    awk '{ if (system("test -f " $2) != 0) print }' ../m79_sftasks.txt > ../m79_sftasks_retry.txt
    n=$(( ($(wc -l < ../m79_sftasks_retry.txt)+15)/16 - 1 ))
    S=$($SB "$CM" --job-name=m79_sf -o $R/logs/m79/m79_sf-%A_%a.out --array=0-$n%250 rebuttal/cluster/sf_array.sbatch ../m79_sftasks_retry.txt)
    $SB "$CM" --dependency=afterany:$S rebuttal/m79/m79_pipeline.sbatch post_sf
    echo "retry sf: $(wc -l < ../m79_sftasks_retry.txt) tasks, job $S"; exit 0
  fi
  echo style_query hi2800_query hi3k_query hi3k_support hi2800_support base_extra style_support | tr " " "\n" |
    xargs -P 7 -I{} $PY rebuttal/m79/join_m79.py --splits {}
  $PY rebuttal/m79/prior_check_m79.py > ../m79_prior_check.txt 2>&1
  bash rebuttal/m79/setup_root.sh
  P=$($SB "$CM" --array=0 rebuttal/m79/train_m79.sbatch)
  A=$($SB "$CM" --array=1-6 --dependency=afterok:$P rebuttal/m79/train_m79.sbatch)
  echo "parent=$P arms=$A"
fi
