#!/bin/bash
# Over-the-board (OTB) test, Phase B driver (paper: supplement "Over-the-board games"; numbers.json
# `otb`). Run from code/ on the cluster after otb_positions.py has written data/positions/otb_*_*:
#   stage feat   (login node): featurization list -> feat_array.sbatch; then submits stage post
#   stage post   (job, after featurization): masks, then one task-file job per folder (array of 10)
#   stage submit (job, after the task files): the annotation array, the sidecar join, the 6 scoring
#                runs and the summary, each dependent on the previous (afterok).
# Every step is idempotent (finished outputs are skipped), so a requeued element redoes only its
# lost files. Accounts/partition: the camera-ready flags.
#   bash otb/otb_chain.sh feat
set -uo pipefail
R=$RUN_ROOT
cd $R/code
P=$R/env/venv/bin/python
SB="sbatch --parsable --account=$SLURM_ACCOUNT -p $PARTITION --requeue --comment=$PREEMPT_COMMENT"
L=$R/otb/lists
mkdir -p $R/logs/otb
case "${1:-feat}" in
feat)
  $P otb/otb_tasks.py feat .
  N=$(wc -l < $L/feat.txt); E=$(( (N + 15) / 16 - 1 ))
  J1=$($SB --job-name=otb_feat --array=0-$E --output=$R/logs/otb/%x-%A_%a.out rebuttal/cluster/feat_array.sbatch $L/feat.txt)
  J2=$($SB --dependency=afterok:$J1 --job-name=otb_post -c 4 --mem=32G -t 4:00:00 --output=$R/logs/otb/%x-%j.out \
        --wrap "cd $R/code && bash otb/otb_chain.sh post")
  echo "feat array $J1 ($N shards), post $J2" ;;
post)
  $P otb/otb_tasks.py masks . || exit 1
  J=$($SB --job-name=otb_tasks --array=0-9 -c 1 --mem=16G -t 4:00:00 --output=$R/logs/otb/%x-%A_%a.out \
        --wrap "cd $R/code && D=\$(ls -d data/positions/otb_*_* | xargs -n1 basename | sort | sed -n \$((SLURM_ARRAY_TASK_ID+1))p) && $P otb/otb_tasks.py tasks . \$D")
  $SB --dependency=afterok:$J --job-name=otb_submit -c 1 --mem=4G -t 0:30:00 --output=$R/logs/otb/%x-%j.out \
        --wrap "cd $R/code && bash otb/otb_chain.sh submit" ;;
submit)
  $P otb/otb_tasks.py list . || exit 1
  N=$(wc -l < $L/sf.txt); E=$(( (N + 15) / 16 - 1 ))
  J3=$($SB --job-name=otb_sf --array=0-$E --output=$R/logs/otb/%x-%A_%a.out rebuttal/cluster/sf_array.sbatch $L/sf.txt)
  J4=$($SB --dependency=afterok:$J3 --job-name=otb_join -c 2 --mem=32G -t 2:00:00 --output=$R/logs/otb/%x-%j.out \
        --wrap "cd $R/code && $P annotate/join_sf_sidecars.py --src 'data/sf_out/otb/*' --out otb_sidecar_v8")
  J5=$($SB --dependency=afterok:$J4 --job-name=otb_score --array=0-5 --output=$R/logs/otb/%x-%A_%a.out rebuttal/cluster/cpu.sbatch otb/otb_runs.txt)
  J6=$($SB --dependency=afterok:$J5 --job-name=otb_sum -c 4 --mem=48G -t 2:00:00 --output=$R/logs/otb/%x-%j.out \
        --wrap "cd $R/code && $P otb/otb_summarize.py $R/runs $R/code $R/otb/otb_summary.json")
  echo "sf array $J3 ($N tasks), join $J4, score $J5, summary $J6" | tee $R/otb/chain_jobs.txt ;;
esac
