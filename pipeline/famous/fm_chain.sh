#!/bin/bash
# Famous-players appendix (arXiv only) driver, as otb/otb_chain.sh. Run from code/ on the cluster after
# famous/fm_positions.py has written data/positions/fm_*:
#   feat (login node): Maia-3 23M featurization array, then the post stage (dependent)
#   post (job): masks + Stockfish task files; Stockfish array (famous/fm_sf.sbatch); sidecar join;
#        then famous/fm_score.sbatch (6 frozen checkpoints), each afterok the previous.
#   bash famous/fm_chain.sh feat
set -uo pipefail
R=${RUN_ROOT:?set RUN_ROOT}
cd $R/code
P=$R/env/venv/bin/python
SB="sbatch --parsable --account=${SLURM_ACCOUNT:?} -p ${PARTITION:?} --requeue ${PREEMPT_COMMENT:+--comment=$PREEMPT_COMMENT} --export=ALL"
L=$R/famous/lists
mkdir -p $R/logs/fm
case "${1:-feat}" in
feat)
  $P famous/fm_tasks.py feat
  N=$(wc -l < $L/feat.txt); E=$(( (N + 15) / 16 - 1 ))
  J1=$($SB --job-name=fm_feat --array=0-$E --output=$R/logs/fm/%x-%A_%a.out rebuttal/cluster/feat_array.sbatch $L/feat.txt)
  J2=$($SB --dependency=afterok:$J1 --job-name=fm_post -c 4 --mem=32G -t 4:00:00 --output=$R/logs/fm/%x-%j.out \
        --wrap "cd $R/code && bash famous/fm_chain.sh post")
  echo "feat array $J1 ($N shards), post $J2" | tee $R/famous/chain_jobs.txt ;;
post)
  $P famous/fm_tasks.py masks && $P famous/fm_tasks.py tasks || exit 1
  N=$(wc -l < $L/sf.txt); E=$(( (N + 15) / 16 - 1 ))
  J3=$($SB --job-name=fm_sf --array=0-$E famous/fm_sf.sbatch $L/sf.txt)
  J4=$($SB --dependency=afterok:$J3 --job-name=fm_join -c 2 --mem=32G -t 2:00:00 --output=$R/logs/fm/%x-%j.out \
        --wrap "cd $R/code && $P annotate/join_sf_sidecars.py --src 'data/sf_out/fm/*' --out fm_sidecar_v8")
  J5=$($SB --dependency=afterok:$J4 --array=0-5 famous/fm_score.sbatch)
  echo "sf array $J3 ($N tasks), join $J4, score $J5" | tee -a $R/famous/chain_jobs.txt ;;
esac
