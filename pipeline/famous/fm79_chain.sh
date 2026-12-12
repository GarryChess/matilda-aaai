#!/bin/bash
# Famous-players appendix, Matilda on the Maia-3 79M prior (after fm_chain.sh and the feat79 array):
# 79M-candidate Stockfish tasks (reusing fm_sidecar_v8 where the candidate sets are identical),
# the depth-14 array (famous/fm_sf.sbatch), the sidecar join, then famous/fm79_score.sbatch
# (m79_W_s{0,1,2}), each afterok the previous. Preemptible and requeued; every stage skips finished work.
#   bash famous/fm79_chain.sh           (from code/, login node; RUN_ROOT, SLURM_ACCOUNT, PARTITION exported)
set -uo pipefail
R=${RUN_ROOT:?set RUN_ROOT}
cd $R/code
P=$R/env/venv/bin/python
SB="sbatch --parsable --account=${SLURM_ACCOUNT:?} -p ${PARTITION:?} --requeue ${PREEMPT_COMMENT:+--comment=$PREEMPT_COMMENT} --export=ALL"
L=$R/famous/lists
mkdir -p $R/logs/fm
$P famous/fm79_tasks.py tasks && $P famous/fm79_tasks.py masks || exit 1
N=$(wc -l < $L/sf79.txt); E=$(( (N + 15) / 16 - 1 ))
J1=$($SB --job-name=fm79_sf --array=0-$E --output=$R/logs/fm/%x-%A_%a.out famous/fm_sf.sbatch $L/sf79.txt)
J2=$($SB --dependency=afterok:$J1 --job-name=fm79_join -c 2 --mem=32G -t 2:00:00 --output=$R/logs/fm/%x-%j.out \
      --wrap "cd $R/code && $P famous/fm79_tasks.py join")
J3=$($SB --dependency=afterok:$J2 --array=0-2 --output=$R/logs/fm/%x-%A_%a.out famous/fm79_score.sbatch)
echo "fm79: sf array $J1 ($N tasks), join $J2, score $J3" | tee -a $R/famous/chain_jobs.txt
