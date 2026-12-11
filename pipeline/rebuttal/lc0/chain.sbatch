#!/bin/bash
# Waits for each CPU frontier budget to finish, joins it into its own NEW sidecar dir, runs the zero-shot
# twin evals (6 runs x 2 cpus, 3 at a time) and writes frontier / diagnostics / agreement files; then the
# 3000+ sub-frontier (work/in_3k10 -> work/cpu3k_n*) runs first, then the full 2800+ frontier. Idempotent (re-runnable after preemption).
#   sbatch --job-name=lc0-chain rebuttal/lc0/chain.sbatch
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=36:00:00
#SBATCH --requeue
##SBATCH --comment=<PREEMPT_COMMENT>   # placeholder: site-specific, pass --comment=$PREEMPT_COMMENT
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd $RUN_ROOT/code
source ../env/venv/bin/activate
W=../lc0/work R=../lc0/results; mkdir -p $R
stage() {  # $1 input dir, $2 output prefix, $3 sidecar prefix, $4 budgets, $5 runs file, $6 run prefix
  local N=$(ls $W/$1/chunk_*.parquet | wc -l) b sc
  for b in $4; do
    sc=$3$b
    until [ "$(ls $W/$2$b/chunk_*.parquet 2>/dev/null | wc -l)" -eq "$N" ]; do sleep 120; done
    [ -d data/movehead_cache/$sc ] || python rebuttal/lc0/join_frontier.py $W/$2$b $sc
    python rebuttal/lc0/compare.py $W/$2$b > $R/agree_july_$sc.txt
    echo "$(date +%T) joined $sc"
  done
  local nrun=$(grep -c "^$6_" $5)
  [ "$(grep -l '"done": true' ../runs/$6_*/log.jsonl 2>/dev/null | wc -l)" -lt $nrun ] && \
    [ "$(squeue -u $USER -n ev-$6 -h | wc -l)" -eq 0 ] && \
    sbatch --job-name=ev-$6 --array=0-$((nrun - 1))%3 --cpus-per-task=2 --mem=48G --time=08:00:00 rebuttal/cluster/cpu.sbatch $5
  until [ "$(squeue -u $USER -n ev-$6 -h | wc -l)" -eq 0 ]; do sleep 60; done
  python rebuttal/lc0/frontier_table.py ../runs $6 > $R/frontier_$6.json
  echo "$(date +%T) frontier $6 done"
}
stage in_3k10 cpu3k_n sf_sidecar_lc0_3k_n "800 100 3200 12800" rebuttal/lc0/runs_lc0f3k.txt lc0f3k
python rebuttal/lc0/diag_features.py sf_sidecar sf_sidecar_lc0 sf_sidecar_lc0_3k_n100 sf_sidecar_lc0_3k_n800 sf_sidecar_lc0_3k_n3200 sf_sidecar_lc0_3k_n12800 > $R/diag_3k.json
stage in_strict50 cpu_n sf_sidecar_lc0_n "800 100 3200" rebuttal/lc0/runs_lc0f.txt lc0f
python rebuttal/lc0/diag_features.py sf_sidecar sf_sidecar_lc0 sf_sidecar_lc0_n100 sf_sidecar_lc0_n800 sf_sidecar_lc0_n3200 > $R/diag.json
echo "$(date +%T) CHAIN DONE"
