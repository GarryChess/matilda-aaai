#!/bin/bash
# Replication (rp_) driver: runs steps 2-7 for one split once its months are extracted, waiting on
# each cluster job and checking its outputs before the next step. Idempotent: a stage whose output
# exists is skipped, and a stage job of this split still queued or running (after the driver itself
# was preempted and requeued) is waited on, never submitted twice. Runs inside rp_driver.sbatch:
#   sbatch <flags> --job-name=rp_driver_<split> rebuttal/replication/rp_driver.sbatch <split> <months csv>
set -uo pipefail
export RP_SPLIT=$1 RP_MONTHS=$2
cd $RUN_ROOT/code
F=(--account=$SLURM_ACCOUNT -p $PARTITION --requeue "--comment=$PREEMPT_COMMENT")
PY=../env/venv/bin/python
say() { echo "[$(date +%F' '%T)] $RP_SPLIT: $*"; }
# run_wait <stage> <sbatch args...>: wait for a live job named <stage>_<split>, else submit and wait
run_wait() {
  local n=${1}_${RP_SPLIT}; shift
  local live=$(squeue -u $USER -h -n $n -o %i | head -1)
  if [ -n "$live" ]; then
    say "waiting for running $n ($live)"
    while squeue -u $USER -h -n $n -o %i | grep -q .; do sleep 60; done
  else
    sbatch --wait "${F[@]}" --job-name=$n "$@"
  fi
}
die() { say "FAILED: $*"; exit 1; }
say "waiting for months $RP_MONTHS"
for m in ${RP_MONTHS//,/ }; do until [ -f data/positions/rp_raw/$m/_DONE ]; do sleep 300; done; done
say "months extracted"
[ -f data/positions/${RP_SPLIT}_manifest.json ] || run_wait rp_select rebuttal/replication/rp_py.sbatch rebuttal/replication/rp_select.py
[ -f data/positions/${RP_SPLIT}_manifest.json ] || die "select"
say "selected: $(python3 -c "import json;m=json.load(open('data/positions/${RP_SPLIT}_manifest.json'));print(m['rows'],'rows',m['players'],'players',m['shards'],'shards')")"
[ -f data/movehead_cache/${RP_SPLIT}_masks/_meta.json ] || $PY rebuttal/replication/rp_accounts.py || die "accounts"
say "accounts: $(python3 -c "import json;m=json.load(open('data/movehead_cache/${RP_SPLIT}_masks/_meta.json'));print(m['accounts'],'accounts',m['accounts_excluded'],'excluded',m['rows_kept'],'rows kept')")"
$PY rebuttal/replication/rp_lists.py feat
NL=$(wc -l < data/rp_lists/${RP_SPLIT}_feat.txt)
for t in 1 2 3; do
  miss=$(awk '{print $2}' data/rp_lists/${RP_SPLIT}_feat.txt | while read f; do [ -f $f ] || echo x; done | wc -l)
  [ $miss -eq 0 ] && break
  say "featurizing ($miss of $NL shards to go)"
  run_wait rp_feat --array=0-$(( (NL + 15) / 16 - 1 )) rebuttal/cluster/feat_array.sbatch data/rp_lists/${RP_SPLIT}_feat.txt
done
[ $miss -eq 0 ] || die "featurization incomplete"
[ -f data/movehead_cache/${RP_SPLIT}/_sha256.json ] || run_wait rp_sha rebuttal/replication/rp_py.sbatch rebuttal/replication/rp_checksums.py
[ -f data/rp_lists/${RP_SPLIT}_sf.txt ] || run_wait rp_tasks rebuttal/replication/rp_py.sbatch rebuttal/replication/rp_lists.py sf
NT=$(wc -l < data/rp_lists/${RP_SPLIT}_sf.txt)
for t in 1 2 3; do
  miss=$(awk '{print $2}' data/rp_lists/${RP_SPLIT}_sf.txt | while read f; do [ -f $f ] || echo x; done | wc -l)
  [ $miss -eq 0 ] && break
  say "Stockfish ($miss of $NT tasks to go)"
  run_wait rp_sf --array=0-$(( (NT + 15) / 16 - 1 )) rebuttal/cluster/sf_array.sbatch data/rp_lists/${RP_SPLIT}_sf.txt
done
[ $miss -eq 0 ] || die "Stockfish incomplete"
if [ ! -f data/movehead_cache/${RP_SPLIT}_sidecar_v8/_joined ]; then
  rm -rf data/movehead_cache/${RP_SPLIT}_sidecar_v8   # the join appends: always start it clean
  run_wait rp_join rebuttal/replication/rp_py.sbatch annotate/join_sf_sidecars.py --src data/sf_out/${RP_SPLIT} --out ${RP_SPLIT}_sidecar_v8 \
    && touch data/movehead_cache/${RP_SPLIT}_sidecar_v8/_joined || die "join"
fi
say "engine features joined: $(ls data/movehead_cache/${RP_SPLIT}_sidecar_v8 | wc -l) shards"
RUNS=rebuttal/replication/$([ $RP_SPLIT = rp_query ] && echo rp_runs.txt || echo rp_runs_${RP_SPLIT#rp_}.txt)
for t in 1 2 3; do
  ndone=$(for r in $(grep -v '^#' $RUNS | awk '{print $1}'); do grep -q '"done": true' ../runs/$r/log.jsonl 2>/dev/null && echo x; done | wc -l)
  [ $ndone -eq 6 ] && break
  say "scoring ($ndone of 6 runs done)"
  run_wait rp_score --array=0-5 rebuttal/cluster/cpu.sbatch $RUNS
done
[ $ndone -eq 6 ] || die "scoring incomplete"
[ -f data/camera/analysis/$([ $RP_SPLIT = rp_query ] && echo replication.json || echo replication_${RP_SPLIT#rp_}.json) ] || run_wait rp_analyze rebuttal/replication/rp_py.sbatch rebuttal/replication/rp_analyze.py
say "ANALYSIS DONE"
