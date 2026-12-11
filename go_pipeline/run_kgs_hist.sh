#!/usr/bin/env bash
# Rebuild the KGS amateur Go experiment (claim = 7d+, mid = 5-6d; part-0 rows) on the
# HISTORY-AWARE human prior (humanv0, rank_<d>d profile, ignorePreRootHistory=false,
# 1 root symmetry, nnRandomize=false). Writes only to new dirs:
#   data/feat_hist, data/annotate_hist, data/rerank_hist  (+ figures/hist)
# Fully resumable (every stage skips existing output); run under `caffeinate -i`.
#
#   caffeinate -i bash run_kgs_hist.sh
# Stages: featurize -> plan (reuse the old 100-visit search only where the new top-24
#   SET equals the old allowMoves set; see annotate/kgs_hist_reuse.py) -> annotate the
#   rest (annotate_worker.py, same net/visits/per-search config as run_part0.sh) -> merge
#   -> cache -> train seeds 0,1,2 (A no-search, B with-search, personalization; 4+4 ep,
#   default LRs as the original run4) -> eval/metrics -> disjoint/decomp/figures/summary.
set -uo pipefail
cd "$(dirname "$0")"
PY=../pipeline/.venv/bin/python
SEEDS="${SEEDS:-0 1 2}"; EP=4; PROCS="${PROCS:-3}"
C=data/rerank_hist; A=data/annotate_hist; LOG=data/kgs_hist_logs; mkdir -p $LOG

for t in claim_eval_p0 mid_eval_p0 claim_train_p0 mid_train_p0; do
  [ -f data/feat_hist/$t/positions_0000.npz ] || \
    $PY featurize/featurize_human.py --config featurize/human_feat_hist.cfg --model data/humanv0.bin.gz \
      --select data/positions/select_ann/$t --out data/feat_hist/$t --full "data/positions/kgs20*" || exit 1
done
[ -f $A/tasks_manifest.json ] || $PY annotate/kgs_hist_reuse.py plan || exit 1

# verbatim the run_part0.sh /tmp/search_local.cfg used for the original KGS annotation
mkdir -p $A; cat > $A/search_local.cfg <<EOF
logDir = data/annotate_logs
reportAnalysisWinratesAs = SIDETOMOVE
numAnalysisThreads = 6
numSearchThreadsPerAnalysisThread = 2
nnMaxBatchSize = 64
nnCacheSizePowerOfTwo = 20
nnMutexPoolSizePowerOfTwo = 15
nnRandomize = false
EOF
for band in claim mid; do
  mkdir -p $A/out/$band
  for attempt in 1 2 3 4 5; do   # a KataGo crash kills one worker; rerun resumes (done shards skipped)
    pids=()
    for off in $(seq 0 $((PROCS-1))); do
      $PY annotate/annotate_worker.py --task-dir $A/tasks/$band --out-dir $A/out/$band \
        --stride $PROCS --offset $off --model data/net_b10.txt.gz --config $A/search_local.cfg \
        --visits 100 --window 256 >> $LOG/annotate_$band.log 2>&1 &
      pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p"; done
    n_t=$(ls $A/tasks/$band/task_*.jsonl | wc -l); n_o=$(ls $A/out/$band/task_*.parquet 2>/dev/null | wc -l)
    [ "$n_t" -eq "$n_o" ] && break
    echo "  $band: $n_o/$n_t shards after attempt $attempt, resuming"
  done
done
[ -f $A/annotation_mid.parquet ] || $PY annotate/kgs_hist_reuse.py merge || exit 1

$PY train/build_rerank_cache.py --dataset kgs --suffix _hist
for S in $SEEDS; do
  if [ "$S" = 0 ]; then D=$C; else
    D=$C/seeds/seed$S; mkdir -p $D
    for x in claim_train claim_eval mid_train mid_eval manifest.json; do ln -sfn ../../$x $D/$x; done
  fi
  [ -f $D/checkpoints/base_A.pt ] || $PY train/train_rerank.py --twin A --cache $D --epochs $EP --seed $S
  [ -f $D/checkpoints/base_B.pt ] || $PY train/train_rerank.py --twin B --cache $D --epochs $EP --seed $S
  [ -f $D/checkpoints/matilda.pt ] || $PY train/train_style.py --cache $D --epochs $EP --seed $S
  [ -f $D/eval/perrow.parquet ] || $PY eval/eval_rerank.py --cache $D
  $PY eval/compute_metrics.py --cache $D
done
$PY eval/robustness_disjoint.py --cache $C
for band in claim mid; do
  $PY eval/eval_decomp.py --cache $C --band $band --feat data/feat_hist/${band}_eval_p0 \
    --ann $A/annotation_$band.parquet --out $C/eval/decomp_$band.json
  $PY eval/hist_summary.py --cache $C --old data/rerank --band $band --out $C/eval/summary_$band.json
done
$PY - <<EOF
import json
for f in ("decomp", "summary"):
    json.dump({b: json.load(open(f"$C/eval/{f}_{b}.json")) for b in ("mid", "claim")},
              open(f"$C/eval/{f}.json", "w"), indent=1)
EOF
$PY figures/make_figures.py $C
