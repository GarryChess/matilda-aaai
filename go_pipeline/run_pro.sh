#!/usr/bin/env bash
# Engine-era PRO experiment pipeline: parse fetched pro SGFs -> per-player
# temporal train/eval split -> featurize the frozen human prior conditioned on
# proyear -> per-candidate top-16 search annotation -> gather -> train+eval.
# Assumes SGFs are already fetched (extract/fetch_pro.py). Fully resumable.
#
#   bash run_pro.sh                                  # engine-era (post-2017) run
#   TAG=_pre MIN_YEAR=2005 MAX_PROYEAR=2015 bash run_pro.sh   # pre-AlphaGo contrast
#
# TAG suffixes all data dirs so pre/post runs live side by side. MIN_YEAR filters
# games; MAX_PROYEAR clamps the prior's proyear profile to the era.
set -uo pipefail
cd "$(dirname "$0")"
PY=../pipeline/.venv/bin/python
MODEL_HUMAN=data/humanv0.bin.gz
MODEL_SEARCH="${MODEL_SEARCH:-data/net_b10.txt.gz}"
CAND_VISITS="${CAND_VISITS:-150}"; PROCS="${PROCS:-1}"; K="${K:-16}"
TAG="${TAG:-}"; MIN_YEAR="${MIN_YEAR:-2017}"; MAX_PROYEAR="${MAX_PROYEAR:-2023}"
SGFDIR="${SGFDIR:-data/pro_games$TAG}"
POS="data/positions_pro$TAG"; FEAT="data/feat_pro$TAG"; ANNROOT="data/annotate_pro$TAG"

echo "=== [1/6] parse pro SGFs -> decisions (TAG='$TAG' years>=$MIN_YEAR) ==="
$PY extract/parse_pro.py --sgf-dir "$SGFDIR" --out "$POS/raw" \
    --min-year "$MIN_YEAR" --max-proyear "$MAX_PROYEAR"

echo "=== [2/6] per-player temporal train/eval split ==="
$PY extract/select_pro.py --raw "$POS/raw" --meta "$POS/meta.parquet" --out "$POS/select"

echo "=== [3/6] featurize prior (proyear-conditioned), train+eval ==="
$PY - "$FEAT" <<'PYEOF'
import glob, numpy as np, os, sys
for f in glob.glob(f"{sys.argv[1]}/*/positions_*.npz"):
    try:
        if len(np.load(f)["target"]) == 0: os.remove(f)
    except Exception:
        os.remove(f)
PYEOF
$PY featurize/featurize_human.py \
    --select "$POS/select/pro_train" "$POS/select/pro_eval" \
    --out "$FEAT/pro_train" "$FEAT/pro_eval" \
    --full "$POS/raw" --model "$MODEL_HUMAN"

echo "=== [4/6] make per-candidate tasks (top-$K, 3-game shards) ==="
$PY annotate/make_tasks.py --bands pro --splits train eval --k "$K" \
    --full "$POS/raw" --feat "$FEAT" --feat-suffix "" \
    --games-per-task 3 --out "$ANNROOT"

cat > /tmp/search_pro.cfg <<EOF
logDir = data/annotate_pro_logs
reportAnalysisWinratesAs = SIDETOMOVE
numAnalysisThreads = 6
numSearchThreadsPerAnalysisThread = 2
nnMaxBatchSize = 64
nnCacheSizePowerOfTwo = 19
nnMutexPoolSizePowerOfTwo = 15
nnRandomize = false
EOF

echo "=== [5/6] per-candidate annotate: $PROCS worker(s), $CAND_VISITS visits/candidate ==="
mkdir -p "$ANNROOT/out/pro"
pids=()
for off in $(seq 0 $((PROCS-1))); do
  $PY annotate/annotate_worker_pc.py \
    --task-dir "$ANNROOT/tasks/pro" --out-dir "$ANNROOT/out/pro" \
    --stride "$PROCS" --offset "$off" \
    --model "$MODEL_SEARCH" --config /tmp/search_pro.cfg \
    --cand-visits "$CAND_VISITS" --window 64 --recycle-every 2 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

echo "=== [6/6] gather ==="
$PY annotate/gather.py --band pro --out-dir "$ANNROOT" || echo "  (pro incomplete -- rerun to resume)"
echo "=== pro annotation done: $ANNROOT/annotation_pro.parquet ==="

if [ -f "$ANNROOT/annotation_pro.parquet" ]; then
  echo "=== annotation present -> train + eval pro re-ranker (TAG='$TAG') ==="
  TAG="$TAG" bash run_rerank_pro.sh
else
  echo "=== annotation incomplete -> skipping train (rerun after resuming annotation) ==="
fi
echo "=== FULL pro pipeline done (TAG='$TAG') ==="
