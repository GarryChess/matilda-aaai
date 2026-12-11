#!/usr/bin/env bash
# End-to-end local run for annotation PART 1 (the _p1 subsample: the second
# ~495k half that doubles the data / tightens the CIs). Identical pipeline to
# run_part0.sh but on the _p1 tranches, writing to an ISOLATED data/annotate_p1
# tree so part-0's completed outputs are never touched. Fully resumable (every
# stage skips existing output), designed to run unattended overnight.
#
#   bash run_part1.sh   # from go_pipeline/
#
# Tunables via env: VISITS (100), PROCS (2 -- one KataGo engine/worker; the
# engine recycles every 25 tasks to cap the Metal unified-memory leak), K (24).
set -uo pipefail
cd "$(dirname "$0")"

PY=../pipeline/.venv/bin/python
MODEL_HUMAN=data/humanv0.bin.gz
MODEL_SEARCH="${MODEL_SEARCH:-data/net_b10.txt.gz}"
FULL_GLOB="data/positions/kgs20*"
VISITS="${VISITS:-100}"; PROCS="${PROCS:-2}"; K="${K:-24}"
TRANCHES="claim_eval_p1 mid_eval_p1 claim_train_p1 mid_train_p1"
ANNROOT=data/annotate_p1

echo "=== [1/3] featurize part-1 (all 4 tranches, one shared load) ==="
# delete any zero-row npz from an interrupted prior run so "skip if exists" is safe
$PY - <<'PYEOF'
import glob, numpy as np, os
for f in glob.glob("data/feat/*_p1/positions_*.npz"):
    try:
        if len(np.load(f)["target"]) == 0: os.remove(f)
    except Exception:
        os.remove(f)
PYEOF
SEL=""; OUT=""
for t in $TRANCHES; do SEL="$SEL data/positions/select_ann/$t"; OUT="$OUT data/feat/$t"; done
$PY featurize/featurize_human.py --select $SEL --out $OUT \
    --full "$FULL_GLOB" --model "$MODEL_HUMAN"

echo "=== [2/3] make annotation tasks (claim + mid, k=$K) -> $ANNROOT ==="
$PY annotate/make_tasks.py --bands claim mid --splits eval train --k "$K" \
    --full "$FULL_GLOB" --feat data/feat --feat-suffix _p1 \
    --games-per-task 40 --out "$ANNROOT"

cat > /tmp/search_local.cfg <<EOF
logDir = data/annotate_logs
reportAnalysisWinratesAs = SIDETOMOVE
numAnalysisThreads = 6
numSearchThreadsPerAnalysisThread = 2
nnMaxBatchSize = 64
nnCacheSizePowerOfTwo = 20
nnMutexPoolSizePowerOfTwo = 15
nnRandomize = false
EOF

echo "=== [3/3] annotate: $PROCS persistent workers/band, $VISITS visits ==="
for band in claim mid; do
  echo "  --- band $band ---"
  mkdir -p "$ANNROOT/out/$band"
  pids=()
  for off in $(seq 0 $((PROCS-1))); do
    $PY annotate/annotate_worker.py \
      --task-dir "$ANNROOT/tasks/$band" --out-dir "$ANNROOT/out/$band" \
      --stride "$PROCS" --offset "$off" \
      --model "$MODEL_SEARCH" --config /tmp/search_local.cfg \
      --visits "$VISITS" --window 256 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  $PY annotate/gather.py --band "$band" --out-dir "$ANNROOT" || echo "  (band $band incomplete -- rerun to resume)"
done

echo "=== part-1 done: featurization data/feat/*_p1, annotation $ANNROOT/annotation_{claim,mid}.parquet ==="
