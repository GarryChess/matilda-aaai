#!/usr/bin/env bash
# End-to-end local run for annotation part 0: featurize -> make tasks -> annotate.
# Fully resumable (every stage skips existing output), so a crash/restart
# continues where it stopped. Designed to run unattended (overnight).
#
#   bash run_part0.sh   # from go_pipeline/
#
# Tunables via env: VISITS (default 100), PROCS (parallel annotation workers,
# default 3 -- the GPU sweet spot), K (candidates, default 24).
set -uo pipefail
cd "$(dirname "$0")"

PY=../pipeline/.venv/bin/python
MODEL_HUMAN=data/humanv0.bin.gz
# Search oracle: g170 b10c128 (Elo ~10959, vastly superhuman; 11 MB, ~1.7x
# faster than b20c256 at equal candidate coverage). Distinct from the b18
# human prior, preserving engine-agnosticism. Override with MODEL_SEARCH env.
MODEL_SEARCH="${MODEL_SEARCH:-data/net_b10.txt.gz}"
FULL_GLOB="data/positions/kgs20*"          # glob, robust to shell word-splitting
VISITS="${VISITS:-100}"; PROCS="${PROCS:-3}"; K="${K:-24}"
TRANCHES="claim_eval_p0 mid_eval_p0 claim_train_p0 mid_train_p0"

echo "=== [1/3] featurize part-0 (all 4 tranches, one shared load) ==="
# safety: delete any zero-row npz (from an interrupted/failed prior run) so the
# resumable "skip if exists" never keeps an empty shard.
$PY - <<'PYEOF'
import glob, numpy as np, os
for f in glob.glob("data/feat/*_p0/positions_*.npz"):
    try:
        if len(np.load(f)["target"]) == 0: os.remove(f)
    except Exception:
        os.remove(f)
PYEOF
SEL=""; OUT=""
for t in $TRANCHES; do SEL="$SEL data/positions/select_ann/$t"; OUT="$OUT data/feat/$t"; done
$PY featurize/featurize_human.py --select $SEL --out $OUT \
    --full "$FULL_GLOB" --model "$MODEL_HUMAN"

echo "=== [2/3] make annotation tasks (claim + mid, k=$K) ==="
$PY annotate/make_tasks.py --bands claim mid --splits eval train --k "$K" \
    --full "$FULL_GLOB" --feat data/feat --feat-suffix _p0 \
    --games-per-task 40 --out data/annotate

# local annotation config: PROCS processes share the GPU, modest threads each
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
  mkdir -p "data/annotate/out/$band"
  # PROCS persistent workers, each one long-lived KataGo engine over
  # tasks[offset::PROCS] (no per-task reload; done shards skipped on resume)
  pids=()
  for off in $(seq 0 $((PROCS-1))); do
    $PY annotate/annotate_worker.py \
      --task-dir "data/annotate/tasks/$band" --out-dir "data/annotate/out/$band" \
      --stride "$PROCS" --offset "$off" \
      --model "$MODEL_SEARCH" --config /tmp/search_local.cfg \
      --visits "$VISITS" --window 256 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  $PY annotate/gather.py --band "$band" || echo "  (band $band incomplete -- rerun to resume)"
done

echo "=== part-0 done: featurization + annotation caches under data/feat, data/annotate ==="
