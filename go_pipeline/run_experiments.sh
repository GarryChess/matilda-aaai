#!/usr/bin/env bash
# End-to-end Go re-ranker experiment: assemble cache -> train seed-paired twins
# (no-engine / engine) -> train personalization -> eval (per-row superset parquet)
# -> compute metrics (bands, engine marginal, rank-conditioning, engine split,
# ply curves; player-clustered bootstrap CIs) -> figures. Fully resumable:
# the cache and each checkpoint skip if present, so a crash/restart continues.
#
#   bash run_experiments.sh            # full run (overnight defaults)
#   EPOCHS_BASE=1 EPOCHS_STYLE=1 bash run_experiments.sh   # fast smoke
#
# Tunables: EPOCHS_BASE (8), EPOCHS_STYLE (8), LR_BASE (3e-4), LR_STYLE (1e-3).
set -uo pipefail
cd "$(dirname "$0")"
PY=../pipeline/.venv/bin/python
EPOCHS_BASE="${EPOCHS_BASE:-8}"; EPOCHS_STYLE="${EPOCHS_STYLE:-8}"
LR_BASE="${LR_BASE:-3e-4}"; LR_STYLE="${LR_STYLE:-1e-3}"
CKPT=data/rerank/checkpoints

echo "=== [1/6] assemble re-ranker cache ==="
$PY train/build_rerank_cache.py

echo "=== [2/6] train twin A (no-engine, attribution control), $EPOCHS_BASE ep ==="
[ -f "$CKPT/base_A.pt" ] && echo "  base_A.pt exists, skip" || \
  $PY train/train_rerank.py --twin A --epochs "$EPOCHS_BASE" --lr "$LR_BASE"

echo "=== [3/6] train twin B (engine base = Matilda base), $EPOCHS_BASE ep ==="
[ -f "$CKPT/base_B.pt" ] && echo "  base_B.pt exists, skip" || \
  $PY train/train_rerank.py --twin B --epochs "$EPOCHS_BASE" --lr "$LR_BASE"

echo "=== [4/6] train personalization on the engine base, $EPOCHS_STYLE ep ==="
[ -f "$CKPT/matilda.pt" ] && echo "  matilda.pt exists, skip" || \
  $PY train/train_style.py --epochs "$EPOCHS_STYLE" --lr "$LR_STYLE"

echo "=== [5/6] eval: per-row superset parquet ==="
$PY eval/eval_rerank.py

echo "=== [6/6] metrics + figures ==="
$PY eval/compute_metrics.py
$PY figures/make_figures.py

echo "=== experiment done: checkpoints $CKPT, metrics data/rerank/eval, figures figures/ ==="
