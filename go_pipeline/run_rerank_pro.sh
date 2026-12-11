#!/usr/bin/env bash
# Train + evaluate the PRO re-ranker (engine-era professional games). Requires the
# pro annotation to be complete (data/annotate_pro/annotation_pro.parquet). Builds
# the pro cache, trains the seed-paired twins (no-engine / engine) + personalization,
# evaluates, and emits metrics + figures. The headline is the ENGINE MARGINAL at the
# pro level -- the test of whether engine-era pros break the ~0 marginal seen at 9d.
#
#   bash run_rerank_pro.sh
# Tunables: EPOCHS_BASE (4), EPOCHS_STYLE (4).
set -uo pipefail
cd "$(dirname "$0")"
PY=../pipeline/.venv/bin/python
TAG="${TAG:-}"
CACHE=data/rerank_pro$TAG
CKPT=$CACHE/checkpoints
EPOCHS_BASE="${EPOCHS_BASE:-4}"; EPOCHS_STYLE="${EPOCHS_STYLE:-4}"

echo "=== [1/6] build pro rerank cache (TAG='$TAG') ==="
$PY train/build_rerank_cache.py --dataset pro --suffix "$TAG"

echo "=== [2/6] twin A (no-engine control), $EPOCHS_BASE ep ==="
[ -f "$CKPT/base_A.pt" ] && echo "  base_A.pt exists, skip" || \
  $PY train/train_rerank.py --twin A --cache "$CACHE" --epochs "$EPOCHS_BASE"
echo "=== [3/6] twin B (engine base), $EPOCHS_BASE ep ==="
[ -f "$CKPT/base_B.pt" ] && echo "  base_B.pt exists, skip" || \
  $PY train/train_rerank.py --twin B --cache "$CACHE" --epochs "$EPOCHS_BASE"
echo "=== [4/6] personalization, $EPOCHS_STYLE ep ==="
[ -f "$CKPT/matilda.pt" ] && echo "  matilda.pt exists, skip" || \
  $PY train/train_style.py --cache "$CACHE" --epochs "$EPOCHS_STYLE"

echo "=== [5/6] eval: per-row superset parquet ==="
$PY eval/eval_rerank.py --cache "$CACHE"
echo "=== [6/6] metrics + figures ==="
$PY eval/compute_metrics.py --cache "$CACHE"
$PY eval/robustness_disjoint.py --cache "$CACHE"
$PY eval/eval_decomp.py --cache "$CACHE"
$PY figures/make_figures.py "$CACHE"
$PY tools/make_paper_tables.py
$PY figures/make_combined.py
echo "=== pro rerank done: metrics $CACHE/eval, figures figures/pro ==="
