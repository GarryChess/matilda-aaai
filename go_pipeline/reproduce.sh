#!/usr/bin/env bash
# Reproduce the Go generalization results. Pulls cached artifacts from Google
# Cloud Storage so a reviewer can verify without re-running the expensive
# engine stages. Three modes:
#
#   bash reproduce.sh verify     # pull trained models + cached features, reproduce the tables/figures (~10 min, no engine)
#   bash reproduce.sh retrain    # pull cached features, RE-TRAIN the models, reproduce (~40 min, Apple GPU)
#   bash reproduce.sh scratch    # pull raw games, run EVERYTHING incl. the engine (several hours, needs KataGo)
#
# Optional 2nd arg limits scope: kgs | pro | all (default all).
# The bucket is PUBLICLY READABLE (no Google account needed): gsutil works
# anonymously, or fetch over HTTPS from
#   https://storage.googleapis.com/matilda-aaai-submission-2027/go/...
# Requires: the ../pipeline/.venv, gsutil, and KataGo on PATH (scratch only).
set -uo pipefail
cd "$(dirname "$0")"
PY=../pipeline/.venv/bin/python
B=gs://matilda-aaai-submission-2027/go
MODE="${1:-verify}"; SCOPE="${2:-all}"
G() { gsutil -m -q cp "$@"; }

pull_models()      { mkdir -p data; G "$B/models/humanv0.bin.gz" "$B/models/net_b10.txt.gz" data/; }
pull_featurized()  { mkdir -p data
  [ "$SCOPE" != pro ] && G -r "$B/featurized/feat" data/
  [ "$SCOPE" != kgs ] && G -r "$B/featurized/feat_pro" data/
  [ "$SCOPE" != kgs ] && G -r "$B/featurized/feat_pro_pre" data/
  return 0; }
pull_annotation()  { mkdir -p data/annotate data/annotate_pro data/annotate_pro_pre
  [ "$SCOPE" != pro ] && G "$B/annotation/annotation_claim.parquet" "$B/annotation/annotation_mid.parquet" data/annotate/
  [ "$SCOPE" != kgs ] && G "$B/annotation/annotation_pro.parquet" data/annotate_pro/
  [ "$SCOPE" != kgs ] && G "$B/annotation/annotation_pro_pre.parquet" data/annotate_pro_pre/annotation_pro.parquet
  return 0; }
pull_select()      { mkdir -p data/positions data/positions_pro data/positions_pro_pre
  [ "$SCOPE" != pro ] && G -r "$B/raw/kgs_select_ann/select_ann" data/positions/
  [ "$SCOPE" != kgs ] && G -r "$B/raw/positions_pro/raw" "$B/raw/positions_pro/select" "$B/raw/positions_pro/meta.parquet" data/positions_pro/
  [ "$SCOPE" != kgs ] && G -r "$B/raw/positions_pro_pre/raw" "$B/raw/positions_pro_pre/select" "$B/raw/positions_pro_pre/meta.parquet" data/positions_pro_pre/
  return 0; }
pull_checkpoints() { mkdir -p data/rerank data/rerank_pro data/rerank_pro_pre
  [ "$SCOPE" != pro ] && G -r "$B/checkpoints/rerank/checkpoints" data/rerank/
  [ "$SCOPE" != kgs ] && G -r "$B/checkpoints/rerank_pro/checkpoints" data/rerank_pro/
  [ "$SCOPE" != kgs ] && G -r "$B/checkpoints/rerank_pro_pre/checkpoints" data/rerank_pro_pre/
  return 0; }
# scratch also needs meta.parquet: it keys players by stable ids so the
# from-scratch split matches the published one exactly.
pull_pro_sgf()     { mkdir -p data data/positions_pro data/positions_pro_pre
  G -r "$B/raw/pro_games" "$B/raw/pro_games_pre" data/
  G "$B/raw/positions_pro/meta.parquet" data/positions_pro/
  G "$B/raw/positions_pro_pre/meta.parquet" data/positions_pro_pre/; }

build_caches() {
  [ "$SCOPE" != pro ] && $PY train/build_rerank_cache.py --dataset kgs
  [ "$SCOPE" != kgs ] && $PY train/build_rerank_cache.py --dataset pro
  [ "$SCOPE" != kgs ] && $PY train/build_rerank_cache.py --dataset pro --suffix _pre
  return 0; }
eval_caches() {
  for c in $([ "$SCOPE" != pro ] && echo data/rerank; [ "$SCOPE" != kgs ] && echo data/rerank_pro; [ "$SCOPE" != kgs ] && [ -d data/rerank_pro_pre ] && echo data/rerank_pro_pre); do
    $PY eval/eval_rerank.py --cache "$c"
    $PY eval/compute_metrics.py --cache "$c"
    $PY eval/robustness_disjoint.py --cache "$c"
    case "$c" in data/rerank_pro*) $PY eval/eval_decomp.py --cache "$c";; esac
    $PY figures/make_figures.py "$c"
  done
  # paper-facing tables + the cross-run figure (write into ../paper/shared/)
  $PY tools/make_paper_tables.py
  $PY figures/make_combined.py; }

case "$MODE" in
  verify)
    echo ">> pulling cached features + engine annotations + trained checkpoints ..."
    pull_featurized; pull_annotation; pull_select; pull_checkpoints
    echo ">> assembling the training cache from cached data (no engine calls) ..."
    build_caches
    echo ">> scoring the trained checkpoints -> tables + figures ..."
    eval_caches
    ;;
  retrain)
    echo ">> pulling cached features + engine annotations (no checkpoints) ..."
    pull_featurized; pull_annotation; pull_select
    echo ">> re-training the models from the cached features ..."
    [ "$SCOPE" != pro ] && EPOCHS_BASE=4 EPOCHS_STYLE=4 bash run_experiments.sh
    [ "$SCOPE" != kgs ] && bash run_rerank_pro.sh
    [ "$SCOPE" != kgs ] && TAG=_pre bash run_rerank_pro.sh
    ;;
  scratch)
    echo ">> pulling models + raw professional games, then running the FULL pipeline (engine included) ..."
    pull_models
    [ "$SCOPE" != kgs ] && { pull_pro_sgf; bash run_pro.sh; TAG=_pre MIN_YEAR=2005 MAX_PROYEAR=2015 bash run_pro.sh; }
    [ "$SCOPE" != pro ] && echo "  (KGS from scratch: run  extract/fetch_kgs.py -> run_part0.sh -> run_experiments.sh ; see REPRODUCE.md)"
    ;;
  *) echo "usage: bash reproduce.sh {verify|retrain|scratch} [kgs|pro|all]"; exit 1;;
esac
echo ">> done ($MODE). metrics: data/rerank*/eval/metrics.json ; figures: figures/ and figures/pro/"
