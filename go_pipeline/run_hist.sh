#!/usr/bin/env bash
# Rebuild the professional Go experiment on the HISTORY-AWARE human prior
# (humanv0, rank_<d>d profile, ignorePreRootHistory=false, 1 symmetry, nnRandomize=false).
# Writes only to new dirs: data/{feat,annotate,rerank}_pro{,_pre}_hist (data/positions_pro*_hist
# are symlinks to the existing positions dirs). Fully resumable; one KataGo process at a time.
#
#   bash run_hist.sh            # both eras
#   ERAS=_hist bash run_hist.sh # one era
# Stages: featurize -> plan (reuse old per-candidate search, search only new top-16 members)
#   -> annotate -> merge (recompute set-relative features) -> cache -> train seeds 0,1,2
#   (A no-search, B with-search, personalization) -> eval/metrics/disjoint/decomp
#   -> KataGo human-blend baseline (katago_default variant, full eval) -> summary.json
set -uo pipefail
cd "$(dirname "$0")"
PY=../pipeline/.venv/bin/python
ERAS="${ERAS:-_hist _pre_hist}"; SEEDS="${SEEDS:-0 1 2}"; EP=4

for T in $ERAS; do
  OLD=${T%_hist}; C=data/rerank_pro$T
  ln -sfn "positions_pro$OLD" "data/positions_pro$T"
  [ -f "data/feat_pro$T/pro_eval/positions_0000.npz" ] || \
    $PY featurize/featurize_human.py --config featurize/human_feat_hist.cfg --model data/humanv0.bin.gz \
      --select data/positions_pro$T/select/pro_train data/positions_pro$T/select/pro_eval \
      --out data/feat_pro$T/pro_train data/feat_pro$T/pro_eval --full data/positions_pro$T/raw
  $PY annotate/hist_reuse.py plan --tag $T
  $PY annotate/hist_reuse.py annotate --tag $T
  [ -f "data/annotate_pro$T/annotation_pro.parquet" ] || $PY annotate/hist_reuse.py merge --tag $T || exit 1
  $PY train/build_rerank_cache.py --dataset pro --suffix "$T"
  for S in $SEEDS; do
    if [ "$S" = 0 ]; then D=$C; else
      D=$C/seeds/seed$S; mkdir -p $D
      ln -sfn ../../pro_train $D/pro_train; ln -sfn ../../pro_eval $D/pro_eval; ln -sfn ../../manifest.json $D/manifest.json
    fi
    [ -f $D/checkpoints/base_A.pt ] || $PY train/train_rerank.py --twin A --cache $D --epochs $EP --seed $S
    [ -f $D/checkpoints/base_B.pt ] || $PY train/train_rerank.py --twin B --cache $D --epochs $EP --seed $S
    [ -f $D/checkpoints/matilda.pt ] || $PY train/train_style.py --cache $D --epochs $EP --seed $S
    [ -f $D/eval/perrow.parquet ] || $PY eval/eval_rerank.py --cache $D
    $PY eval/compute_metrics.py --cache $D
  done
  $PY eval/robustness_disjoint.py --cache $C
  $PY eval/eval_decomp.py --cache $C
  $PY figures/make_figures.py $C
  # blend: reuse the earlier 25% katago_default engine outputs (prior-independent), run the rest
  [ -f $C/eval/human_blend_raw_katago_default.jsonl ] || \
    cp data/rerank_pro$OLD/eval/human_blend_raw_katago_default.jsonl $C/eval/
  for i in 1 2 3 4 5 6; do   # KataGo has died silently mid-run before: resume from the jsonl
    $PY eval/human_blend_baseline.py --cache $C --variant katago_default --stage run && break
    echo "  blend engine run failed (attempt $i), resuming"; done
  $PY eval/human_blend_baseline.py --cache $C --variant katago_default --stage score
  $PY eval/hist_summary.py --cache $C --old data/rerank_pro$OLD
done
