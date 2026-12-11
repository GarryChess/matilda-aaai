#!/usr/bin/env bash
# Overnight Matilda (base_3k + style_token_3k) re-eval cascade. Sequential (one
# MPS job at a time). Canonical Base artifacts untouched: outputs are *_elite /
# posthoc_lostyle_3k*. See REPRODUCE for context.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
export BASE_CKPT=data/movehead_cache/checkpoints/base_elite/base_3k.pt
export STYLE_CKPT=data/movehead_cache/checkpoints/base_elite/style_token_3k.pt
export MODEL_TAG=_elite

echo "=== 1. perplayer main (Matilda)"; $PY eval/eval_perplayer.py --set main
echo "=== 2. posthoc full (identity-vs-Elo, Matilda style space)"
$PY train/fit_embeddings_posthoc.py --support lostyle_support --query lostyle_query \
    --manifest lostyle_manifest.json --tag lostyle_3k
for K in 10 50 100 500; do
  echo "=== 3. posthoc k-shot k=$K"
  $PY train/fit_embeddings_posthoc.py --support lostyle_heldout --query lostyle_heldout \
      --manifest lostyle_manifest.json --tag lostyle_3k_k$K --k $K
done
echo "=== 3b. posthoc full, prototype init (Maia4All-style ability prototypes)"
$PY train/fit_embeddings_posthoc.py --support lostyle_support --query lostyle_query \
    --manifest lostyle_manifest.json --tag lostyle_3k_proto --init prototype
for K in 10 50 100 500; do
  echo "=== 3c. posthoc k-shot k=$K, prototype init"
  $PY train/fit_embeddings_posthoc.py --support lostyle_heldout --query lostyle_heldout \
      --manifest lostyle_manifest.json --tag lostyle_3k_proto_k$K --k $K --init prototype
done
echo "=== 3d. Elo-disentanglement of the prototype-init embeddings"
PH_CKPT=data/movehead_cache/checkpoints/base_hi/posthoc_lostyle_3k_proto.pt \
OUT_JSON=data/movehead_cache/disentangle_probe_proto.json $PY eval/probe_disentangle.py
echo "=== 4. perplayer lostyle (Matilda posthoc)"
PH_CKPT=data/movehead_cache/checkpoints/base_hi/posthoc_lostyle_3k.pt $PY eval/eval_perplayer.py --set lostyle
echo "=== 5. perplayer hi3k"; $PY eval/eval_perplayer.py --set hi3k
echo "=== 6. CIs"; $PY eval/compute_cis.py
echo "CASCADE DONE"
