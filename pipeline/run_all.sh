#!/bin/bash
# One-command reproduction of every v2 result. IDEMPOTENT: each stage is skipped
# when its output already exists (delete an output or set FORCE_TRAIN=1 /
# FORCE_EVAL=1 to redo). Run from the repo root:
#
#   bash run_all.sh                    # reuse everything that exists
#   FORCE_EVAL=1 bash run_all.sh       # re-run evals + tables only
#   EVAL_ONLY=1 bash run_all.sh        # REPRODUCE Part 0: skip stages 1-5,
#                                      # recompute the headline evals from the
#                                      # `eval` mirror bundle and diff each
#                                      # against its mirrored copy
#   ALLOW_PAID=1 bash run_all.sh       # permit Cloud Run SF annotation
#
# Stages: extract -> split -> featurize -> SF sidecars -> train -> eval -> tables.
# Raw data by email ((anonymous at the moment)) skips stages 1-2 entirely.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
DEVICE=${DEVICE:-mps}
EVAL_ONLY=${EVAL_ONLY:-0}
echo "== v2 run_all $(date) (DEVICE=$DEVICE)"
# DEVICE feeds featurization only; train/eval pick MPS-if-available, else CPU
# (no CUDA path -- see REPRODUCE Hardware guidance). Print the truth up front:
$PY -c "import torch; print('   torch backend for train/eval:', 'mps' if torch.backends.mps.is_available() else 'cpu (expect 2-5x MPS wall-clock; strict exactness is an MPS claim)')" 2>/dev/null || true

stage() { echo; echo "== [$1] $2"; }
have() { [ -e "$1" ]; }

if [ "$EVAL_ONLY" != 1 ]; then

# ---- 1. extraction (skipped per-month via _DONE markers; needs data/lichess dumps)
stage 1 "extraction (per-month _DONE markers; add months to arrays to extend)"
if ls data/lichess/lichess_db_standard_rated_*.pgn.zst >/dev/null 2>&1; then
  for M in 2025-06 2025-07 2025-08 2025-09 2025-10 2025-11 2025-12 2026-01 2026-02 2026-03 2026-04 2026-05; do
    have "data/lichess/lichess_db_standard_rated_$M.pgn.zst" || continue
    have "data/positions/style_raw_tc/$M/_DONE" || $PY extract/extract_style_players.py --month "$M" --out-name style_raw_tc
    have "data/positions/hi2800_raw/$M/_DONE" || $PY extract/extract_style_players.py --month "$M" --out-name hi2800_raw --mover-min-elo 2800 --cap-per-player 3000
    have "data/positions/lostyle_raw/$M/_DONE" || $PY extract/extract_style_players.py --month "$M" --out-name lostyle_raw \
      --min-elo 1000 --mover-min-elo 1000 --mover-max-elo 2500 --player-hash-mod 500
    have "data/positions/loelo_eval/$M.parquet" || $PY extract/extract_loelo_eval.py --month "$M"
  done
else
  echo "   no dumps in data/lichess -> assuming positions/ already populated (Path A)"
fi

# ---- 2. selection + splits (skipped when manifest exists)
stage 2 "selection + splits"
have data/positions/style_players_tc.json   || $PY extract/select_style_players_tc.py --raw-name style_raw_tc
have data/positions/hi2800_manifest.json    || $PY extract/process_hi2800.py
have data/positions/hi3k_manifest.json      || $PY extract/process_hi3k.py
have data/positions/lostyle_manifest.json   || $PY extract/select_lostyle_players.py

# ---- 3. featurization (featurizer skips existing npz shard-by-shard)
stage 3 "Maia-3 featurization (per-shard resume)"
for s in style_support_tc:style_support style_query_tc:style_query style_heldout_tc:style_heldout \
         base_extra:base_extra hi2800_support:hi2800_support hi2800_query:hi2800_query hi2800_heldout:hi2800_heldout \
         hi3k_support:hi3k_support hi3k_query:hi3k_query hi3k_heldout:hi3k_heldout \
         lostyle_support:lostyle_support lostyle_query:lostyle_query lostyle_heldout:lostyle_heldout; do
  src=${s%%:*}; dst=${s##*:}
  [ -d "data/positions/$src" ] || continue
  n_par=$(ls "data/positions/$src" 2>/dev/null | grep -c parquet || true)
  n_npz=$(ls "data/movehead_cache/$dst" 2>/dev/null | grep -c npz || true)
  [ "$n_par" = "$n_npz" ] || $PY extract/featurize_maia3_only.py --positions "data/positions/$src" --out "data/movehead_cache/$dst" --device "$DEVICE"
done

# ---- 4. SF sidecars (reuse local sf_out; else GCS mirror; else Cloud Run if ALLOW_PAID=1)
stage 4 "engine-score files (Stockfish annotations per shard)"
if ! have data/movehead_cache/sf_sidecar; then
  if ! ls data/sf_out/wave*/task_*.parquet >/dev/null 2>&1; then
    echo "   fetching engine annotations from the public mirror (anonymous HTTPS, no account needed)"
    $PY tools/fetch_mirror.py sf_out || true
  fi
  if ls data/sf_out/wave*/task_*.parquet >/dev/null 2>&1; then
    $PY annotate/join_sf_sidecars.py
  elif [ "$ALLOW_PAID" = 1 ]; then
    echo "   no annotations anywhere: build tasks + run the Cloud Run job per PIPELINE.md 4 (PAID)"; exit 1
  else
    echo "   ERROR: no engine annotations and the mirror fetch failed; rerun with network, or ALLOW_PAID=1 to annotate"; exit 1
  fi
fi

# ---- 5. training (skip when checkpoint exists; FORCE_TRAIN=1 retrains the canonical chain)
stage 5 "training (MPS reproduces to ~3 decimals, not bit-for-bit; all rngs = RandomState(0))"
CK=data/movehead_cache/checkpoints
if [ "$FORCE_TRAIN" = 1 ]; then
  rm -f $CK/base_hi/base_hi.pt $CK/base_hi/style_token_hi.pt \
        $CK/base_elite/base_3k.pt $CK/base_elite/style_token_3k.pt
fi
have $CK/base/base_h8_tc.pt         || $PY train/train_base_tc.py 4
have $CK/base_hi/sf_smoke_twinA.pt  || $PY train/train_sf_smoke.py A 3
have $CK/base_hi/sf_smoke_twinB.pt  || $PY train/train_sf_smoke.py B 3
if [ -d data/movehead_cache/sf_sidecar_lc0 ]; then
  have $CK/base_hi/sf_smoke_twinB_lc0.pt || $PY train/train_sf_smoke.py B 3 lc0
fi
have $CK/base_hi/base_hi.pt         || $PY train/train_base_hi.py 4 4
have $CK/base_hi/style_token_hi.pt  || $PY train/train_style_token_hi.py 4 32
have $CK/base_elite/base_3k.pt      || $PY train/train_base_3k.py 3 1e-4
have $CK/base_elite/style_token_3k.pt || \
  BASE_CKPT=$CK/base_elite/base_3k.pt STYLE_OUT=$CK/base_elite/style_token_3k.pt \
  $PY train/train_style_token_hi.py 4 32
have data/movehead_cache/posthoc_lostyle.json || $PY train/fit_embeddings_posthoc.py \
  --support lostyle_support --query lostyle_query --manifest lostyle_manifest.json --tag lostyle

fi  # EVAL_ONLY: stages 1-5 skipped (the `eval` bundle ships caches + checkpoints)

if [ "$EVAL_ONLY" = 1 ]; then
# ---- 6 (Part 0). recompute the headline artifacts; diff vs the mirrored copies
stage 6 "evaluation (Part 0: headline artifacts recomputed from mirrored checkpoints + eval caches)"
recompute() {  # recompute <artifact> <cmd...>: keep the mirrored copy, rerun, diff
  out=data/movehead_cache/$1; shift
  if [ -e "$out" ] && [ ! -e "$out.mirror" ]; then cp "$out" "$out.mirror"; fi
  "$@"
  if [ -e "$out.mirror" ]; then $PY tools/diff_artifacts.py "$out.mirror" "$out"; fi
}
export BASE_CKPT=data/movehead_cache/checkpoints/base_elite/base_3k.pt
export STYLE_CKPT=data/movehead_cache/checkpoints/base_elite/style_token_3k.pt
recompute band_eval_elite.json \
  env OUT_JSON=data/movehead_cache/band_eval_elite.json $PY eval/eval_bands_hi.py
if have data/movehead_cache/seen_key_mask_style_query_tc.npy; then
  recompute band_eval_seenkey_elite.json \
    env OUT_JSON=data/movehead_cache/band_eval_seenkey_elite.json $PY eval/eval_bands_hi_masked.py
fi
unset BASE_CKPT STYLE_CKPT
recompute loelo_eval_bands.json $PY eval/eval_loelo.py
if [ -d data/movehead_cache/sf_sidecar_lc0 ] && have data/movehead_cache/checkpoints/base_hi/sf_smoke_twinB_lc0.pt; then
  recompute engine_twins.json $PY eval/eval_engine_twins.py
fi
echo "   CI/fit artifacts (cis_elite.json, posthoc/k-shot, breakdowns) come from the"
echo "   mirror; Part 1 (full caches) recomputes them too."
else
# ---- 6. evaluation (cheap; FORCE_EVAL=1 or missing output re-runs)
stage 6 "evaluation"
run_eval() {
  if [ "$FORCE_EVAL" = 1 ] || ! have "data/movehead_cache/$2"; then
    $PY "eval/$1"
  else
    echo "   skip $1 ($2 exists)"
  fi
}
run_eval eval_bands_hi.py band_eval_hi.json
# canonical model (Matilda) evaluation artifacts
export BASE_CKPT=data/movehead_cache/checkpoints/base_elite/base_3k.pt
export STYLE_CKPT=data/movehead_cache/checkpoints/base_elite/style_token_3k.pt
if [ "$FORCE_EVAL" = 1 ] || ! have data/movehead_cache/band_eval_elite.json; then
  OUT_JSON=data/movehead_cache/band_eval_elite.json $PY eval/eval_bands_hi.py
fi
if [ "$FORCE_EVAL" = 1 ] || ! have data/movehead_cache/cis_elite.json; then
  bash run_matilda_cascade.sh    # per-row dumps, post-hoc + k-shot fits, bootstrap CIs
fi
MODEL_TAG=_elite run_eval eval_breakdowns.py breakdowns_elite.json
run_eval eval_famous.py famous_players_elite.json
run_eval probe_disentangle.py disentangle_probe_elite.json
if [ "$FORCE_EVAL" = 1 ] || ! have data/movehead_cache/robustness_slices_elite.json; then
  $PY eval/robustness_slices.py
fi
if have data/movehead_cache/seen_key_mask_style_query_tc.npy; then
  if [ "$FORCE_EVAL" = 1 ] || ! have data/movehead_cache/band_eval_seenkey_elite.json; then
    OUT_JSON=data/movehead_cache/band_eval_seenkey_elite.json $PY eval/eval_bands_hi_masked.py
  fi
fi
unset BASE_CKPT STYLE_CKPT

# appendix/supplement experiments
run_eval eval_dual_depth.py dual_depth.json               # depth-21/30s receipt
if [ "$FORCE_EVAL" = 1 ] || ! have data/movehead_cache/sibling_audit.json; then
  $PY eval/audit_siblings.py                              # game-identity masks + audit
fi
if [ "$FORCE_EVAL" = 1 ] || ! have data/movehead_cache/disentangle_probe.json; then
  STYLE_CKPT=data/movehead_cache/checkpoints/base_hi/style_token_hi.pt \
  PH_CKPT=data/movehead_cache/checkpoints/base_hi/posthoc_lostyle.pt \
  OUT_JSON=data/movehead_cache/disentangle_probe.json \
  $PY eval/probe_disentangle.py                           # Base-era probe (training appendix)
fi
if [ "$FORCE_EVAL" = 1 ] || ! have data/movehead_cache/band_eval_pre3b_clean.json; then
  BASE_CKPT=data/movehead_cache/checkpoints/base_hi/base_hi_pre3b.pt \
  STYLE_CKPT=data/movehead_cache/checkpoints/base_hi/style_token_hi_pre3b.pt \
  OUT_JSON=data/movehead_cache/band_eval_pre3b_clean.json \
  $PY eval/eval_bands_hi.py                               # annotation-coverage ablation
fi
run_eval eval_loelo.py loelo_eval_bands.json
$PY eval/audit_numbers.py   # always: cheap, and regenerates the seen-key masks' inputs
run_eval tag_moves.py move_tags.parquet
run_eval eval_breakdowns.py breakdowns.json
# (legacy famous_players.json is a mirrored Base-era artifact; eval_famous now
# writes the elite json above -- the old second invocation guarded on a file
# it never produced, so it re-ran on every pass)
if have data/movehead_cache/seen_key_mask_style_query_tc.npy; then
  run_eval eval_bands_hi_masked.py band_eval_hi_seenkey.json
fi
run_eval probe_elo_response.py elo_response_probe.json
# engine-family twin (tab:engines): only after the lc0 wave is joined + twin C trained (PIPELINE 4b)
if [ -d data/movehead_cache/sf_sidecar_lc0 ] && have data/movehead_cache/checkpoints/base_hi/sf_smoke_twinB_lc0.pt; then
  run_eval eval_engine_twins.py engine_twins.json
fi
# search-allocation probe (supplement): needs the raw sf_out waves (Part 1 scope).
# stage 0 (search_cost_receipt.json) is a one-off hardware timing measurement,
# mirrored rather than auto-run; the fit falls back to the ratio band without it.
if ls data/sf_out/wave*/task_*.parquet >/dev/null 2>&1; then
  run_eval search_policy_dump.py search_policy_rows.parquet
  if [ "$FORCE_EVAL" = 1 ] || ! have data/movehead_cache/search_policy_demo.json; then
    $PY eval/search_policy_fit.py
  fi
fi
# ground-truth dataset/experiment sizes (idempotent, manifest-first; feeds
# RESULTS T0 and the dataset-size prose locks). EVAL_ONLY uses the mirrored copy.
if [ "$EVAL_ONLY" != 1 ]; then
  if [ "$FORCE_EVAL" = 1 ] || ! have data/movehead_cache/dataset_stats.json; then
    $PY tools/dataset_stats.py
  fi
fi

fi  # EVAL_ONLY

# ---- 6b. filter conformance (fails the run on any filter violation)
stage 6b "filter conformance"
if [ "$EVAL_ONLY" = 1 ]; then
  $PY tools/verify_data.py --eval-only     # exact row/player counts, eval splits
  $PY tools/verify_filters.py --eval-only
else
  $PY tools/verify_data.py     # exact row/player counts per split
  $PY tools/verify_filters.py
fi
# After a retrain (Part 2), paper numbers verify in retrain-tolerance mode:
# model-derived checks widen (PASS≈), data-derived stay exact, structural
# invariants are enforced. RETRAINED=1 can also be passed explicitly when
# verifying against previously retrained checkpoints.
if [ "$FORCE_TRAIN" = 1 ]; then RETRAINED=1; fi
RETRAINED=${RETRAINED:-0} $PY tools/verify_paper_numbers.py   # hand-typed prose numbers vs artifacts (fails the run on drift)

# ---- 6c. paper figures (regenerate from the result JSONs)
stage 6c "figures"
$PY figures/make_ci_figures.py
$PY figures/make_breakdown_figures.py
$PY figures/make_disentanglement_figure.py
$PY figures/make_famous_style_figure.py
$PY tools/make_paper_tables.py

# ---- 7. results tables
stage 7 "results tables -> RESULTS.md"
$PY tools/make_results_tables.py
echo; echo "== DONE $(date) — see RESULTS.md"
if [ "$EVAL_ONLY" = 1 ]; then
  echo "Part 0 receipt: every recomputed artifact above PASSed its .mirror diff;"
  echo "run \`git diff RESULTS.md ../paper/shared/tables\` — nothing should change"
  echo "beyond the generation timestamp at the top of RESULTS.md."
fi
