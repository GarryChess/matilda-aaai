#!/usr/bin/env bash
# Reproduce the Go results (history-aware KataGo prior) from the public release bucket.
#
#   bash reproduce.sh verify    # download the released Go artifacts, check their SHA-256, re-score the
#                               # KGS checkpoints and rebuild the paper's Go tables and numbers (no engine)
#   bash reproduce.sh scratch   # run everything, engine included (KataGo; several hours on one Mac)
#
# Release bucket (public, no account needed):
#   https://matilda-aaai27-release.s3.amazonaws.com/index.html
# Files keep their repository paths (go_pipeline/data/...), and SHA256SUMS lists every file.
#
# Professional (GoGoD) game records are licensed and are NOT redistributed, and neither are the
# per-decision professional features, from which the games could be rebuilt. For the professional
# populations the release ships game IDs, metadata, trained checkpoints and per-row results (without
# the played move), so `verify` checks the published professional numbers from those files. To rerun
# the professional pipeline, fetch the games yourself (see `scratch` and ../release/DATA_AVAILABILITY.md).
#
# Requires: ../pipeline/.venv (bash ../pipeline/setup_venv.sh), curl, and for `scratch` KataGo v1.16.5.
set -euo pipefail
cd "$(dirname "$0")"
PY=../pipeline/.venv/bin/python
URL=https://matilda-aaai27-release.s3.amazonaws.com
MODE="${1:-verify}"

pull_release() {
  echo ">> downloading the Go files listed in SHA256SUMS ..."
  local sums; sums=$(mktemp)
  curl -fsS "$URL/SHA256SUMS" | grep '  go_pipeline/' > "$sums"
  ( cd .. && while read -r sha path; do
      if [ -f "$path" ] && [ "$(shasum -a 256 "$path" | cut -d' ' -f1)" = "$sha" ]; then continue; fi
      mkdir -p "$(dirname "$path")"
      curl -fsS -o "$path" "$URL/$path"
    done < "$sums"
    echo ">> checking SHA-256 ..."; shasum -a 256 -c --quiet "$sums" )
  rm -f "$sums"
}

case "$MODE" in
  verify)
    pull_release
    echo ">> re-scoring the KGS checkpoints from the released features and cache ..."
    $PY eval/eval_rerank.py --cache data/rerank_hist
    $PY eval/compute_metrics.py --cache data/rerank_hist
    $PY eval/robustness_disjoint.py --cache data/rerank_hist
    echo ">> rebuilding the paper's Go tables, figures and numbers ..."
    $PY tools/make_paper_tables.py --hist
    $PY figures/make_combined.py --hist
    ( cd ../pipeline && .venv/bin/python camera/make_numbers.py go )
    ;;
  scratch)
    echo ">> KGS amateurs: fetch the u-go.net records (extract/fetch_kgs.py), then:"
    echo "     caffeinate -i bash run_kgs_hist.sh"
    echo ">> Professionals: fetch the GoGoD records yourself with extract/fetch_pro.py (kifubara.app API;"
    echo "   licensed, not redistributed). The game IDs in data/positions_pro{,_pre}/meta.parquet from the"
    echo "   release select the same games. Then:"
    echo "     bash run_hist.sh"
    echo ">> Steps, costs and checks: ../release/reproduce/go.md"
    ;;
  *) echo "usage: bash reproduce.sh {verify|scratch}"; exit 1;;
esac
echo ">> done ($MODE)"
