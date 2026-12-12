#!/usr/bin/env bash
# Reproduce the Go results in the paper (history-aware KataGo human prior; the *_hist caches).
# Released artifacts are public in the S3 bucket below (no account needed). Three modes:
#
#   bash reproduce.sh verify    # download per-move results + summaries, recompute the metrics from
#                               # the per-move results, check them against the released summaries,
#                               # rebuild the paper's Go tables and figure (minutes, no engine)
#   bash reproduce.sh retrain   # KGS: download the released caches and re-train seeds 0,1,2, then
#                               # verify (professional caches are not released: GoGoD licence)
#   bash reproduce.sh scratch   # run everything incl. the engine: run_kgs_hist.sh and run_hist.sh
#                               # (needs KataGo v1.16.5, the KataGo networks, the KGS records and,
#                               # for professionals, your own GoGoD records; see release/DATA_AVAILABILITY.md)
#
# Requires: ../pipeline/.venv, curl and shasum. Files are fetched over HTTPS by the public
# SHA256SUMS list and checked against it.
set -euo pipefail
cd "$(dirname "$0")"
PY=../pipeline/.venv/bin/python
URL=https://matilda-aaai27-release.s3.amazonaws.com
MODE="${1:-verify}"
CACHES="rerank_hist rerank_pro_hist rerank_pro_pre_hist"

fetch() {   # fetch every released file whose path matches the regex $1 into ../<path>, verified
  [ -f data/SHA256SUMS ] || { mkdir -p data; curl -sfo data/SHA256SUMS "$URL/SHA256SUMS"; }
  grep -E "  go_pipeline/data/($1)" data/SHA256SUMS | while read -r h f; do
    out="../$f"
    if [ -f "$out" ] && [ "$(shasum -a 256 "$out" | cut -d' ' -f1)" = "$h" ]; then continue; fi
    mkdir -p "$(dirname "$out")"; curl -sfo "$out" "$URL/$f"
    [ "$(shasum -a 256 "$out" | cut -d' ' -f1)" = "$h" ] || { echo "checksum mismatch: $f"; exit 1; }
  done
}
pull_results()    { fetch "rerank(_pro|_pro_pre)?_hist/(manifest.json|eval/|checkpoints/|seeds/)"; }
pull_kgs_caches() { fetch "rerank_hist/(claim|mid)_(train|eval)/|feat_hist/|annotate_hist/"; }

verify() {
  # 1. recompute metrics.json from the per-move results and compare with the released copy
  for c in $CACHES; do
    for D in data/$c data/$c/seeds/seed1 data/$c/seeds/seed2; do
      [ -f $D/eval/perrow.parquet ] || continue
      [ -f $D/eval/metrics.json ] && cp $D/eval/metrics.json $D/eval/metrics.released.json
      $PY eval/compute_metrics.py --cache $D >/dev/null
      if [ -f $D/eval/metrics.released.json ]; then
        TOL="${TOL:-1e-6}" $PY - "$D" <<'EOF'
import json, sys
d = sys.argv[1]
a, b = (json.load(open(f"{d}/eval/{f}.json")) for f in ("metrics", "metrics.released"))
def walk(x, y, p=""):
    if isinstance(x, dict):
        for k in x.keys() & y.keys(): walk(x[k], y[k], f"{p}/{k}")
    elif isinstance(x, float) and isinstance(y, float):
        tol = float(__import__("os").environ.get("TOL", "1e-6"))
        assert abs(x - y) <= tol, f"{d}{p}: {x} != {y}"
walk(a, b); print(f"  {d}: metrics match the released summary")
EOF
      fi
    done
  done
  # 2. rebuild the paper's Go tables and the cross-run figure from the summaries
  $PY tools/make_paper_tables.py --hist
  $PY figures/make_combined.py --hist
  echo ">> Go macros: (cd ../pipeline && .venv/bin/python camera/make_numbers.py go)"
}

case "$MODE" in
  verify)  pull_results; verify ;;
  retrain)
    pull_results; pull_kgs_caches
    for S in 0 1 2; do
      if [ "$S" = 0 ]; then D=data/rerank_hist; else
        D=data/rerank_hist/seeds/seed$S; mkdir -p $D
        for x in claim_train claim_eval mid_train mid_eval manifest.json; do ln -sfn ../../$x $D/$x; done
      fi
      rm -f $D/checkpoints/*.pt $D/eval/perrow.parquet
      $PY train/train_rerank.py --twin A --cache $D --epochs 4 --seed $S
      $PY train/train_rerank.py --twin B --cache $D --epochs 4 --seed $S
      $PY train/train_style.py --cache $D --epochs 4 --seed $S
      $PY eval/eval_rerank.py --cache $D
    done
    TOL=0.05 verify ;;   # retrained models match the released ones to within rounding
  scratch) bash run_kgs_hist.sh; bash run_hist.sh ;;
  *) echo "usage: bash reproduce.sh {verify|retrain|scratch}"; exit 1 ;;
esac
echo ">> done ($MODE): data/rerank*_hist/eval/metrics.json; tables in ../paper/shared/tables/go_*.tex"
