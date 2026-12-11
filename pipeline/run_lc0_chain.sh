#!/usr/bin/env bash
# Waits for the lc0 wave to finish, then: download -> join -> twin C -> eval
# -> regenerate tables. Idempotent; safe to re-run. See REPRODUCE 4b.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
while true; do
  st=$(gcloud run jobs executions describe lc0-annotate-7dh2h --region us-central1 \
       --format="value(status.succeededCount,status.failedCount)" 2>/dev/null)
  ok=$(echo "$st" | awk '{print $1}'); bad=$(echo "$st" | awk '{print $2}')
  echo "$(date +%H:%M) wave: ok=$ok failed=${bad:-0}"
  [ "${ok:-0}" -ge 299 ] && break
  [ "${bad:-0}" -gt 0 ] && { echo "WAVE HAS FAILURES — stopping"; exit 1; }
  sleep 300
done
echo "=== wave complete; downloading"
mkdir -p data/engine_lc0/wave6_human
gsutil -m -q cp "gs://<bucket>/player_style/v2/engine_lc0/wave6_human/*" data/engine_lc0/wave6_human/
echo "=== joining -> sf_sidecar_lc0"
$PY annotate/join_sf_sidecars.py --src "data/engine_lc0/wave*" --out sf_sidecar_lc0
echo "=== twin C (lc0 features, seed-paired)"
$PY train/train_sf_smoke.py B 3 lc0
echo "=== engine twins eval"
$PY eval/eval_engine_twins.py
echo "=== tables"
$PY tools/make_paper_tables.py
echo "LC0 CHAIN DONE"
