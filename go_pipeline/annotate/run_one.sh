#!/usr/bin/env bash
# Annotate a single task file: run_one.sh <path/to/task_NNNN.jsonl>
# Band is inferred from the parent dir. Idempotent (skips existing output).
# Reads config from env: PY, MODEL_SEARCH, SEARCH_CFG, VISITS. Kept as its own
# file so `xargs -P N -n 1 bash annotate/run_one.sh` stays within command-length
# limits (an inline -I {} command with the model path is too long).
set -euo pipefail
t="$1"
band=$(basename "$(dirname "$t")")
n=$(basename "$t" .jsonl)
out="data/annotate/out/$band/$n.parquet"
[ -f "$out" ] && exit 0
mkdir -p "data/annotate/out/$band"
"${PY:?}" annotate/annotate_worker.py --task "$t" --model "${MODEL_SEARCH:?}" \
  --config "${SEARCH_CFG:-/tmp/search_local.cfg}" --visits "${VISITS:-100}" \
  --window 256 --out "$out"
