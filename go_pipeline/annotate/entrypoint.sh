#!/usr/bin/env bash
# One Cloud Run Job task. Fault-tolerant + idempotent by design:
#   - CLOUD_RUN_TASK_INDEX picks this task's shard from the manifest.
#   - if the output already exists in GCS, skip (a retried/duplicate task is a
#     no-op, so at-least-once execution is safe).
#   - write to a temp object, then atomic-move to final, so a task killed
#     mid-write never leaves a half-written shard.
# No shared state between tasks; hundreds run concurrently on isolated vCPUs.
set -euo pipefail

BUCKET="${BUCKET:?set BUCKET}"                 # gs://matilda-go-annotate
BAND="${BAND:?set BAND}"                        # claim | mid  (processing order)
IDX="${CLOUD_RUN_TASK_INDEX:-0}"
TASK=$(printf "task_%04d.jsonl" "$IDX")
OUT=$(printf "task_%04d.parquet" "$IDX")

# skip if already done (idempotent retry)
if gsutil -q stat "$BUCKET/out/$BAND/$OUT" 2>/dev/null; then
  echo "shard $BAND/$OUT already complete; skipping"; exit 0
fi

gsutil -q cp "$BUCKET/tasks/$BAND/$TASK" /tmp/"$TASK"
python3 /app/annotate_worker.py \
  --task /tmp/"$TASK" --model /app/net.bin.gz --config /app/search.cfg \
  --visits "${VISITS:-200}" --out /tmp/"$OUT"
gsutil -q cp /tmp/"$OUT" "$BUCKET/out/$BAND/$OUT"
echo "shard $BAND/$OUT done"
