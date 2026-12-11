#!/usr/bin/env bash
# Fan out annotation across many isolated Cloud Run tasks, band by band.
#
# Design (the parallelism + fault-tolerance requirement):
#   - one Cloud Run Job execution per band; --tasks = that band's shard count.
#   - each task is one isolated 1-vCPU container annotating one small shard;
#     --parallelism sets how many run at once (hundreds), the rest queue.
#   - --max-retries lets a crashed/preempted task retry without touching others;
#     idempotent entrypoint makes retries safe (completed shards are skipped).
#   - bands run in order (claim first -- the headline), so partial progress
#     always covers the most important tranche first.
#
# Prereqs: image built + pushed; tasks uploaded to $BUCKET/tasks/<band>/;
# tasks_manifest.json gives per-band shard counts.
set -euo pipefail

PROJECT="${PROJECT:?}"; REGION="${REGION:-us-central1}"
BUCKET="${BUCKET:?gs://...}"; IMAGE="${IMAGE:?gcr.io/...}"
PARALLELISM="${PARALLELISM:-300}"; VISITS="${VISITS:-200}"

for BAND in claim mid; do
  N=$(python3 -c "import json;print(json.load(open('data/annotate/tasks_manifest.json'))['bands']['$BAND']['n_tasks'])")
  echo "=== band $BAND: $N shards, parallelism $PARALLELISM ==="
  gcloud run jobs deploy "annotate-$BAND" \
    --image "$IMAGE" --region "$REGION" --project "$PROJECT" \
    --tasks "$N" --parallelism "$PARALLELISM" --max-retries 3 \
    --cpu 1 --memory 2Gi --task-timeout 900s \
    --set-env-vars "BUCKET=$BUCKET,BAND=$BAND,VISITS=$VISITS" \
    --execute-now --wait
  # gather + completeness check before moving to the next band
  python3 annotate/gather.py --band "$BAND" --bucket "$BUCKET"
done
