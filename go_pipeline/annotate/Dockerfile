# Annotation worker image: KataGo (CPU/OpenCL build) + a strong-but-fast net +
# the worker. One Cloud Run task per shard, one isolated vCPU each.
FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
      katago python3 python3-numpy python3-pandas python3-pyarrow ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# The oracle net: a strong-but-FAST KataGo net (NOT the 18-block giant -- see
# REPRODUCE "annotation cost knobs"). Baked into the image so tasks need no
# network at run time. Override with a larger net only if accuracy demands it.
COPY net.bin.gz /app/net.bin.gz
COPY annotate/search.cfg /app/search.cfg
COPY annotate/annotate_worker.py /app/annotate_worker.py

# Each task: read one shard from GCS, annotate, write result back. TASK_INDEX
# (Cloud Run Jobs) selects the shard; completed shards are skipped by presence
# check so retries are safe and idempotent.
COPY annotate/entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh
ENTRYPOINT ["/app/entrypoint.sh"]
