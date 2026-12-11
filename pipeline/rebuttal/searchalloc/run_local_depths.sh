#!/bin/bash
# sa56 step 2: annotate the multi-depth sample at depth 6 and 10 locally with Stockfish 17.1
# (official release binary), production settings, 16 parallel single-thread engines.
#   bash rebuttal/searchalloc/run_local_depths.sh        (from pipeline/)
set -euo pipefail
SF=${SF:-data/sa56/bin/stockfish-17.1-apple-silicon}
for D in 6 10; do
  find data/sa56/tasks -name 'task_*.parquet' | sort | while read t; do
    w=$(basename $(dirname $t)); echo "$t data/sa56/out_d$D/$w/$(basename $t)"; done |
  xargs -P 16 -n 2 env ENGINE_CMD=$SF DEPTH=$D TIMEOUT_S=10 NO_DUAL=1 STOCKFISH_HASH_MB=192 \
      STOCKFISH_THREADS=1 LOG_EVERY=1000000 .venv/bin/python rebuttal/cluster/sf_file_worker.py >/dev/null
  echo "depth $D done: $(find data/sa56/out_d$D -name '*.parquet' | wc -l) files"
done
