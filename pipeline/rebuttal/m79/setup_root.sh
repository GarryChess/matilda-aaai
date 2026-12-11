#!/bin/bash
# m79 run root (item 3 of the camera-ready audit): the code tree with data/movehead_cache/<split>
# pointing at the Maia-3 79M caches, so rebuttal/train_rb.py (via train_m79.py) runs unchanged.
#   bash rebuttal/m79/setup_root.sh      (from the code root on the cluster)
set -euo pipefail
R=$RUN_ROOT; C=$R/code; M=$R/m79root
mkdir -p $M/data/movehead_cache
for d in lib train eval annotate rebuttal; do ln -sfn $C/$d $M/$d; done
ln -sfn $C/data/positions $M/data/positions
for s in style_support style_query base_extra hi2800_support hi2800_query hi3k_support hi3k_query loelo_train; do
  ln -sfn $C/data/movehead_cache/${s}_m79 $M/data/movehead_cache/$s
done
for d in exclusion_masks_v2 sf_sidecar_m79 checkpoints; do ln -sfn $C/data/movehead_cache/$d $M/data/movehead_cache/$d; done
echo "m79 root ready: $M"
