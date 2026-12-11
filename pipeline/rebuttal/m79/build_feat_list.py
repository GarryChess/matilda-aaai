"""Work list for the Maia-3 79M featurization (item 3 of the camera-ready audit): one line
"<positions parquet> <out npz> <mask npy>" per shard of every split the camera-ready recipe
trains or evaluates on. Output basenames match the 23M caches so masks and sidecars pair up.

Output : m79_featlist.txt (cwd = code root); unfinished shards first is not needed -- the
         featurizer skips finished outputs.
  python rebuttal/m79/build_feat_list.py > ../m79_featlist.txt
"""
import glob, os
from pathlib import Path

SPLITS = {"style_query": "style_query_tc", "hi2800_query": "hi2800_query", "hi3k_query": "hi3k_query",
          "hi3k_support": "hi3k_support", "hi2800_support": "hi2800_support", "base_extra": "base_extra",
          "style_support": "style_support_tc", "loelo_train": "loelo_train"}
R = os.path.abspath(".")
PARTS = {"loelo_train": 16}
for split, pq in SPLITS.items():
    for p in sorted(glob.glob(f"data/positions/{pq}/*.parquet")):
        base = f"{split}__{Path(p).stem}"
        line = f"{R}/{p} {R}/data/movehead_cache/{split}_m79/{base}.npz {R}/data/movehead_cache/exclusion_masks_v2/{base}.npy"
        if split in PARTS:  # monthly shards of ~150k rows: 16 blocks, merged by merge_parts_m79.py
            for i in range(PARTS[split]):
                print(f"{line} --part {i} --of {PARTS[split]}")
        else:
            print(line)
