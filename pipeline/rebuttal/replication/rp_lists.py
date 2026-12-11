"""Replication (rp_) step 4a: work lists for Maia-3 featurization and Stockfish annotation.

  feat  -> data/rp_lists/<split>_feat.txt   "positions parquet  out npz  KEEP mask" per shard, consumed by
           rebuttal/cluster/feat_array.sbatch (rebuttal/featurize_fix.py: Maia-3 23M, the corrected
           featurizer; only KEEP rows are run, excluded rows keep zero placeholders).
  sf    -> data/sf_tasks/<split>/task_NNNNN.parquet (src '<split>//positions_NNNN', row, fen, cands[16],
           dual=False) for every KEEP row with a valid target, from the featurized npz (candidate
           UCIs via annotate/build_sf_tasks.cands_for), and data/rp_lists/<split>_sf.txt "task out" lines
           for rebuttal/cluster/sf_array.sbatch (Stockfish 17.1, depth 14, 10 s cap, 1 thread,
           192 MB hash = the v8 protocol).
Feeds numbers.json section `replication`.

  [RP_SPLIT=rp_early] ../env/venv/bin/python rebuttal/replication/rp_lists.py feat|sf
"""
import glob, os, sys
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, "annotate"); sys.path.insert(0, "lib")
SPLIT = os.environ.get("RP_SPLIT", "rp_query")  # rp_query = all six months (paper); rp_early = early read
L = Path("data/rp_lists"); L.mkdir(parents=True, exist_ok=True)
shards = sorted(glob.glob(f"data/positions/{SPLIT}/positions_*.parquet"))
what = sys.argv[1]
if what == "feat":
    with open(L / f"{SPLIT}_feat.txt", "w") as f:
        for s in shards:
            st = Path(s).stem
            f.write(f"{s} data/movehead_cache/{SPLIT}/{SPLIT}__{st}.npz data/movehead_cache/{SPLIT}_masks/{SPLIT}__{st}.npy\n")
    print(f"{len(shards)} featurization lines")
elif what == "sf":
    from build_sf_tasks import cands_for
    T = Path(f"data/sf_tasks/{SPLIT}"); T.mkdir(parents=True, exist_ok=True)
    buf, part, rows = [], 0, 0
    for s in shards:
        st = Path(s).stem
        z = np.load(f"data/movehead_cache/{SPLIT}/{SPLIT}__{st}.npz")
        keep = np.load(f"data/movehead_cache/{SPLIT}_masks/{SPLIT}__{st}.npy") & (z["target"] >= 0)
        fen = pd.read_parquet(s, columns=["fen"]).fen.values
        for i in np.nonzero(keep)[0]:
            white = fen[i].split()[1] == "w"
            buf.append({"src": f"{SPLIT}//{st}", "row": int(i), "fen": fen[i],
                        "cands": cands_for(i, z["cand_idx"], z["cand_valid"], white), "dual": False})
            if len(buf) == 1000:
                pd.DataFrame(buf).to_parquet(T / f"task_{part:05d}.parquet", index=False); part += 1; rows += 1000; buf = []
    if buf:
        pd.DataFrame(buf).to_parquet(T / f"task_{part:05d}.parquet", index=False); part += 1; rows += len(buf)
    with open(L / f"{SPLIT}_sf.txt", "w") as f:
        for t in sorted(T.glob("task_*.parquet")):
            f.write(f"{t} data/sf_out/{SPLIT}/{t.name}\n")
    print(f"{rows:,} rows in {part} Stockfish tasks")
