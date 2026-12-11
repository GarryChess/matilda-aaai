"""Lc0 node-budget frontier, step 3: chunk outputs -> a NEW per-shard sidecar dir, same format
as annotate/join_sf_sidecars.py (sf_cp int32 (N,16) [-32001 = unscored], sf_rank int8,
sf_depth int16, sf_valid int8; unannotated rows sf_valid=0). Refuses to touch an existing dir.

  python rebuttal/lc0/join_frontier.py OUT_CHUNK_DIR sf_sidecar_lc0_n3200
"""
import glob, os, shutil, sys
import numpy as np, pandas as pd

SRC, NAME = sys.argv[1], sys.argv[2]
OUT = f"data/movehead_cache/{NAME}"
assert NAME.startswith("sf_sidecar_lc0_") and not os.path.exists(OUT), f"{OUT} exists / bad name"
d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{SRC}/chunk_*.parquet"))], ignore_index=True)
assert not d.duplicated(["src", "row"]).any()
shutil.rmtree(OUT + ".tmp", ignore_errors=True)  # a preempted earlier join
os.makedirs(OUT + ".tmp")
for src, g in d.groupby("src"):
    sd, stem = src.split("//")
    tag = f"{sd}__{stem}"
    n = len(np.load(f"data/movehead_cache/{sd}/{tag}.npz")["target"])
    cp = np.full((n, 16), -32001, np.int32); rk = np.zeros((n, 16), np.int8)
    dep = np.zeros(n, np.int16); val = np.zeros(n, np.int8)
    r = g.row.values
    cp[r] = np.stack(g.cp.values).astype(np.int32); rk[r] = np.stack(g.sf_rank.values).astype(np.int8)
    dep[r] = g.depth_reached.values.astype(np.int16); val[r] = 1
    np.savez_compressed(f"{OUT}.tmp/{tag}.npz", sf_cp=cp, sf_rank=rk, sf_depth=dep, sf_valid=val)
os.rename(OUT + ".tmp", OUT)
print(f"{len(d)} rows -> {d.src.nunique()} sidecars in {OUT}; s/pos mean {d.sec.mean():.3f}")
