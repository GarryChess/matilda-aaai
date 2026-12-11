"""sa56 full scale: join finished depth outputs into per-shard engine sidecars.

data/sa56/scale_out/d<D>/<side>/<split>/chunk_*.parquet  ->  data/movehead_cache/sa56_d<D>/<shard>.npz
with the train_rb sidecar schema: sf_cp (n,16; -32001 = not scored), sf_rank (n,16; 1 = best among
scored), sf_valid (n,). Rows never annotated at that depth have sf_valid 0. Rerunnable: rebuilds
from every chunk present, so it can be run while the spot run is still finishing.

  ../env/venv/bin/python rebuttal/searchalloc/join_scale.py 6 10 21      (from code/)
Feeds: supplement search-allocation section (depth ladder / end-to-end); numbers.json `search_depth`.
"""
import glob, os, sys
from collections import defaultdict

import numpy as np, pandas as pd

MISS = -32001
for D in [int(x) for x in sys.argv[1:]]:
    per = defaultdict(list)
    fs = sorted(glob.glob(f"data/sa56/scale_out/d{D}/*/*/*.parquet"))
    for f in fs:
        o = pd.read_parquet(f, columns=["src", "row", "cp", "sf_rank"])
        for s_, r_, cp, rk in zip(o.src, o.row, o.cp, o.sf_rank):
            per[s_.replace("//", "__") + ".npz"].append((int(r_), np.asarray(cp, np.int32), np.asarray(rk, np.int8)))
    out = f"data/movehead_cache/sa56_d{D}"
    os.makedirs(out, exist_ok=True)
    nrows = 0
    for b, lst in per.items():
        n = len(np.load(f"data/movehead_cache/{b.split('__')[0]}/{b}", mmap_mode="r")["target"])
        cp = np.full((n, 16), MISS, np.int32); rk = np.zeros((n, 16), np.int8); v = np.zeros(n, np.int8)
        for r_, c, k in lst:
            cp[r_, :len(c)] = c; rk[r_, :len(k)] = k; v[r_] = 1
        np.savez(f"{out}/{b}.tmp.npz", sf_cp=cp, sf_rank=rk, sf_valid=v)
        os.replace(f"{out}/{b}.tmp.npz", f"{out}/{b}")
        nrows += len(lst)
    print(f"d{D}: {len(fs)} chunks, {nrows:,d} rows, {len(per)} shards -> {out}", flush=True)
