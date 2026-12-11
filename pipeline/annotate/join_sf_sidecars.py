"""Join Cloud Run SF outputs into per-npz-shard sidecars.

Reads data/sf_out/wave*/task_*.parquet (src='dir//stem', row, cp[16], sf_rank[16],
depth_reached) and writes data/movehead_cache/sf_sidecar/<dir>__<stem>.npz with
full-shard-length arrays (unannotated rows: sf_valid=0):
    sf_cp int32 (N,16)  [-32001 = candidate unscored]
    sf_rank int8 (N,16)
    sf_depth int16 (N,)
    sf_valid int8 (N,)
Rerunnable/incremental: appends new waves onto existing sidecars.

  .venv/bin/python annotate/join_sf_sidecars.py                    # SF waves -> sf_sidecar
  .venv/bin/python annotate/join_sf_sidecars.py \
      --src "data/engine_lc0/wave*" --out sf_sidecar_lc0            # lc0 -> its OWN sidecar dir
"""
from __future__ import annotations
import argparse, glob
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

_ap = argparse.ArgumentParser()
_ap.add_argument("--src", default="data/sf_out/wave*", help="wave output dirs glob")
_ap.add_argument("--out", default="sf_sidecar", help="sidecar dir under data/movehead_cache")
_args = _ap.parse_args()
OUT = Path(f"data/movehead_cache/{_args.out}"); OUT.mkdir(parents=True, exist_ok=True)


def shard_len(src):
    d, stem = src.split("//")
    npz = glob.glob(f"data/movehead_cache/{d}/*__{stem}.npz")
    assert npz, f"no npz for {src}"
    return len(np.load(npz[0])["target"]), f"{d}__{stem}"


def run():
    by_src = defaultdict(list)
    for f in sorted(glob.glob(f"{_args.src}/task_*.parquet")):
        df = pd.read_parquet(f)
        for src, g in df.groupby("src", sort=False):
            by_src[src].append(g)
    print(f"{len(by_src)} npz shards have SF rows")
    total = 0
    for src, parts in by_src.items():
        n, tag = shard_len(src)
        p = OUT / f"{tag}.npz"
        if p.exists():
            z = np.load(p)
            cp, rk, dep, val = z["sf_cp"].copy(), z["sf_rank"].copy(), z["sf_depth"].copy(), z["sf_valid"].copy()
        else:
            cp = np.full((n, 16), -32001, np.int32); rk = np.zeros((n, 16), np.int8)
            dep = np.zeros(n, np.int16); val = np.zeros(n, np.int8)
        d = pd.concat(parts, ignore_index=True)
        rows = d.row.values
        cp[rows] = np.stack(d.cp.values).astype(np.int32)
        rk[rows] = np.stack(d.sf_rank.values).astype(np.int8)
        dep[rows] = d.depth_reached.values.astype(np.int16)
        val[rows] = 1
        np.savez_compressed(p, sf_cp=cp, sf_rank=rk, sf_depth=dep, sf_valid=val)
        total += len(d)
    print(f"joined {total:,} annotated rows into {len(by_src)} sidecars at {OUT}")


if __name__ == "__main__":
    run()
