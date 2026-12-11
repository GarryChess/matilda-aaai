"""Search grid, step 1b: add the 2500-2800 band to the grid sample.

sg_select.py draws from the search-allocation probe's test players, who are all rated 2800+; this
adds the benchmark's largest band. Pool: strict-clean (keep_v2) blitz rows of style_query (the
main benchmark's temporally held-out evaluation split) with mover Elo in [2500, 2800), restricted to
players with no row in the probe's training half or in the depth-aware fine-tune; these players'
EARLIER games are in the final model's training data (style_support), so the band is held out in
time, not by player -- stated in the supplement.
Stratified over the same 8 ply bins, PER_BIN rows each (default 500; RandomState(SEED+1)), with
population weights as in sg_select.py. FEN + candidate slots from the full-scale depth task files
(data/sa56/scale_tasks/eval/style_query), Maia-3 slot ranks from the cache's cand_logit.

  ../env/venv/bin/python rebuttal/searchgrid/sg_select_b2.py      ($RUN_ROOT/code)
  needs data/sg/benchmark_rows.parquet (= pipeline/data/camera/benchmark/rows.parquet)
  -> appends to data/sg/positions.parquet (pos_id 10000+), data/sg/tasks/chunk_00400+.parquet, select.json["b2"]
Feeds: supplement search-grid section; numbers.json `search_grid`.
"""
import glob, json, os, sys

import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from sg_select import PLY, plybin_of  # noqa: E402

PER_BIN = int(os.environ.get("PER_BIN", "500")); SEED = int(os.environ.get("SEED", "0")); CHUNK = int(os.environ.get("CHUNK", "25"))
OUT = "data/sg"


def main():
    P0 = pd.read_parquet(f"{OUT}/positions.parquet")
    if (P0.band == "2500-2800").any():
        print("b2 already present"); return
    r = pd.read_parquet(f"{OUT}/benchmark_rows.parquet", columns=["split", "shard", "row", "ply", "blitz", "elo_self", "player_id", "keep_v2"])
    r = r[(r.split == "style_query") & r.keep_v2 & r.blitz.astype(bool) & (r.elo_self >= 2500) & (r.elo_self < 2800)].copy()
    used = set(pd.read_parquet("data/camera/analysis/search_policy_rows_s0.parquet", columns=["pid"]).pid.unique())
    r = r[~r.player_id.isin(used)]
    r["plybin"] = [plybin_of(p) for p in r.ply]
    r = r.dropna(subset=["plybin"])
    tasks = pd.concat([pd.read_parquet(f, columns=["src", "row", "fen", "cands"]) for f in glob.glob("data/sa56/scale_tasks/eval/style_query/*.parquet")])
    tasks["base"] = tasks.src.str.replace("//", "__") + ".npz"
    r = r.rename(columns={"shard": "base"}).merge(tasks[["base", "row", "fen", "cands"]], on=["base", "row"])
    rng = np.random.RandomState(SEED + 1)
    pick = []
    for name, _, _ in PLY:
        g = r[r.plybin == name]
        k = min(PER_BIN, len(g))
        s = g.sample(k, random_state=rng).copy(); s["w_pop"] = len(g) / k
        pick.append(s)
    B = pd.concat(pick).reset_index(drop=True)
    B = B.rename(columns={"player_id": "pid", "elo_self": "elo"})
    B["band"] = "2500-2800"
    rank = []
    for b, g in B.groupby("base"):
        z = np.load(f"data/movehead_cache/{b.split('__')[0]}/{b}", mmap_mode="r")
        cl, cv = z["cand_logit"], z["cand_valid"]
        for i, rr in zip(g.index, g.row):
            l_ = np.where(cv[rr] > 0, cl[rr].astype(np.float32), -1e9)
            rk = np.full(16, -1, np.int8); order = np.argsort(-l_, kind="stable")
            nv = int((cv[rr] > 0).sum()); rk[order[:nv]] = np.arange(nv)
            rank.append((i, rk))
    rk_of = dict(rank)
    B["prior_rank"] = [rk_of[i] for i in B.index]
    start = int(P0.pos_id.max()) + 1
    B["pos_id"] = np.arange(start, start + len(B))
    cols = [c for c in P0.columns if c in B.columns]
    P = pd.concat([P0, B[cols]], ignore_index=True)
    P.to_parquet(f"{OUT}/positions.parquet", index=False)
    meta = json.load(open(f"{OUT}/select.json"))
    c0 = meta["chunks"]
    for j, i in enumerate(range(0, len(B), CHUNK)):
        B.iloc[i:i + CHUNK][["pos_id", "fen", "cands", "prior_rank"]].to_parquet(f"{OUT}/tasks/chunk_{c0 + j:05d}.parquet", index=False)
    nb2 = (len(B) + CHUNK - 1) // CHUNK
    meta["b2"] = {"n": int(len(B)), "players": int(B.pid.nunique()), "pool_rows": int(len(r)), "chunk_first": c0, "chunks": int(nb2),
                  "cells": {f"2500-2800|{n}": {"pool": int((r.plybin == n).sum()), "sample": int((B.plybin == n).sum())} for n, _, _ in PLY}}
    meta["chunks_total"] = c0 + nb2
    json.dump(meta, open(f"{OUT}/select.json", "w"), indent=1)
    print(json.dumps(meta["b2"]))


if __name__ == "__main__":
    main()
