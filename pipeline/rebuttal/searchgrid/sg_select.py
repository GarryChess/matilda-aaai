"""Search grid, step 1: choose the held-out positions for the depth x top-k x time grid.

Pool: the search-allocation probe's TEST players (search_policy_fit.py split: 50/50 by player,
RandomState(0)) -- the rows of data/camera/analysis/sa56_depth_rows_s0.parquet. These players are
held out from the probe fit and from the depth-aware fine-tune (depth_ft.py), and their rows are
the strict-clean evaluation rows of the main benchmark (style_query, hi2800_query), so they were
never trained on by the final model either. Blitz only (tc_base + 40 tc_inc < 480).

Stratified draw of N positions (default 10,000; RandomState(SEED)) over 3 Elo bands
(2500-2800, 2800-3000, 3000+) x 8 ply bins (1-6, 7-12, 13-18, 19-24, 25-30, 31-40, 41-60, 61+):
equal allocation per cell, capped by availability, leftover redistributed to cells with rows to
spare. Each row carries `w_pop` = (cell's pool rows) / (cell's sampled rows), so population-weighted
means can be reported next to the stratified ones.

For every chosen row it records the FEN and the 16 Maia-3 candidate moves (sa56 task files, same
slot order as the cache's cand_idx) and each slot's Maia-3 rank (0 = top, from cand_logit; -1 =
empty slot), which defines "the prior's top-k".

  ../env/venv/bin/python rebuttal/searchgrid/sg_select.py            ($RUN_ROOT/code)
  -> data/sg/positions.parquet, data/sg/tasks/chunk_XXXXX.parquet (CHUNK rows each), data/sg/select.json
Feeds: supplement search-grid section; numbers.json `search_grid`.
"""
import glob, json, os

import numpy as np, pandas as pd

N = int(os.environ.get("N", "10000")); SEED = int(os.environ.get("SEED", "0")); CHUNK = int(os.environ.get("CHUNK", "25"))
A = "data/camera/analysis"; OUT = "data/sg"
BANDS = [("2500-2800", 2500, 2800), ("2800-3000", 2800, 3000), ("3000+", 3000, 99999)]
PLY = [("1-6", 1, 6), ("7-12", 7, 12), ("13-18", 13, 18), ("19-24", 19, 24), ("25-30", 25, 30),
       ("31-40", 31, 40), ("41-60", 41, 60), ("61+", 61, 9999)]


def band_of(e):
    for name, lo, hi in BANDS:
        if lo <= e < hi:
            return name
    return None


def plybin_of(p):
    for name, lo, hi in PLY:
        if lo <= p <= hi:
            return name
    return None


def main():
    os.makedirs(f"{OUT}/tasks", exist_ok=True)
    rows = pd.read_parquet(f"{A}/sa56_depth_rows_s0.parquet", columns=["base", "pid", "elo", "row"])
    f = pd.read_parquet(f"{A}/search_policy_rows_s0.parquet", columns=["src_dir", "shard", "row", "ply", "tc_base", "tc_inc", "clk_self"])
    f["base"] = f.src_dir + "__" + f.shard + ".npz"
    rows = rows.merge(f[["base", "row", "ply", "tc_base", "tc_inc", "clk_self"]], on=["base", "row"])
    rows = rows[(rows.tc_base + 40 * rows.tc_inc) < 480].copy()
    rows["band"] = [band_of(e) for e in rows.elo]
    rows["plybin"] = [plybin_of(p) for p in rows.ply]
    rows = rows.dropna(subset=["band", "plybin"]).reset_index(drop=True)
    cells = rows.groupby(["band", "plybin"]).size()
    rng = np.random.RandomState(SEED)
    alloc = {c: 0 for c in cells.index}
    left = N
    while left > 0:  # equal allocation, redistribute what small cells cannot take
        open_ = [c for c in cells.index if alloc[c] < cells[c]]
        if not open_:
            break
        share = max(1, left // len(open_))
        for c in open_:
            take = min(share, cells[c] - alloc[c], left)
            alloc[c] += take; left -= take
            if left == 0:
                break
    pick = []
    for c, k in alloc.items():
        g = rows[(rows.band == c[0]) & (rows.plybin == c[1])]
        s = g.sample(k, random_state=rng).copy()
        s["w_pop"] = len(g) / k
        pick.append(s)
    P = pd.concat(pick).reset_index(drop=True)
    # FEN + candidate slots from the sa56 task files
    src_of = {}
    for tf in glob.glob("data/sa56/tasks/*/*.parquet"):
        t = pd.read_parquet(tf, columns=["src", "row", "fen", "cands"])
        for s_, r_, fe, ca in zip(t.src, t.row, t.fen, t.cands):
            src_of[(s_.replace("//", "__") + ".npz", int(r_))] = (fe, list(ca))
    P["fen"] = [src_of[(b, int(r))][0] for b, r in zip(P.base, P.row)]
    P["cands"] = [src_of[(b, int(r))][1] for b, r in zip(P.base, P.row)]
    # prior rank of each slot (0 = Maia-3's top choice), from the cache's cand_logit
    rank = [None] * len(P)
    for b, g in P.groupby("base"):
        z = np.load(f"data/movehead_cache/{b.split('__')[0]}/{b}", mmap_mode="r")
        cl, cv = z["cand_logit"], z["cand_valid"]
        for i, r in zip(g.index, g.row):
            l_ = np.where(cv[r] > 0, cl[r].astype(np.float32), -1e9)
            rk = np.full(16, -1, np.int8); order = np.argsort(-l_, kind="stable")
            nv = int((cv[r] > 0).sum()); rk[order[:nv]] = np.arange(nv)
            rank[i] = rk
    P["prior_rank"] = rank
    P["pos_id"] = np.arange(len(P))
    P.to_parquet(f"{OUT}/positions.parquet", index=False)
    for i in range(0, len(P), CHUNK):
        P.iloc[i:i + CHUNK][["pos_id", "fen", "cands", "prior_rank"]].to_parquet(f"{OUT}/tasks/chunk_{i // CHUNK:05d}.parquet", index=False)
    meta = {"n": int(len(P)), "players": int(P.pid.nunique()), "pool_rows_blitz": int(len(rows)),
            "cells": {f"{b}|{p}": {"pool": int(cells[(b, p)]), "sample": int(alloc[(b, p)])} for (b, p) in cells.index},
            "chunks": int((len(P) + CHUNK - 1) // CHUNK), "seed": SEED}
    json.dump(meta, open(f"{OUT}/select.json", "w"), indent=1)
    print(json.dumps({k: meta[k] for k in ("n", "players", "pool_rows_blitz", "chunks")}))


if __name__ == "__main__":
    main()
