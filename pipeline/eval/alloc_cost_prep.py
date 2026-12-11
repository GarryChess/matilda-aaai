"""Search-allocation probe, cost measurement step 1: a seeded sample of strict-clean hi2800_query
evaluation positions with the prior's candidates in order (FEN + UCI list), for the timing tasks
(eval/alloc_cost_task.py). The first 1,000 are timed with Stockfish, the first 300 with Lc0.

  python eval/alloc_cost_prep.py CAMERA_DIR OUT_JSON     (cluster; rows.parquet under CAMERA_DIR/benchmark)

Feeds: technical supplement, "Search-allocation probe" (numbers.json section search_alloc ->
\\NSearchAlloc... macros; figure cam_search_alloc). Reproduction: release/reproduce/search_alloc.md.
"""
import json, sys

import chess, numpy as np, pandas as pd
sys.path.insert(0, "lib")
from move_vocab import ALL_MOVES, mirror_uci

cam, out = sys.argv[1:3]
r = pd.read_parquet(f"{cam}/benchmark/rows.parquet", columns=["split", "shard", "row", "keep_v2"])
r = r[(r["split"] == "hi2800_query") & r["keep_v2"]].reset_index(drop=True)
s = r.iloc[np.random.RandomState(0).choice(len(r), size=1000, replace=False)].reset_index(drop=True)
s["order"] = np.arange(len(s))
jobs = {}
for shard, g in s.groupby("shard", observed=True):
    stem = str(shard).split("__")[1].replace(".npz", "")
    ix = g["row"].values
    fens = pd.read_parquet(f"data/positions/hi2800_query/{stem}.parquet", columns=["fen"])["fen"].values[ix]
    z = np.load(f"data/movehead_cache/hi2800_query/{shard}")
    for o, f, c, v in zip(g["order"], fens, z["cand_idx"][ix], z["cand_valid"][ix]):
        b = chess.Board(f); mv = []
        for idx, ok in zip(c, v):  # stored in the prior's order
            if ok:
                u = ALL_MOVES[int(idx)]
                m = chess.Move.from_uci(u if b.turn else mirror_uci(u))
                if b.is_legal(m):
                    mv.append(m.uci())
        if mv:
            jobs[int(o)] = [f, mv]
J = [jobs[k] for k in sorted(jobs)]
json.dump({"positions": J, "sample": "hi2800_query strict-clean rows, RandomState(0), 1000 drawn"}, open(out, "w"))
print(len(J), "positions")
