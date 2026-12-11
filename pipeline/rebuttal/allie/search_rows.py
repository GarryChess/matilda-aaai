"""E4b step 1 (CPU): the stratified row sample for Allie-Adaptive-Search.

From the policy-only rows (runs/allie/allie_rows.parquet; clean v2, matched to full games),
blitz only (Allie is a blitz model): every style_query 3000+ row, 1,500 hi2800_query 3000+
rows, and 3,000 rows each at 2800-2900 / 2900-3000 (style_query + hi2800_query) and
2500-2800 (the style_query 50k sample). Seed 23. Keeps split/shard_file/row so Maia-3 and
Matilda score the same rows; carries the game prefix inputs (Elos, time control, UCI moves).

  python rebuttal/allie/search_rows.py
"""
import os

import numpy as np, pandas as pd

SRC, OUT = os.environ.get("RUN_ROOT", ".") + "/runs/allie", os.environ.get("RUN_ROOT", ".") + "/runs/allie_search"
d = pd.read_parquet(f"{SRC}/allie_rows.parquet")
rows = pd.read_parquet(f"{SRC}/rows.parquet", columns=["shard_file", "row"])
rows["row_id"] = np.arange(len(rows))
d = d.merge(rows, on=["shard_file", "row"], how="left", validate="one_to_one")
d = d[d.time_class == "blitz"]
rng = np.random.default_rng(23)
e, sq = d.elo_self.values, d.split.values == "style_query"


def take(mask, n):
    idx = np.flatnonzero(mask)
    return idx if n is None or len(idx) <= n else np.sort(rng.choice(idx, n, replace=False))


strata = {"3000+ style_query (all)": take(sq & (e >= 3000), None),
          "3000+ hi2800_query": take(~sq & (e >= 3000), 1500),
          "2900-3000": take((e >= 2900) & (e < 3000), 3000),
          "2800-2900": take((e >= 2800) & (e < 2900), 3000),
          "2500-2800": take(d.set.values == "s2500", 3000)}
s = pd.concat([d.iloc[i].assign(stratum=k) for k, i in strata.items()], ignore_index=True)
g = pd.read_parquet(f"{SRC}/games_uci.parquet").set_index("game_id").loc[s.game_id]
s["welo"], s["belo"], s["tc"] = g.welo.values, g.belo.values, g.tc.values
s["prefix"] = [" ".join(u.split()[:k]) for u, k in zip(g.uci.values, s.ply.values)]
assert all(u.split()[k] == t for u, k, t in zip(g.uci.values, s.ply.values, s.target_move.values))
s = s.sample(frac=1, random_state=23).reset_index(drop=True)  # mix strata across workers/chunks
s.insert(0, "sample_id", np.arange(len(s)))
os.makedirs(OUT, exist_ok=True)
s.to_parquet(f"{OUT}/sample.parquet", index=False)
print(s.stratum.value_counts().to_dict(), "players:", s.player.nunique(), "rows:", len(s))
