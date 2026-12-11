"""sa56 deep tier: a stratified subsample of the full-scale rows for Stockfish depth DEEP (28).

Timing on 290 positions (time_deep.py, one thread, fresh hash): d28 = 200 s mean, 313 s p90, openings
235 s. The deep tier therefore runs on a subsample:
  eval   N_EVAL rows from the eval chunks (style_query, hi2800_query), half with ply <= 30 (the
         opening-prep hypothesis), the rest from later plies, each half stratified over the Elo bands
         2500-2800 / 2800-3000 / 3000+ (equal shares where rows allow)
  train  N_TRAIN rows from the train chunks, same ply split, so the depth-aware model sees the tier
Every chosen row is also in the full-scale d6/d10/d21 run and has d14, so all tiers are paired.
Writes data/sa56/scale_tasks_deep/<side>/<split>/deep_XXXXX.parquet (CHUNK rows) and the spot-runner
manifest (one 1-CPU task per chunk, cap CAP s per search).

  ../env/venv/bin/python rebuttal/searchalloc/build_deep_tasks.py <engine> <manifest.jsonl>   (from code/)
Feeds: supplement search-allocation section (depth ladder / end-to-end); numbers.json `search_depth`.
"""
import glob, json, os, sys

import chess, numpy as np, pandas as pd

engine, man = sys.argv[1], sys.argv[2]
N_EVAL, N_TRAIN = int(os.environ.get("N_EVAL", "40000")), int(os.environ.get("N_TRAIN", "20000"))
DEEP, CAP, CHUNK = int(os.environ.get("DEEP", "28")), os.environ.get("CAP", "600"), int(os.environ.get("CHUNK", "50"))
B = pd.read_parquet("../camera/benchmark/rows.parquet", columns=["shard", "row", "elo_self"])
code, py = os.path.abspath("."), os.path.abspath("../env/venv/bin/python")
rng = np.random.RandomState(0)
jobs = []
for side, n_want in (("eval", N_EVAL), ("train", N_TRAIN)):
    t = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"data/sa56/scale_tasks/{side}/*/*.parquet"))], ignore_index=True)
    t["ply"] = [chess.Board(f).ply() for f in t.fen]
    t["base"] = t.src.str.replace("//", "__") + ".npz"
    if side == "eval":
        t = t.merge(B.rename(columns={"shard": "base"}), on=["base", "row"], how="left")
        t["band"] = pd.cut(t.elo_self, [0, 2800, 3000, 9999], labels=["2500-2800", "2800-3000", "3000+"], right=False)
    else:
        t["band"] = "all"
    picks = []
    for op in (True, False):
        h = t[(t.ply <= 30) == op]
        bands = [b for b in h.band.dropna().unique()]
        per = (n_want // 2) // max(1, len(bands))
        take = [h[h.band == b].sample(min(per, int((h.band == b).sum())), random_state=0) for b in bands]
        got = pd.concat(take)
        short = n_want // 2 - len(got)  # fill from the largest band when a band is too small
        if short > 0:
            rest = h.drop(got.index)
            got = pd.concat([got, rest.sample(min(short, len(rest)), random_state=1)])
        picks.append(got)
    s = pd.concat(picks)
    for sp, g in s.groupby(s.src.str.split("//").str[0]):
        g = g.sort_values(["src", "row"])[["src", "row", "fen", "cands"]].assign(dual=False)
        os.makedirs(f"data/sa56/scale_tasks_deep/{side}/{sp}", exist_ok=True)
        for i, lo in enumerate(range(0, len(g), CHUNK)):
            p = os.path.abspath(f"data/sa56/scale_tasks_deep/{side}/{sp}/deep_{i:05d}.parquet")
            g.iloc[lo:lo + CHUNK].to_parquet(p, index=False)
            out = p.replace("scale_tasks_deep", f"scale_out/d{DEEP}")
            jobs.append({"id": f"sa56_d{DEEP}_{side}_{sp}_{i:05d}",
                         "command": f"cd {code} && mkdir -p {os.path.dirname(out)} && {py} rebuttal/cluster/sf_file_worker.py {p} {out}",
                         "env": {"ENGINE_CMD": engine, "DEPTH": str(DEEP), "TIMEOUT_S": CAP, "NO_DUAL": "1",
                                 "STOCKFISH_HASH_MB": "192", "STOCKFISH_THREADS": "1", "LOG_EVERY": "100000"},
                         "cpus": 1, "mem_gb": 2, "time": "08:00:00", "max_attempts": 8, "done": out, "tags": {"depth": DEEP}})
    print(f"{side}: {len(s)} rows ({int((s.ply <= 30).sum())} opening)", flush=True)
jobs.sort(key=lambda j: (0 if "_eval_" in j["id"] else 1, j["id"]))
with open(man, "w") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
print(f"{len(jobs)} tasks -> {man}")
