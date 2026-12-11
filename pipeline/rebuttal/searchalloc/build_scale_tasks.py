"""sa56 full scale (cluster): Stockfish task chunks for the depth study.

  eval   every strict-clean row of the main benchmark splits (style_query, hi2800_query)
  train  every STRIDE-th strict-clean row of the 2500+ training splits the final model used
         (style_support, base_extra, hi2800_support), for the depth-aware fine-tune

Rows come from the production task parquets (July waves 1, 2, 3a, 3b; rebuttal wave 7), whose
candidate lists are the ones the d14 features were computed on; the v2 exclusion masks are applied
here so no CPU is spent on excluded accounts. Output: data/sa56/scale_tasks/<side>/<split>/
chunk_XXXXX.parquet with CHUNK rows each (src,row,fen,cands,dual=False), source order kept.

  ../env/venv/bin/python rebuttal/searchalloc/build_scale_tasks.py        (from code/)
Feeds: supplement search-allocation section (depth ladder / end-to-end); numbers.json `search_depth`.
"""
import glob, os
from collections import defaultdict

import numpy as np, pandas as pd

CHUNK = int(os.environ.get("CHUNK", "500"))
STRIDE = int(os.environ.get("STRIDE", "4"))
MIN_ELO_TRAIN = int(os.environ.get("MIN_ELO_TRAIN", "0"))
EVAL = ("style_query", "hi2800_query")
TRAIN = ("style_support", "base_extra", "hi2800_support")
MASK = "data/movehead_cache/exclusion_masks_v2"
OUT = "data/sa56/scale_tasks"
waves = os.environ.get("WAVES", "wave1,wave2,wave3a_eval,wave3b_support,wave7/style_query,wave7/style_support,wave7/base_extra").split(",")
PREFIX = os.environ.get("PREFIX", "chunk")  # a second build over later waves uses another prefix (rows are disjoint)
by_split = defaultdict(list)
seen = set()
masks = {}
for w in waves:
    for f in sorted(glob.glob(f"data/sf_tasks/{w}/task_*.parquet")):
        t = pd.read_parquet(f, columns=["src", "row", "fen", "cands"])
        d = t.src.str.split("//").str[0]
        t = t[d.isin(EVAL + TRAIN)]
        if not len(t):
            continue
        keep = []
        for src, r in zip(t.src, t.row):
            k = src.replace("//", "__")
            if k not in masks:
                mp = f"{MASK}/{k}.npy"
                masks[k] = np.load(mp) if os.path.exists(mp) else None
            ok = masks[k] is not None and bool(masks[k][r]) and (src, r) not in seen
            keep.append(ok)
            if ok:
                seen.add((src, r))
        t = t[np.array(keep, bool)]
        for sp, g in t.groupby(t.src.str.split("//").str[0], sort=False):
            if sp in TRAIN:
                g = g.iloc[::STRIDE]
            by_split[sp].append(g)
tot = 0
for sp, parts in by_split.items():
    g = pd.concat(parts, ignore_index=True).sort_values(["src", "row"], kind="stable")
    g["dual"] = False
    side = "eval" if sp in EVAL else "train"
    os.makedirs(f"{OUT}/{side}/{sp}", exist_ok=True)
    for i, lo in enumerate(range(0, len(g), CHUNK)):
        g.iloc[lo:lo + CHUNK].to_parquet(f"{OUT}/{side}/{sp}/{PREFIX}_{i:05d}.parquet", index=False)
    print(f"{side:5s} {sp:15s} {len(g):9,d} rows  {-(-len(g) // CHUNK):6d} chunks", flush=True)
    tot += len(g)
print(f"total {tot:,d} rows")
