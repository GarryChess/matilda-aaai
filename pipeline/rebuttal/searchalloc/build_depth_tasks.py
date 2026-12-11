"""sa56 step 1: the multi-depth sample. Every row that the July annotation scored at BOTH depth 14/10s
and depth 21/30s (the dual receipt, every ~12th row of waves 1, 2 and 3a) and that passes the strict
account filter (exclusion_masks_v2) becomes a row of the depth study:

  train side  style_support, base_extra            (rows the final model trained on at d14)
  eval side   style_query, style_heldout, hi2800_query, hi2800_heldout   (never trained on)

This script writes Stockfish task parquets (same schema as data/sf_tasks/*: src,row,fen,cands,dual)
for the two extra depths, one task file per source task file, rows in source order, so
rebuttal/cluster/sf_file_worker.py annotates them with DEPTH=6 / DEPTH=10 exactly like the production
annotation (Threads 1, Hash 192, searchmoves = the 16 Maia-3 candidates, multipv = all). d14 and d21
are taken from the July outputs (cp, cp_dual) unchanged.

  .venv/bin/python rebuttal/searchalloc/build_depth_tasks.py      (from pipeline/)
  -> data/sa56/tasks/<wave>/task_XXXXX.parquet, data/sa56/rows.parquet (src,row,side,cp14,cp21)
Feeds: supplement search-allocation section (depth ladder / end-to-end); numbers.json `search_depth`.
"""
import glob, os

import numpy as np, pandas as pd

TRAIN = {"style_support", "base_extra"}
EVAL = {"style_query", "style_heldout", "hi2800_query", "hi2800_heldout"}
MASK = "data/movehead_cache/exclusion_masks_v2"
OUT = "data/sa56"
os.makedirs(f"{OUT}/tasks", exist_ok=True)
rows, ntask = [], 0
masks = {}
for wave in ("wave1", "wave2", "wave3a_eval"):
    for f in sorted(glob.glob(f"data/sf_out/{wave}/task_*.parquet")):
        o = pd.read_parquet(f, columns=["src", "row", "cp", "cp_dual"])
        o = o[o.cp_dual.notna()]
        if not len(o):
            continue
        d = o.src.str.split("//").str[0]
        o = o[d.isin(TRAIN | EVAL)]
        keep = []
        for src, r in zip(o.src, o.row):
            dd, stem = src.split("//")
            k = f"{dd}__{stem}"
            if k not in masks:
                mp = f"{MASK}/{k}.npy"
                masks[k] = np.load(mp) if os.path.exists(mp) else None
            keep.append(masks[k] is not None and bool(masks[k][r]))
        o = o[np.array(keep, bool)]
        if not len(o):
            continue
        t = pd.read_parquet(f"data/sf_tasks/{wave}/{os.path.basename(f)}", columns=["src", "row", "fen", "cands"])
        t = t.merge(o[["src", "row"]], on=["src", "row"])  # source order kept
        t["dual"] = False
        os.makedirs(f"{OUT}/tasks/{wave}", exist_ok=True)
        t.to_parquet(f"{OUT}/tasks/{wave}/{os.path.basename(f)}", index=False)
        ntask += 1
        o = o.assign(side=np.where(o.src.str.split("//").str[0].isin(TRAIN), "train", "eval"), wave=wave)
        rows.append(o.rename(columns={"cp": "cp14", "cp_dual": "cp21"}))
R = pd.concat(rows, ignore_index=True)
R["cp14"] = R.cp14.map(lambda a: np.asarray(a, np.int32)); R["cp21"] = R.cp21.map(lambda a: np.asarray(a, np.int32))
R.to_parquet(f"{OUT}/rows.parquet", index=False)
print(f"{len(R)} rows ({(R.side == 'train').sum()} train, {(R.side == 'eval').sum()} eval) in {ntask} task files")
print(R.groupby(R.src.str.split('//').str[0]).size().to_string())
