"""Lc0 node-budget frontier, step 1: inputs. The July wave-6 task files that hold style_query
rows (task_00156..00189), style_query rows only, in July order (Lc0's NN cache carries over
between consecutive rows, so order matters for reproduction), cut into CHUNK-row chunks.
`strict` marks the evaluated rows: exclusion_masks_v2 keep & elo_self >= 2800.

  .venv/bin/python rebuttal/lc0/build_inputs.py   # -> data/lc0_frontier/in/chunk_*.parquet
  STRICT_ONLY=1 CHUNK=50 OUT=data/lc0_frontier/in_strict50 .venv/bin/python rebuttal/lc0/build_inputs.py
     # what the frontier runs: evaluated rows only, small chunks (preemption granularity)
"""
import glob, os
import numpy as np, pandas as pd

CHUNK = int(os.environ.get("CHUNK", "500"))
OUT = os.environ.get("OUT", "data/lc0_frontier/in")
STRICT_ONLY = os.environ.get("STRICT_ONLY") == "1"
os.makedirs(OUT, exist_ok=True)
k = n = ns = 0
for f in sorted(glob.glob("data/sf_tasks/wave6_lc0_human/task_*.parquet")):
    t = pd.read_parquet(f)
    t = t[t.src.str.startswith("style_query//")].reset_index(drop=True)
    if not len(t):
        continue
    st = np.zeros(len(t), bool)
    for s, g in t.groupby("src"):
        b = "style_query__" + s.split("//")[1]
        m = np.load(f"data/movehead_cache/exclusion_masks_v2/{b}.npy")
        e = np.load(f"data/movehead_cache/style_query/{b}.npz")["elo_self"]
        st[g.index] = m[g.row.values] & (e[g.row.values] >= 2800)
    t["strict"] = st
    t["task"] = os.path.basename(f)
    if STRICT_ONLY:
        t = t[t.strict].reset_index(drop=True); st = t.strict.values
    for i in range(0, len(t), CHUNK):
        t.iloc[i:i + CHUNK].to_parquet(f"{OUT}/chunk_{k:04d}.parquet", index=False); k += 1
    n += len(t); ns += st.sum()
print(f"{k} chunks, {n} rows, {ns} strict")
