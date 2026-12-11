"""Build the Maia-3 79M engine sidecar (item 3 of the camera-ready audit).

Per 79M cache shard, full-shard-length arrays in the v8 sidecar format (sf_cp, sf_rank,
sf_depth, sf_valid; candidate slots in the 79M top-16 order): rows whose 79M candidate set
equals the v8-annotated 23M set copy the v8 values re-ordered into 79M slots; every other
annotated row comes from the new depth-14 outputs (data/sf_out/m79/<split>/task_*.parquet).
The sidecar keeps the cache's basename, so the trainer pairs it with the 79M shard.

Inputs : data/movehead_cache/<split>_m79/*.npz, <split><sfx23>/*.npz, sf_sidecar_v8/*.npz,
         data/sf_out/m79/<split>/task_*.parquet
Outputs: data/movehead_cache/sf_sidecar_m79/<split>__<stem>.npz, data/sf_tasks/m79/join_<splits>.json
Feeds  : train_m79.py runs (SIDECAR=sf_sidecar_m79) -> numbers.json section `m79`.

  python rebuttal/m79/join_m79.py [--splits a,b] [--allow-missing] [--mod i --of n]
  --mod/--of: only shards with index % n == i (array tasks). Shards whose sidecar exists and
  loads are skipped; writes are atomic, so a task killed mid-write leaves no partial sidecar.
"""
import argparse, glob, json, os
from collections import defaultdict
from pathlib import Path

import numpy as np, pandas as pd

SFX23 = {"hi3k_support": "_m3fix", "hi3k_query": "_m3fix"}
ap = argparse.ArgumentParser()
ap.add_argument("--splits", default="style_support,style_query,base_extra,hi2800_support,hi2800_query,hi3k_support,hi3k_query")
ap.add_argument("--allow-missing", action="store_true")
ap.add_argument("--mod", type=int, default=0)
ap.add_argument("--of", type=int, default=1)
a = ap.parse_args()
OUT = Path("data/movehead_cache/sf_sidecar_m79"); OUT.mkdir(parents=True, exist_ok=True)
rep = {}
for split in a.splits.split(","):
    tasks = sorted(glob.glob(f"data/sf_tasks/m79/{split}/task_*.parquet"))
    outs = [t.replace("/sf_tasks/", "/sf_out/") for t in tasks]
    missing = [o for o in outs if not os.path.exists(o)]
    assert a.allow_missing or not missing, f"{split}: {len(missing)} task outputs missing"
    todo = {Path(f).name.split("__")[-1][:-4] for k, f in enumerate(sorted(glob.glob(f"data/movehead_cache/{split}_m79/*.npz")))
            if k % a.of == a.mod}
    new = defaultdict(list)
    for o in outs:
        if os.path.exists(o):
            d = pd.read_parquet(o)
            for src, g in d.groupby("src", sort=False):
                if src.split("//")[1] in todo:
                    new[src.split("//")[1]].append(g)
    r = dict(shards=0, reused=0, new=0)
    for k, f79 in enumerate(sorted(glob.glob(f"data/movehead_cache/{split}_m79/*.npz"))):
        if k % a.of != a.mod:
            continue
        base = Path(f79).name; stem = base.split("__")[-1][:-4]
        z = np.load(f79); n = len(z["target"])
        if (OUT / base).exists():
            try:
                if len(np.load(OUT / base)["sf_valid"]) == n:
                    r["skipped"] = r.get("skipped", 0) + 1
                    continue
            except Exception:
                pass  # truncated by a killed writer: rebuild it
        cp = np.full((n, 16), -32001, np.int32); rk = np.zeros((n, 16), np.int8)
        dep = np.zeros(n, np.int16); val = np.zeros(n, np.int8)
        sc = f"data/movehead_cache/sf_sidecar_v8/{base}"
        if os.path.exists(sc):
            v = np.load(sc); z23 = np.load(f"data/movehead_cache/{split}{SFX23.get(split, '')}/{base}")
            s79 = np.where(z["cand_valid"] > 0, z["cand_idx"], -1); s23 = np.where(z23["cand_valid"] > 0, z23["cand_idx"], -1)
            same = (np.sort(s79, 1) == np.sort(s23, 1)).all(1) & v["sf_valid"].astype(bool)
            for i in np.nonzero(same)[0]:
                pos = {int(m): j for j, m in enumerate(s23[i]) if m >= 0}
                for j, m in enumerate(s79[i]):
                    if m >= 0:
                        cp[i, j] = v["sf_cp"][i, pos[int(m)]]; rk[i, j] = v["sf_rank"][i, pos[int(m)]]
                dep[i] = v["sf_depth"][i]; val[i] = 1
            r["reused"] += int(same.sum())
        if stem in new:
            d = pd.concat(new[stem], ignore_index=True); rows = d.row.values
            cp[rows] = np.stack(d.cp.values).astype(np.int32); rk[rows] = np.stack(d.sf_rank.values).astype(np.int8)
            dep[rows] = d.depth_reached.values.astype(np.int16); val[rows] = 1
            r["new"] += len(d)
        np.savez_compressed(OUT / f"{base}.part.npz", sf_cp=cp, sf_rank=rk, sf_depth=dep, sf_valid=val)
        os.replace(OUT / f"{base}.part.npz", OUT / base)
        r["shards"] += 1
    rep[split] = r
    print(split, r, flush=True)
tag = a.splits.replace(',', '+') + (f"_{a.mod}of{a.of}" if a.of > 1 else "")
json.dump(rep, open(f"data/sf_tasks/m79/join_{tag}.json", "w"), indent=1)
