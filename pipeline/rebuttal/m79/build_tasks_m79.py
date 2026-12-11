"""Stockfish tasks for the Maia-3 79M candidate sets (item 3 of the camera-ready audit).

For every strict-clean row of the 79M caches (data/movehead_cache/<split>_m79/), compare the
79M top-16 candidate set with the 23M set that the v8 engine sidecar annotated
(data/movehead_cache/<split><sfx23>/, sfx23 = _m3fix for hi3k_*). Rows whose sets are identical
and v8-annotated reuse the v8 annotation (the depth-14 searchmoves search is over the same
moves); every other row becomes a task in the v8 format (src, row, fen, cands[16] in 79M slot
order), annotated by rebuttal/cluster/sf_file_worker.py at depth 14, one thread.

Inputs : data/movehead_cache/<split>_m79/*.npz, <split><sfx23>/*.npz, sf_sidecar_v8/*.npz,
         exclusion_masks_v2/*.npy, data/positions/<pq_dir>/<stem>.parquet (FENs)
Outputs: data/sf_tasks/m79/<split>/task_*.parquet, data/sf_tasks/m79/overlap.json (per split:
         rows, reused, tasks, share of identical candidate sets)
Feeds  : the m79 engine sidecar (join_m79.py) -> numbers.json section `m79`.

  python rebuttal/m79/build_tasks_m79.py --splits style_support,... [--rows-per-task 500]
"""
import argparse, glob, json, os, sys
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, "annotate"); sys.path.insert(0, "lib")
from build_sf_tasks import cands_for

PQ = {"style_support": "style_support_tc", "style_query": "style_query_tc", "base_extra": "base_extra",
      "hi2800_support": "hi2800_support", "hi2800_query": "hi2800_query",
      "hi3k_support": "hi3k_support", "hi3k_query": "hi3k_query"}
SFX23 = {"hi3k_support": "_m3fix", "hi3k_query": "_m3fix"}
ap = argparse.ArgumentParser()
ap.add_argument("--splits", default=",".join(PQ))
ap.add_argument("--out", default="data/sf_tasks/m79")
ap.add_argument("--rows-per-task", type=int, default=500)
a = ap.parse_args()
summary = json.load(open(f"{a.out}/overlap.json")) if os.path.exists(f"{a.out}/overlap.json") else {}
for split in a.splits.split(","):
    od = Path(a.out) / split; od.mkdir(parents=True, exist_ok=True)
    buf = {k: [] for k in ("src", "row", "fen", "cands")}
    st = dict(rows=0, reused=0, tasks_rows=0, files=0)

    def flush(force=False):
        while len(buf["src"]) >= a.rows_per_task or (force and buf["src"]):
            take = {k: v[:a.rows_per_task] for k, v in buf.items()}
            for k in buf:
                del buf[k][:a.rows_per_task]
            df = pd.DataFrame(take); df["dual"] = False
            df.to_parquet(od / f"task_{st['files']:05d}.parquet", index=False); st["files"] += 1

    for f79 in sorted(glob.glob(f"data/movehead_cache/{split}_m79/*.npz")):
        base = Path(f79).name; stem = base.split("__")[-1][:-4]
        z = np.load(f79); n = len(z["target"])
        keep = z["target"] >= 0
        mf = f"data/movehead_cache/exclusion_masks_v2/{base[:-4]}.npy"
        if os.path.exists(mf):
            keep &= np.load(mf)
        if not keep.any():
            continue
        ci79, cv79 = z["cand_idx"], z["cand_valid"]
        z23 = np.load(f"data/movehead_cache/{split}{SFX23.get(split, '')}/{base}")
        sc = f"data/movehead_cache/sf_sidecar_v8/{base}"
        v8 = np.load(sc)["sf_valid"].astype(bool) if os.path.exists(sc) else np.zeros(n, bool)
        s79 = np.where(cv79 > 0, ci79, -1); s23 = np.where(z23["cand_valid"] > 0, z23["cand_idx"], -1)
        same = (np.sort(s79, 1) == np.sort(s23, 1)).all(1) & v8
        task = keep & ~same
        st["rows"] += int(keep.sum()); st["reused"] += int((keep & same).sum()); st["tasks_rows"] += int(task.sum())
        if task.any():
            fen = pd.read_parquet(f"data/positions/{PQ[split]}/{stem}.parquet", columns=["fen"]).fen.values
            assert len(fen) == n, f"misaligned {f79}"
            for i in np.nonzero(task)[0]:
                white = fen[i].split()[1] == "w"
                buf["src"].append(f"{split}//{stem}"); buf["row"].append(int(i))
                buf["fen"].append(fen[i]); buf["cands"].append(cands_for(i, ci79, cv79, white))
            flush()
    flush(force=True)
    st["share_identical"] = round(st["reused"] / max(st["rows"], 1), 4)
    summary[split] = st
    print(split, json.dumps(st), flush=True)
json.dump(summary, open(f"{a.out}/overlap.json", "w"), indent=1)
