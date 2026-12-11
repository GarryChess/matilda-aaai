"""Wave 7 (rebuttal E6): Stockfish tasks for every clean row that has no SF annotation yet.

Same task format as annotate/build_sf_tasks.py (src='dir//stem', row, fen, cands[16],
dual), but: no Elo floor, rows dropped by the strict v2 masks are skipped (no point
annotating excluded accounts), and rows already annotated in sf_sidecar are skipped.
Tasks are written per split (out/<split>/task_*.parquet) so splits can be prioritized.

  python rebuttal/cluster/build_tasks_all.py --out data/sf_tasks/wave7 [--splits a,b]
  --npz-suffix _m3fix --all: candidates from the re-featurized dirs, annotated or not
  (src keeps the original split name, so joined sidecars keep the original basenames).
"""
import argparse, glob, hashlib, json, os, sys
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, "annotate"); sys.path.insert(0, "lib")
from build_sf_tasks import cands_for

SOURCES = {"style_support": "style_support_tc", "style_query": "style_query_tc",
           "style_heldout": "style_heldout_tc", "base_extra": "base_extra",
           "hi2800_support": "hi2800_support", "hi2800_query": "hi2800_query",
           "hi2800_heldout": "hi2800_heldout", "hi3k_support": "hi3k_support",
           "hi3k_query": "hi3k_query", "hi3k_heldout": "hi3k_heldout",
           "lostyle_support": "lostyle_support", "lostyle_query": "lostyle_query",
           "lostyle_heldout": "lostyle_heldout"}
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--splits", default=",".join(SOURCES))
ap.add_argument("--rows-per-task", type=int, default=1000)
ap.add_argument("--dual-mod", type=int, default=12)
ap.add_argument("--mask-dir", default="data/movehead_cache/exclusion_masks_v2")
ap.add_argument("--count-only", action="store_true")
ap.add_argument("--npz-suffix", default="")
ap.add_argument("--all", action="store_true", help="do not skip rows sf_sidecar already annotated")
a = ap.parse_args()

summary = {}
for split in a.splits.split(","):
    pq_dir = SOURCES[split]
    od = Path(a.out) / split; od.mkdir(parents=True, exist_ok=True)
    buf = {k: [] for k in ("src", "row", "fen", "cands")}
    part = rows = 0; elos = []

    def flush(force=False):
        global part
        while len(buf["src"]) >= a.rows_per_task or (force and buf["src"]):
            take = {k: v[:a.rows_per_task] for k, v in buf.items()}
            for k in buf:
                del buf[k][:a.rows_per_task]
            df = pd.DataFrame(take)
            key = df.src + "#" + df.row.astype(str)
            df["dual"] = [int(hashlib.md5(k.encode()).hexdigest(), 16) % a.dual_mod == 0 for k in key]
            df.to_parquet(od / f"task_{part:05d}.parquet", index=False)
            part += 1

    for npz in sorted(glob.glob(f"data/movehead_cache/{split}{a.npz_suffix}/*.npz")):
        stem = npz.split("__")[-1].replace(".npz", "")
        z = np.load(npz)
        n = len(z["target"])
        mask = np.ones(n, bool)
        mf = f"{a.mask_dir}/{Path(npz).stem}.npy"
        if os.path.exists(mf):
            mask &= np.load(mf)
        sc = f"data/movehead_cache/sf_sidecar/{Path(npz).name}"
        if os.path.exists(sc) and not a.all:
            mask &= np.load(sc)["sf_valid"] == 0
        if not mask.any():
            continue
        rows += int(mask.sum()); elos.append(z["elo_self"][mask])
        if a.count_only:
            continue
        fen = pd.read_parquet(f"data/positions/{pq_dir}/{stem}.parquet", columns=["fen"]).fen.values
        assert len(fen) == n, f"misaligned {npz}"
        ci, cv = z["cand_idx"], z["cand_valid"]
        for i in np.nonzero(mask)[0]:
            white = fen[i].split()[1] == "w"
            buf["src"].append(f"{split}//{stem}"); buf["row"].append(int(i))
            buf["fen"].append(fen[i]); buf["cands"].append(cands_for(i, ci, cv, white))
        flush()
    flush(force=True)
    el = np.concatenate(elos) if elos else np.zeros(0)
    bands = {f"{lo}": int(((el >= lo) & (el < lo + 100)).sum()) for lo in range(800, 3200, 100)}
    summary[split] = {"rows": rows, "tasks": part, "by_100elo": {k: v for k, v in bands.items() if v}}
    print(split, json.dumps(summary[split]), flush=True)
tag = a.splits.replace(",", "+")
json.dump(summary, open(Path(a.out) / (f"count_{tag}.json" if a.count_only else f"manifest_{tag}.json"), "w"), indent=1)
