"""E4 step 5: join the Allie chunks to the rows and summarize vs Maia-3 on the same rows.

Writes allie_rows.parquet (split, shard_file, row, set, player, elo_self, time_class, ply,
game_id, allie_nll, allie_top1, allie_legal_mass, allie_tc_known, maia_nll, maia_top1) and
summary.json: per Elo band x time-control slice {all, blitz, allie_tc (one of Allie's 24 blitz
time-control tokens)}: rows, players, mean NLL / top-1 of both models, and Allie's NLL
relative to Maia-3 (% = 100 (allie - maia) / maia; > 0 means Allie is worse) with a
player-bootstrap 95% CI (2000 reps, seed 23).

  python rebuttal/allie/summarize.py
"""
import glob, json, os, sys

import numpy as np, pandas as pd

RUN = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("RUN_ROOT", ".") + "/runs/allie"
BANDS = [(2500, 2600), (2600, 2700), (2700, 2800), (2800, 2900), (2900, 3000), (3000, 4000), (2800, 4000)]
rows = pd.read_parquet(f"{RUN}/rows.parquet").drop(columns=["fen", "board_history"], errors="ignore")
m = pd.read_parquet(f"{RUN}/matched.parquet", columns=["row_id", "game_id"])
o = pd.concat([pd.DataFrame(dict(np.load(f))) for f in sorted(glob.glob(f"{RUN}/out/chunk_*.npz"))])
d = rows.iloc[o.row_id.values].reset_index(drop=True)
for c in ("allie_nll", "allie_top1", "allie_legal_mass", "allie_tc_known"):
    d[c] = o[c].values
d["game_id"] = m.set_index("row_id").loc[o.row_id.values].game_id.values
d.to_parquet(f"{RUN}/allie_rows.parquet", index=False)


def boot(a, b, groups, reps=2000, seed=23):
    g, inv = np.unique(groups, return_inverse=True)
    sa, sb = np.bincount(inv, a), np.bincount(inv, b)
    w = np.stack([np.bincount(p, minlength=len(g)) for p in np.random.default_rng(seed).integers(0, len(g), (reps, len(g)))])
    return [round(float(x), 2) for x in np.percentile(100 * (w @ sa - w @ sb) / (w @ sb), [2.5, 97.5])]


def cell(x):
    return {"rows": len(x), "players": int(x.player.nunique()),
            "allie_nll": round(float(x.allie_nll.mean()), 4), "maia3_nll": round(float(x.maia_nll.mean()), 4),
            "allie_vs_maia3_pct": round(float(100 * (x.allie_nll.sum() - x.maia_nll.sum()) / x.maia_nll.sum()), 2),
            "ci95": boot(x.allie_nll.values, x.maia_nll.values, x.player.values),
            "allie_top1": round(float(x.allie_top1.mean()), 4), "maia3_top1": round(float(x.maia_top1.mean()), 4),
            "allie_legal_mass": round(float(x.allie_legal_mass.mean()), 4)}


out = {"note": "rows = clean v2 rows matched to a full Lichess game; s2500 is a 50k style_query sample",
       "rows_by_set": d.set.value_counts().to_dict(), "time_class": d.time_class.value_counts().to_dict(),
       "allie_tc_known": round(float(d.allie_tc_known.mean()), 4), "cells": {}}
for name, sub in (("all", d), ("blitz", d[d.time_class == "blitz"]), ("allie_tc", d[d.allie_tc_known])):
    for lo, hi in BANDS:
        x = sub[(sub.elo_self >= lo) & (sub.elo_self < hi)]
        if len(x) >= 200:
            out["cells"][f"{name}/{lo}-{hi}"] = cell(x)
json.dump(out, open(f"{RUN}/summary.json", "w"), indent=1)
for k, v in out["cells"].items():
    print(f"{k:22s} n={v['rows']:7d} p={v['players']:4d}  allie {v['allie_nll']:.4f} maia3 {v['maia3_nll']:.4f} "
          f"({v['allie_vs_maia3_pct']:+.2f}% {v['ci95']})  top1 {v['allie_top1']:.4f} vs {v['maia3_top1']:.4f}")
