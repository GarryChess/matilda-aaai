"""Sibling-free and reference-convention robustness slices for the canonical
model, with player-stratified bootstrap CIs (the paper's Robustness section).

The game-identity masks (audit_siblings.py) are built over the raw query
parquets, which include rows the canonical loaders exclude; this script
bridges them to the human-only row universe using the loader-exact
per-shard exclusion masks, verifying the bridge by exact row count AND
per-row Elo equality before computing anything.

  .venv/bin/python eval/robustness_slices.py

Writes data/movehead_cache/robustness_slices_elite.json.
"""
from __future__ import annotations
import glob, json, os

import numpy as np
import pandas as pd

MC = "data/movehead_cache/"
BANDS = [(2800, 2900), (2900, 3000), (3000, 4000), (2500, 4000)]


def build_bridge():
    keep_parts, elo_parts = [], []
    for pq_dir, npz_dir in (("style_query_tc", "style_query"), ("hi2800_query", "hi2800_query")):
        stems = {os.path.basename(f).replace(".npz", ""): f
                 for f in glob.glob(f"{MC}{npz_dir}/*.npz")}
        for f in sorted(glob.glob(f"data/positions/{pq_dir}/positions_*.parquet")):
            stem_pq = os.path.basename(f).replace(".parquet", "")
            m = [s for s in stems if s.endswith("__" + stem_pq)]
            assert len(m) == 1, (f, m)
            mp = f"{MC}exclusion_masks/{m[0]}.npy"
            d = pd.read_parquet(f, columns=["elo_self"])
            k = np.load(mp) if os.path.exists(mp) else np.ones(len(d), bool)
            assert len(k) == len(d), (f, len(k), len(d))
            keep_parts.append(k)
            elo_parts.append(d.elo_self.values[k])
    return np.concatenate(keep_parts), np.concatenate(elo_parts)


def band_ci(df, mask, rng, reps=2000):
    d = df[mask]
    g = d.groupby("pid").agg(s3=("nll_m3", "sum"), sb=("nll_base", "sum"))
    s3, sb = g.s3.values, g.sb.values
    point = 100 * (s3.sum() - sb.sum()) / s3.sum()
    idx = rng.integers(0, len(g), size=(reps, len(g)))
    boots = 100 * (s3[idx].sum(1) - sb[idx].sum(1)) / s3[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"gain": round(float(point), 2), "ci95": [round(float(lo), 1), round(float(hi), 1)],
            "n": int(mask.sum()), "n_players": int(len(g))}


bridge, elos = build_bridge()
df = pd.read_parquet(MC + "perplayer_main_elite.parquet")
assert bridge.sum() == len(df), (int(bridge.sum()), len(df))
assert (elos == df.elo.values).all(), "bridge/dump Elo mismatch"
sib = np.load(MC + "sibling_mask.npy")[bridge]
ref = np.load(MC + "reference_mask.npy")[bridge]

rng = np.random.default_rng(23)
out = {}
for lo, hi in BANDS:
    bm = ((df.elo >= lo) & (df.elo < hi)).values
    a, sf, rf = band_ci(df, bm, rng), band_ci(df, bm & ~sib, rng), band_ci(df, bm & ref, rng)
    out[f"{lo}-{hi}"] = {"n": int(bm.sum()),
                         "all": a["gain"], "all_ci": a,
                         "sibling_free": sf["gain"], "sibling_free_ci": sf,
                         "n_sibling_free": sf["n"],
                         "reference": rf["gain"], "reference_ci": rf,
                         "exposed_pct": round(float(100 * sib[bm].mean()), 2)}
out["_provenance"] = {"model": "matilda (perplayer_main_elite)", "seed": 23, "reps": 2000,
                      "bridge": "loader-exact exclusion masks in audit shard order; elo-verified"}
json.dump(out, open(MC + "robustness_slices_elite.json", "w"), indent=1)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("all", "sibling_free", "reference")}
                  for k, v in out.items() if not k.startswith("_")}, indent=1))
print("ROBUSTNESS SLICES DONE", flush=True)
