"""Turn cluster per-row eval dumps into the rebuttal's numbers (one code path, run locally).

For every runs/<run>/eval_<stage>_<split>_<sidecar>.npz: join (shard, row) to the player
name, restrict to a benchmark subset, and report rel-NLL gain vs Maia-3 (%) and top-1 per
Elo band with player-stratified bootstrap CIs (2000 reps, seed 23, as in the paper).
Seeds of the same arm are pooled as mean +- spread.

Subsets:  clean   = rows kept by the strict v2 masks (every dumped row already is)
          titled  = clean rows of FIDE-titled accounts (title in the Oct snapshot, not BOT)

  .venv/bin/python rebuttal/analyze_runs.py <runs dir> [users json] > out.json
"""
import glob, json, os, re, sys
from collections import defaultdict

import numpy as np, pandas as pd

RUNS = sys.argv[1]
USERS = sys.argv[2] if len(sys.argv) > 2 else sorted(glob.glob("data/rebuttal/lichess_users_*.json"))[-1]
users = json.load(open(USERS))
TITLED = {n for n, u in users.items() if u.get("title") and u.get("title") != "BOT"}
PDIR = {"style_support": "style_support_tc", "style_query": "style_query_tc",
        "style_heldout": "style_heldout_tc"}
BANDS = [(2500, 2600), (2600, 2700), (2700, 2800), (2800, 2900), (2900, 3000), (3000, 4000),
         (2800, 4000), (2500, 4000)]
_names = {}


def names_for(shard_file):
    if shard_file not in _names:
        ndir, stem = shard_file.replace(".npz", "").split("__")
        _names[shard_file] = pd.read_parquet(f"data/positions/{PDIR.get(ndir, ndir)}/{stem}.parquet",
                                             columns=["player"]).player.values
    return _names[shard_file]


def boot(n3, nb, t1b, groups, reps=2000, seed=23):
    g, inv = np.unique(groups, return_inverse=True)
    s3 = np.bincount(inv, n3); sb = np.bincount(inv, nb); st = np.bincount(inv, t1b); c = np.bincount(inv)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(g), (reps, len(g)))
    w = np.stack([np.bincount(p, minlength=len(g)) for p in pick])
    rel = 100 * (w @ s3 - w @ sb) / (w @ s3)
    point = 100 * (s3.sum() - sb.sum()) / s3.sum()
    return {"gain": round(float(point), 3), "ci": [round(float(x), 3) for x in np.percentile(rel, [2.5, 97.5])],
            "top1": round(float(st.sum() / c.sum()), 4), "players": int(len(g)), "rows": int(c.sum())}


out = {}
for f in sorted(glob.glob(f"{RUNS}/*/eval_*.npz")):
    run = f.split("/")[-2]; key = os.path.basename(f)[5:-4]
    z = np.load(f)
    sf = z["shard_files"]
    player = np.empty(len(z["row"]), object)
    for s in np.unique(z["shard"]):
        mk = z["shard"] == s
        player[mk] = names_for(str(sf[s]))[z["row"][mk]]
    titled = np.array([p in TITLED for p in player])
    res = {}
    for subset, sm in (("clean", np.ones(len(player), bool)), ("titled", titled)):
        for lo, hi in BANDS:
            mk = sm & (z["elo"] >= lo) & (z["elo"] < hi)
            if mk.sum() >= 200:
                res[f"{subset}/{lo}-{hi}"] = boot(z["nll3"][mk], z["nllb"][mk], z["t1b"][mk], player[mk])
        res[f"{subset}/top1_m3"] = round(float(z["t13"][sm].mean()), 4) if sm.any() else None
    out.setdefault(run, {})[key] = res
    print(f"{run} {key}: " + ", ".join(f"{k}={v['gain']}" for k, v in res.items()
                                      if isinstance(v, dict) and k.endswith(("2800-4000", "3000-4000", "2500-4000"))),
          file=sys.stderr)

# seed aggregation: <arm>_s<k> -> <arm>
agg = defaultdict(lambda: defaultdict(list))
for run, evs in out.items():
    arm = re.sub(r"_s\d+$", "", run)
    for key, res in evs.items():
        for cell, v in res.items():
            if isinstance(v, dict):
                agg[arm][f"{key}|{cell}"].append(v["gain"])
seeds = {arm: {k: {"mean": round(float(np.mean(v)), 3), "sd": round(float(np.std(v, ddof=1)), 3) if len(v) > 1 else None,
                   "n_seeds": len(v)} for k, v in cells.items()} for arm, cells in agg.items()}
json.dump({"users_snapshot": USERS, "runs": out, "seed_aggregate": seeds}, sys.stdout, indent=1)
