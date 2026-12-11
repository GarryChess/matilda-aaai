"""E4b step 3: top-1 of Allie-Adaptive-Search vs Allie-Policy vs Maia-3 on the same sampled rows.

Per band (and pooled 2800+): rows, players, top-1 of each model, and search - Maia-3 /
search - policy top-1 differences (pp) with player-bootstrap 95% CIs (2000 reps, seed 23).
Also the Allie/Maia protocol slice (ply >= 10, mover clock >= 30 s), mean rollouts, the
improved-policy "search NLL" (secondary; not a calibrated likelihood) and the 200-row
repeat agreement. Writes search_rows.parquet + summary.json.

  python rebuttal/allie/search_summary.py
"""
import glob, json, os

import numpy as np, pandas as pd

RUN = os.environ.get("RUN_ROOT", ".") + "/runs/allie_search"
BANDS = [(2500, 2800), (2800, 2900), (2900, 3000), (3000, 4000), (2800, 4000)]
s = pd.read_parquet(f"{RUN}/sample.parquet")
o = pd.concat([pd.DataFrame(dict(np.load(f))) for f in sorted(glob.glob(f"{RUN}/out/w*_c*.npz"))])
d = s.merge(o, on="sample_id", validate="one_to_one")
d.drop(columns=["prefix"]).to_parquet(f"{RUN}/search_rows.parquet", index=False)


def boot_diff(a, b, groups, reps=2000, seed=23):
    g, inv = np.unique(groups, return_inverse=True)
    sa, sb, c = np.bincount(inv, a), np.bincount(inv, b), np.bincount(inv)
    w = np.stack([np.bincount(p, minlength=len(g)) for p in np.random.default_rng(seed).integers(0, len(g), (reps, len(g)))])
    return [round(float(x), 2) for x in np.percentile(100 * (w @ sa - w @ sb) / (w @ c), [2.5, 97.5])]


def cell(x):
    a, p, m = x.search_top1.values.astype(float), x.allie_top1.values.astype(float), x.maia_top1.values.astype(float)
    return {"rows": len(x), "players": int(x.player.nunique()), "mean_rollouts": round(float(x.n_sims.mean()), 1),
            "top1_allie_search": round(a.mean(), 4), "top1_allie_policy": round(p.mean(), 4), "top1_maia3": round(m.mean(), 4),
            "search_minus_maia3_pp": round(100 * (a.mean() - m.mean()), 2), "ci95": boot_diff(a, m, x.player.values),
            "search_minus_policy_pp": round(100 * (a.mean() - p.mean()), 2), "ci95_vs_policy": boot_diff(a, p, x.player.values),
            "search_nll(not calibrated)": round(float(x.search_nll.mean()), 4), "allie_policy_nll": round(float(x.allie_nll.mean()), 4),
            "maia3_nll": round(float(x.maia_nll.mean()), 4)}


out = {"rows": len(d), "of_sampled": len(s), "strata": d.stratum.value_counts().to_dict(),
       "policy_top1_consistency": round(float((d.policy_top1 == d.allie_top1).mean()), 4), "cells": {}}
for name, sub in (("all", d), ("protocol_ply10_clk30", d[(d.ply >= 10) & (d.clk_self >= 30)])):
    for lo, hi in BANDS:
        x = sub[(sub.elo_self >= lo) & (sub.elo_self < hi)]
        if len(x) >= 100:
            out["cells"][f"{name}/{lo}-{hi}"] = cell(x)
rep = glob.glob(f"{RUN}/repeat/w*_c*.npz")
if rep:
    r = pd.concat([pd.DataFrame(dict(np.load(f))) for f in rep]).merge(o, on="sample_id", suffixes=("_rep", ""))
    out["repeat"] = {"rows": len(r), "top1_agreement": round(float((r.search_top1_rep == r.search_top1).mean()), 4),
                     "same_rollouts": round(float((r.n_sims_rep == r.n_sims).mean()), 4),
                     "max_abs_nll_diff": round(float((r.search_nll_rep - r.search_nll).abs().max()), 5)}
json.dump(out, open(f"{RUN}/summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "cells"}))
for k, v in out["cells"].items():
    print(f"{k:30s} n={v['rows']:5d} p={v['players']:4d} sims={v['mean_rollouts']:5.1f}  search {v['top1_allie_search']:.4f} "
          f"policy {v['top1_allie_policy']:.4f} maia3 {v['top1_maia3']:.4f}  s-m {v['search_minus_maia3_pp']:+.2f} {v['ci95']}  "
          f"s-p {v['search_minus_policy_pp']:+.2f} {v['ci95_vs_policy']}")
