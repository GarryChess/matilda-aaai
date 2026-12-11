"""E10: per-player view and move-matching accuracy from per-row eval dumps (train_rb.py).

Per band: players with >= MIN_ROWS rows, the share whose own % NLL reduction over Maia-3 is
positive, the median and quartiles of per-player gains; top-1 accuracy of Maia-3 and the
model with a player-bootstrap CI (2000 reps, seed 23) on the difference in points.

  python rebuttal/per_player.py <dump.npz> [...] > out.json
"""
import json, sys

import numpy as np

MIN_ROWS = 50
BANDS = [(2500, 2800), (2800, 2900), (2900, 3000), (3000, 4000), (2800, 4000),
         (1000, 1250), (1250, 1500), (1500, 1750), (1750, 2000), (2000, 2250), (2250, 2500), (1000, 2500)]


def band(z, lo, hi):
    mk = (z["elo"] >= lo) & (z["elo"] < hi)
    if mk.sum() < 200:
        return None
    pid = z["pid"][mk]
    res = {"rows": int(mk.sum())}
    if (pid >= 0).all():  # anonymous splits (loelo_eval) have no player ids
        g, inv = np.unique(pid, return_inverse=True)
        n = np.bincount(inv, minlength=len(g))
        a, b = np.bincount(inv, z["nll3"][mk], len(g)), np.bincount(inv, z["nllb"][mk], len(g))
        ok = n >= MIN_ROWS
        pg = 100 * (a[ok] - b[ok]) / a[ok]
        res |= {"players": int(len(g)), f"players_ge{MIN_ROWS}rows": int(ok.sum()),
                "share_improved": round(float((pg > 0).mean()), 3) if ok.any() else None,
                "median_gain_pct": round(float(np.median(pg)), 2) if ok.any() else None,
                "q25_q75": [round(float(x), 2) for x in np.percentile(pg, [25, 75])] if ok.any() else None}
        t3, tb = np.bincount(inv, z["t13"][mk], len(g)), np.bincount(inv, z["t1b"][mk], len(g))
        B = np.random.default_rng(23).integers(0, len(g), (2000, len(g)))
        d = 100 * (tb[B].sum(1) - t3[B].sum(1)) / n[B].sum(1)
        res["top1_diff_ci"] = [round(float(x), 2) for x in np.percentile(d, [2.5, 97.5])]
    res |= {"top1_m3": round(float(100 * z["t13"][mk].mean()), 2), "top1": round(float(100 * z["t1b"][mk].mean()), 2),
            "gain_pct": round(float(100 * (z["nll3"][mk].sum() - z["nllb"][mk].sum()) / z["nll3"][mk].sum()), 3)}
    return res


out = {}
for f in sys.argv[1:]:
    z = np.load(f)
    out[f] = {f"{lo}-{hi}": r for lo, hi in BANDS if (r := band(z, lo, hi))}
print(json.dumps(out, indent=1))
