"""Engine-feature diagnostics per sidecar on the strict 2800+ style_query rows (no model):
how the 5 candidate features shift with the Lc0 node budget (what a zero-shot twin sees).
  top1     human move = engine rank-1 candidate
  loss     mean cp-loss of the human move vs the best scored candidate (clamped at 500, as the feature)
  tied     share of scored candidates whose cp equals another candidate's (unvisited / FPU-valued)
  cpabs    median |cp| of the best candidate (scale of the normalized-cp feature)

  python rebuttal/lc0/diag_features.py sf_sidecar_lc0 sf_sidecar_lc0_n100 ... > diag.json
"""
import glob, json, os, sys
import numpy as np

BANDS = [(2800, 2900), (2900, 3000), (3000, 4000), (2800, 4000)]
res = {}
for sc in sys.argv[1:]:
    acc = {k: [] for k in ("elo", "top1", "loss", "tied", "cpbest")}
    for f in sorted(glob.glob("data/movehead_cache/style_query/*.npz")):
        b = os.path.basename(f); p = f"data/movehead_cache/{sc}/{b}"
        if not os.path.exists(p):
            continue
        z = np.load(f); s = np.load(p)
        k = np.load(f"data/movehead_cache/exclusion_masks_v2/{b[:-4]}.npy") & (z["elo_self"] >= 2800) & (s["sf_valid"] == 1)
        if not k.any():
            continue
        cp = s["sf_cp"][k].astype(np.int64); rk = s["sf_rank"][k]; ci = z["cand_idx"][k]; tg = z["target"][k]
        sc_ = cp > -32001
        best = np.where(sc_, cp, -10**9).max(1)
        hm = (ci == tg[:, None]) & sc_
        has = hm.any(1); j = hm.argmax(1)
        acc["top1"].append(np.where(has, rk[np.arange(len(j)), j] == 1, False))
        acc["loss"].append(np.where(has, np.clip(best - cp[np.arange(len(j)), j], 0, 500), np.nan))
        srt = np.sort(np.where(sc_, cp, np.iinfo(np.int64).min + np.arange(16)), 1)
        dup = np.zeros_like(sc_)
        for a in range(16):
            dup[:, a] = sc_[:, a] & ((cp[:, [a]] == cp) & sc_).sum(1).__gt__(1)
        acc["tied"].append(dup.sum(1) / np.maximum(sc_.sum(1), 1))
        acc["cpbest"].append(np.abs(best)); acc["elo"].append(z["elo_self"][k])
    a = {k: np.concatenate(v) for k, v in acc.items()}
    res[sc] = {"n": int(len(a["elo"]))}
    for lo, hi in BANDS:
        m = (a["elo"] >= lo) & (a["elo"] < hi)
        res[sc][f"{lo}-{hi}"] = {"top1": round(float(a["top1"][m].mean()), 4), "loss": round(float(np.nanmean(a["loss"][m])), 1),
                                 "tied": round(float(a["tied"][m].mean()), 4), "cpabs_med": float(np.median(a["cpbest"][m]))}
json.dump(res, sys.stdout, indent=1)
