"""Rating leakage and spectrum of the camera-ready style vectors (all three seeds).

token: the jointly trained 2500+ vectors (data/camera/ckpt/style_s{s}.pt); a player's rating is
       the manifest rating (style_players_tc.json) or, for GM-tranche additions (hi2800_manifest
       pid_new), their mean rating over benchmark rows. Only trained (non-zero) rows enter, so
       accounts excluded by the strict filter drop out automatically.
club:  post-hoc 1000-2500 vectors (data/camera/ckpt/posthoc_full_s{s}.pt), lostyle manifest
       ratings, held-out players excluded. Skipped until those checkpoints exist.

Probe = eval/probe_disentangle.py's (L2-normalized, closed-form ridge, 5-fold CV, shuffled-target
control, seed 23). Spectrum = share of variance in the top principal components.

  .venv/bin/python camera/probe_style.py      (from pipeline/) -> data/camera/analysis/style_probe.json
"""
from __future__ import annotations

import json, os

import numpy as np, pandas as pd, torch

C = "data/camera"
LAM, FOLDS, SEED = 1.0, 5, 23


def cv_r2(X, y, rng):  # identical to eval/probe_disentangle.py (which runs on import)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    X = np.hstack([X, np.ones((len(X), 1))])
    order = rng.permutation(len(X))
    r2s = []
    for f in range(FOLDS):
        te = order[f::FOLDS]
        tr = np.setdiff1d(order, te)
        w = np.linalg.solve(X[tr].T @ X[tr] + LAM * np.eye(X.shape[1]), X[tr].T @ y[tr])
        r2s.append(1 - ((y[te] - X[te] @ w) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum())
    return float(np.mean(r2s))


def probe(X, y, tag):
    rng = np.random.default_rng(SEED)
    r2 = cv_r2(X, y, rng)
    ysh = y.copy(); rng.shuffle(ysh)
    ctl = cv_r2(X, ysh, rng)
    print(f"{tag}: n={len(y)} r2={r2:.3f} shuffled={ctl:.3f}", flush=True)
    return {"r2": round(r2, 3), "n": int(len(y)), "shuffled_control": round(ctl, 3)}


def token_ratings():
    sp = json.load(open("data/positions/style_players_tc.json"))["players"]
    rating = {e["id"]: e["rating"] for e in sp.values() if e.get("split") == "train" and "rating" in e}
    new = json.load(open("data/positions/hi2800_manifest.json"))["pid_new"]
    r = pd.read_parquet(f"{C}/benchmark/rows.parquet", columns=["player", "elo_self"])
    mean_elo = r.groupby("player")["elo_self"].mean()
    for name, pid in new.items():
        if pid not in rating and name in mean_elo.index:
            rating[pid] = float(mean_elo[name])
    return rating


def spectrum(X, k=(1, 2, 4, 8)):
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    X = X - X.mean(0)
    ev = np.linalg.svd(X, compute_uv=False) ** 2
    ev = ev / ev.sum()
    return {f"top{j}": round(100 * float(ev[:j].sum()), 1) for j in k}


out = {"token": {}, "club": {}}
rating = token_ratings()
SUP = {int(k): v for k, v in json.load(open(f"{C}/analysis/style_support_counts.json")).items()}
for s in range(3):
    spe = torch.load(f"{C}/ckpt/style_s{s}.pt", map_location="cpu")["spe.weight"].numpy()
    # trained = at least 100 clean support decisions (rows are randomly initialized, so a
    # non-zero test cannot tell trained from untouched rows)
    pids = np.array([p for p in sorted(rating) if 0 < p < len(spe) and SUP.get(p, 0) >= 100])
    X, y = spe[pids], np.array([rating[p] for p in pids], np.float64)
    nz = np.ones(len(pids), bool)
    out["token"][f"s{s}"] = {**probe(X[nz], y[nz], f"token s{s}"), "spectrum": spectrum(X[nz]),
                             "elo_range": [round(float(y[nz].min())), round(float(y[nz].max()))]}
    ph = f"{C}/ckpt/posthoc_full_s{s}.pt"
    if os.path.exists(ph):
        ck = torch.load(ph, map_location="cpu")
        spe_new, n_old = ck["spe_new"].numpy(), ck["n_old"]
        lm = json.load(open("data/positions/lostyle_manifest.json"))["players"]
        rows, elos = [], []
        for e in lm.values():
            if e.get("split") != "heldout" and e["id"] >= n_old and e["id"] - n_old < len(spe_new):
                rows.append(e["id"] - n_old); elos.append(e["elo"])
        X, y = spe_new[np.array(rows)], np.array(elos, np.float64)
        nz = np.abs(X).sum(1) > 0
        out["club"][f"s{s}"] = {**probe(X[nz], y[nz], f"club s{s}"), "spectrum": spectrum(X[nz])}
for reg in ("token", "club"):
    if len(out[reg]) == 3:
        out[reg]["mean"] = {k: round(float(np.mean([out[reg][f"s{s}"][k] for s in range(3)])), 3)
                            for k in ("r2", "shuffled_control")}
json.dump(out, open(f"{C}/analysis/style_probe.json", "w"), indent=1)
print(json.dumps({r: out[r].get("mean") for r in out}))
