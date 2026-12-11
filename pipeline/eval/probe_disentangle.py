"""Elo-disentanglement probes for the canonical (Matilda) embedding spaces:
can a player's mean rating be predicted from their L2-normalized 32-d
embedding? Closed-form ridge, 5-fold CV, shuffled-target control.

Two regimes (the paper's Figure `fig:disent` / prose R^2 numbers):
  token: jointly-trained 2500+ style vectors (style_token_3k.pt; ratings
         from style_players_tc.json -- pids without a manifest rating,
         e.g. GM-tranche additions, are excluded)
  club:  post-hoc embeddings for 1000-2500 players in the frozen space
         (posthoc_lostyle_3k.pt + lostyle_manifest.json)

Env: STYLE_CKPT / PH_CKPT / OUT_JSON override the defaults.

  .venv/bin/python eval/probe_disentangle.py

Writes data/movehead_cache/disentangle_probe_elite.json.
"""
from __future__ import annotations
import json, os

import numpy as np
import torch

STYLE_CKPT = os.environ.get("STYLE_CKPT", "data/movehead_cache/checkpoints/base_elite/style_token_3k.pt")
PH_CKPT = os.environ.get("PH_CKPT", "data/movehead_cache/checkpoints/base_hi/posthoc_lostyle_3k.pt")
OUT_JSON = os.environ.get("OUT_JSON", "data/movehead_cache/disentangle_probe_elite.json")
LAM, FOLDS, SEED = 1.0, 5, 23


def cv_r2(X, y, rng):
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    X = np.hstack([X, np.ones((len(X), 1))])
    order = rng.permutation(len(X))
    r2s = []
    for f in range(FOLDS):
        te = order[f::FOLDS]
        tr = np.setdiff1d(order, te)
        A = X[tr].T @ X[tr] + LAM * np.eye(X.shape[1])
        w = np.linalg.solve(A, X[tr].T @ y[tr])
        pred = X[te] @ w
        ss = ((y[te] - pred) ** 2).sum()
        r2s.append(1 - ss / ((y[te] - y[te].mean()) ** 2).sum())
    return float(np.mean(r2s))


def probe(X, y, tag):
    rng = np.random.default_rng(SEED)
    r2 = cv_r2(X, y, rng)
    ysh = y.copy(); rng.shuffle(ysh)
    ctl = cv_r2(X, ysh, rng)
    print(f"{tag}: n={len(y)} r2={r2:.3f} shuffled={ctl:.3f}", flush=True)
    return {"r2": round(r2, 3), "n": int(len(y)), "shuffled_control": round(ctl, 3)}


out = {}
# --- token regime (2500+ jointly trained) ---
ck = torch.load(STYLE_CKPT, map_location="cpu")
spe = ck["state_dict"]["spe.weight"].numpy()
sp = json.load(open("data/positions/style_players_tc.json"))["players"]
pids, elos = [], []
for name, e in sp.items():
    pid = e["id"]
    if e.get("split") == "train" and 0 < pid < len(spe) and "rating" in e:
        pids.append(pid); elos.append(e["rating"])
X = spe[np.array(pids)]
nz = np.abs(X).sum(1) > 0   # only trained rows
out["token_2500plus"] = probe(X[nz], np.array(elos, np.float64)[nz], "token")

# --- club regime (post-hoc in the frozen space) ---
ph = torch.load(PH_CKPT, map_location="cpu")
spe_new, n_old = ph["spe_new"].numpy(), ph["n_old"]
lm = json.load(open("data/positions/lostyle_manifest.json"))["players"]
rows, elos = [], []
for name, e in lm.items():
    pid = e["id"]
    if e.get("split") != "heldout" and pid >= n_old and (pid - n_old) < len(spe_new):
        rows.append(pid - n_old); elos.append(e["elo"])
X = spe_new[np.array(rows)]
nz = np.abs(X).sum(1) > 0
out["club_posthoc"] = probe(X[nz], np.array(elos, np.float64)[nz], "club")

out["note"] = ("Matilda-space embeddings (style_token_3k / posthoc_lostyle_3k), "
               "L2-normalized, closed-form ridge, 5-fold CV, seed 23")
json.dump(out, open(OUT_JSON, "w"), indent=1)
print(json.dumps(out, indent=1))
print("PROBE DONE", flush=True)
