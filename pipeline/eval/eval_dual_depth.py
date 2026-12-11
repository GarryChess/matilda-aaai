"""Engine-signal depth robustness from the dual receipt: ~49k rows were scored
at BOTH depth 14/10s (the production annotation) and depth 21/30s. Two levels:

1. Feature agreement: best-candidate agreement, mean |cp delta|, and per-row
   rank correlation between the two depths' candidate rankings.
2. Model robustness: Base's NLL on exactly these rows, once with the d14
   features it was trained on and once with d21 features substituted (ranks
   re-derived from cp identically for both, so the comparison is apples to
   apples). If NLL barely moves, the pipeline is insensitive to engine-signal
   depth -- the cheap annotation was enough.

  .venv/bin/python eval/eval_dual_depth.py

Writes data/movehead_cache/dual_depth.json.
"""
from __future__ import annotations
import glob, json, os, re
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import sys
for _d in ("lib", "train", "eval"):
    sys.path.insert(0, _d)
_argv = sys.argv; sys.argv = _argv[:1]
from train_base_tc import TXTC, dev, BUF
from train_sf_smoke import FD_BASE, FD_SF, tensors_sf
from train_base_hi import to
sys.argv = _argv

MISS = -32001


def ranks_from_cp(cp):
    """rank 1..k among scored candidates (higher cp = better), 0 = unscored."""
    cp = np.asarray(cp, np.float32)
    rk = np.zeros(len(cp), np.int8)
    scored = np.where(cp > MISS)[0]
    order = scored[np.argsort(-cp[scored], kind="stable")]
    for j, i in enumerate(order):
        rk[i] = j + 1
    return rk


print("=== 1. collect dual rows from wave outputs", flush=True)
per_shard = defaultdict(list)   # (dir, stem) -> [(row, cp14, cp21)]
n_dual = 0
for f in sorted(glob.glob("data/sf_out/wave*/task_*.parquet")):
    df = pd.read_parquet(f, columns=["src", "row", "cp", "cp_dual"])
    df = df[df.cp_dual.notna()]
    for src, row, cp, cpd in zip(df.src, df.row, df.cp, df.cp_dual):
        d_, stem = src.split("//")
        if os.environ.get("EVAL_SIDE_ONLY") == "1" and (d_.startswith("hi3k") or not re.search(r"(query|heldout)", d_)):
            continue
        per_shard[(d_, stem)].append((int(row), np.asarray(cp, np.int32), np.asarray(cpd, np.int32)))
        n_dual += 1
print(f"    {n_dual:,} dual rows across {len(per_shard)} shards", flush=True)
n_raw_all = n_dual

# Human benchmark: apply the loader-exact per-shard exclusion masks (BOT/TOS
# accounts) before ANY statistic -- the raw dual re-search is ~50% engine
# accounts (it targets 2800+, where bots dominate the public population).
import os
if os.environ.get("INCLUDE_BOTS") != "1":
    n_raw = n_dual; n_dual = 0
    for key in list(per_shard):
        mp = os.environ.get("MASK_DIR", "data/movehead_cache/exclusion_masks") + "/{}__{}.npy".format(*key)
        if os.path.exists(mp):
            keep = np.load(mp)
            per_shard[key] = [t for t in per_shard[key] if keep[t[0]]]
        n_dual += len(per_shard[key])
    print(f"    human filter: {n_dual:,} of {n_raw:,} rows survive the BOT/TOS masks", flush=True)

print("=== 2. feature agreement", flush=True)
best_agree, cp_dev, taus = [], [], []
for rows in per_shard.values():
    for _, cp14, cp21 in rows:
        r14, r21 = ranks_from_cp(cp14), ranks_from_cp(cp21)
        if (r14 == 1).any() and (r21 == 1).any():
            best_agree.append(int(np.argmax(r14 == 1) == np.argmax(r21 == 1)))
        both = (cp14 > MISS) & (cp21 > MISS)
        if both.sum() >= 2:
            cp_dev.append(float(np.abs(cp14[both] - cp21[both]).mean()))
            a, b = r14[both].astype(float), r21[both].astype(float)
            taus.append(float(np.corrcoef(a, b)[0, 1]))
agree = float(np.mean(best_agree)); cpdev = float(np.mean(cp_dev)); tau = float(np.nanmean(taus))
print(f"    best-candidate agreement {100*agree:.1f}%  mean|dcp| {cpdev:.0f}cp  rank corr {tau:.3f}", flush=True)

print("=== 3. model NLL, d14 vs d21 features on identical rows", flush=True)
m = TXTC(heads=8)
m.tp = nn.Linear(FD_BASE + FD_SF + 32, m.tp.out_features)
m = m.to(dev)
sd = {k: v for k, v in torch.load(os.environ.get("BASE_CKPT", "data/movehead_cache/checkpoints/base_hi/base_hi.pt"), map_location=dev).items() if not k.startswith("sp")}
m.load_state_dict(sd, strict=False); m.eval()

KEYS = ("maia_logits", "maia_hidden", "maia_importance", "legal_mask",
        "cand_idx", "cand_logit", "cand_valid", "target", "elo_self", "tc_base", "tc_inc")
nll = {"d14": [], "d21": [], "maia3": []}
elos = []
with torch.no_grad():
    for (d_, stem), rows in sorted(per_shard.items()):
        if not rows:   # every dual row in this shard was a BOT/TOS account
            continue
        npzs = glob.glob(f"data/movehead_cache/{d_}/*__{stem}.npz")
        if not npzs:
            continue
        z = np.load(npzs[0])
        ix = np.array([r for r, _, _ in rows])
        base = {}
        n = len(z["target"])
        for k in KEYS:
            base[k] = z[k][ix] if k in z.files else np.full(len(ix), 300 if k == "tc_base" else 0, np.int32)
        for tag, col in (("d14", 1), ("d21", 2)):
            cp = np.stack([r[col] for r in rows])
            d = dict(base)
            d["sf_cp"] = cp
            d["sf_rank"] = np.stack([ranks_from_cp(c) for c in cp])
            d["sf_valid"] = np.ones(len(ix), np.int8)
            T = tensors_sf(d, True)
            for i in range(0, len(T["tg"]), 1024):
                b = to(T, slice(i, i + 1024))
                lp = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], pid=None, style=False)
                nll[tag].append((-lp.gather(1, b["tg"][:, None])).squeeze(1).cpu())
                if tag == "d14":
                    lp3 = torch.log_softmax(b["ml"] + torch.clamp(torch.log(b["lm"]), min=-1e9), -1)
                    nll["maia3"].append((-lp3.gather(1, b["tg"][:, None])).squeeze(1).cpu())
        elos.append(base["elo_self"])

v = {k: torch.cat(x).numpy() for k, x in nll.items()}
el = np.concatenate(elos)
out = {"n_dual_rows": n_dual, "n_dual_raw": n_raw_all, "n_scored": int(len(v["d14"])),
       "feature_agreement": {"best_candidate_pct": round(100 * agree, 2),
                             "mean_abs_cp_delta": round(cpdev, 1),
                             "rank_corr": round(tau, 3)},
       "model": {}}
if os.environ.get("INCLUDE_BOTS") != "1":
    import hashlib as _hl
    _ex = json.load(open("data/movehead_cache/exclusions.json"))
    out["_provenance"] = {"exclusions": {
        "n_pids": len(_ex["bad_pids"]),
        "sha1": _hl.sha1(json.dumps(_ex["bad_pids"]).encode()).hexdigest()[:12]}}
for lo, hi in [(2800, 3000), (3000, 4000), (2800, 4000)]:
    mk = (el >= lo) & (el < hi)
    if mk.sum() < 500:
        continue
    g = lambda k: float(100 * (v["maia3"][mk].mean() - v[k][mk].mean()) / v["maia3"][mk].mean())
    out["model"][f"{lo}-{hi}"] = {"n": int(mk.sum()),
                                  "base_d14_vs_m3_pct": round(g("d14"), 3),
                                  "base_d21_vs_m3_pct": round(g("d21"), 3),
                                  "d21_minus_d14_pp": round(g("d21") - g("d14"), 3)}
json.dump(out, open(os.environ.get("OUT_JSON", "data/movehead_cache/dual_depth.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
print("DUAL DEPTH DONE", flush=True)
