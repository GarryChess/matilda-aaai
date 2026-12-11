"""Qualitative breakdowns: every condition is a boolean mask over the row-
aligned (perplayer_main, move_tags) pair -- no model runs. For each condition
x {all 2500+, GM 2800+}: base and identity gains with 95% player-stratified
bootstrap CIs (players resampled with replacement, 2000 reps, seed 23).
Also: per-player gain distribution and the sharpness curve.

  .venv/bin/python eval/eval_breakdowns.py

Writes data/movehead_cache/breakdowns.json
"""
from __future__ import annotations
import hashlib, json, os

import numpy as np
import pandas as pd
import os
MODEL_TAG = os.environ.get("MODEL_TAG", "")

pp = pd.read_parquet(f"data/movehead_cache/perplayer_main{MODEL_TAG}.parquet")
tg = pd.read_parquet("data/movehead_cache/move_tags.parquet")
assert len(pp) == len(tg) and int(np.abs(pp.elo.values - tg.elo.values).max()) == 0
rng = np.random.default_rng(23)


def gain_ci(mask, col="nll_base", ref="nll_m3", reps=2000):
    sub = pp[mask]
    if len(sub) < 800:
        return None
    g = sub.groupby("pid").agg(sr=(ref, "sum"), sc=(col, "sum"))
    point = 100 * (g.sr.sum() - g.sc.sum()) / g.sr.sum()
    idx = rng.integers(0, len(g), size=(reps, len(g)))
    sr, sc = g.sr.values, g.sc.values
    boots = 100 * (sr[idx].sum(1) - sc[idx].sum(1)) / sr[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n": int(mask.sum()), "n_players": len(g), "pct": round(float(point), 3),
            "ci95": [round(float(lo), 3), round(float(hi), 3)]}


def block(mask):
    return {"base": gain_ci(mask, "nll_base", "nll_m3"),
            "identity": gain_ci(mask, "nll_personal", "nll_generic")}


CONDS = {}
for lo_, hi_ in [(0, 10), (10, 20), (20, 30), (30, 40), (40, 60), (60, 10_000)]:
    CONDS[f"ply_{lo_}-{hi_ if hi_ < 10_000 else 'up'}"] = (tg.ply >= lo_) & (tg.ply < hi_)
for v, nm in ((0, "opening"), (1, "middlegame"), (2, "endgame")):
    CONDS[f"phase_{nm}"] = tg.phase == v
for c in ("quiet_pawn", "castle", "castle_short", "castle_long", "check", "mate",
          "rook_open", "rook_semiopen", "knight_threat", "knight_fork", "knight_defend"):
    CONDS[f"class_{c}"] = tg[c].astype(bool)
CONDS["rank_1"] = tg.maia_rank == 1
CONDS["rank_2"] = tg.maia_rank == 2
CONDS["rank_3-5"] = tg.maia_rank.between(3, 5)
CONDS["rank_6-16"] = tg.maia_rank.between(6, 16)
CONDS["rank_outside"] = tg.maia_rank == 17
q = tg.maia_entropy.quantile([0.25, 0.5, 0.75]).values
CONDS["entropy_q1_confident"] = tg.maia_entropy <= q[0]
CONDS["entropy_q2"] = (tg.maia_entropy > q[0]) & (tg.maia_entropy <= q[1])
CONDS["entropy_q3"] = (tg.maia_entropy > q[1]) & (tg.maia_entropy <= q[2])
CONDS["entropy_q4_uncertain"] = tg.maia_entropy > q[2]
clk = tg.clk_self
CONDS["clock_lt10s"] = (clk >= 0) & (clk < 10)
CONDS["clock_10-30s"] = (clk >= 10) & (clk < 30)
CONDS["clock_30-60s"] = (clk >= 30) & (clk < 60)
CONDS["clock_gt60s"] = clk >= 60
CONDS["sf_scored_engine_move"] = tg.sf_valid & tg.sf_top1
CONDS["sf_scored_non_engine"] = tg.sf_valid & ~tg.sf_top1

out = {"entropy_quartiles": [round(float(x), 3) for x in q], "conditions": {}}
gm = pp.elo.values >= 2800
for name, m in CONDS.items():
    m = m.values if hasattr(m, "values") else m
    out["conditions"][name] = {"all": block(m), "gm2800": block(m & gm)}
    print(name, "ok", flush=True)

# per-player gain distribution (players with >= 100 eval rows)
g = pp.groupby("pid").agg(n=("nll_m3", "size"), sr=("nll_m3", "sum"), sb=("nll_base", "sum"),
                          sg=("nll_generic", "sum"), sp=("nll_personal", "sum"),
                          elo=("elo", "mean"))
g = g[g.n >= 100]
g["base_gain"] = 100 * (g.sr - g.sb) / g.sr
g["id_gain"] = 100 * (g.sg - g.sp) / g.sg
out["per_player"] = {
    "n_players": len(g), "min_rows": 100,
    "base_improved_pct": round(float(100 * (g.base_gain > 0).mean()), 2),
    "identity_improved_pct": round(float(100 * (g.id_gain > 0).mean()), 2),
    "base_gain_deciles": [round(float(x), 3) for x in np.percentile(g.base_gain, range(10, 100, 10))],
    "id_gain_deciles": [round(float(x), 3) for x in np.percentile(g.id_gain, range(10, 100, 10))],
    "hist_base": {"edges": [round(float(x), 2) for x in np.histogram(np.clip(g.base_gain, -5, 15), bins=40)[1]],
                  "counts": [int(x) for x in np.histogram(np.clip(g.base_gain, -5, 15), bins=40)[0]]}}

# sharpness: fraction of rows where the model gives the played move >= t
ts = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
out["sharpness"] = {"thresholds": ts,
                    "maia3": [round(float((np.exp(-pp.nll_m3) >= t).mean()), 4) for t in ts],
                    "base": [round(float((np.exp(-pp.nll_base) >= t).mean()), 4) for t in ts]}

prov = {"exclusions": None}
if os.environ.get("INCLUDE_BOTS") != "1" and os.path.exists("data/movehead_cache/exclusions.json"):
    ex = json.load(open("data/movehead_cache/exclusions.json"))
    prov["exclusions"] = {"n_pids": len(ex["bad_pids"]),
                          "sha1": hashlib.sha1(json.dumps(ex["bad_pids"]).encode()).hexdigest()[:12]}
out["_provenance"] = prov
json.dump(out, open(f"data/movehead_cache/breakdowns{MODEL_TAG}.json", "w"), indent=1)
print("BREAKDOWNS DONE", flush=True)
