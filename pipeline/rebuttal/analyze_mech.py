"""E7 mechanism + E8 time pressure on per-row dumps of two arms scored on the same rows
(with-engine W vs no-engine N, e.g. E1' or the twins), all vs Maia-3.

E7: the 2x2 of (human played the engine's top move) x (the prior's top candidate is refuted:
cp loss >= 100 vs the engine's best), per cell: rows, gain of W over Maia-3, engine marginal
W over N, and each cell's share of the total NLL reduction. Then the conditional test on rows
where the human did NOT play the engine's move: both arms' distributions renormalized with
the engine's move removed (nll + log(1 - p_engine)). W ~ N there = the engine signal is used
only as an agreement bet; W better = it also learned to demote refuted candidates.
E8: the same gains by the mover's clock (s left), split by engine agreement.
Player-bootstrap CIs (2000 reps, seed 23) on every marginal.

  python rebuttal/analyze_mech.py <W dump.npz> <N dump.npz> [min_elo] > out.json
"""
import json, os, sys

import numpy as np, pandas as pd

W, N = np.load(sys.argv[1]), np.load(sys.argv[2])
MIN_ELO = int(sys.argv[3]) if len(sys.argv) > 3 else 2800
SIDECAR = os.environ.get("SIDECAR", "sf_sidecar")
PDIR = {"style_support": "style_support_tc", "style_query": "style_query_tc", "style_heldout": "style_heldout_tc"}
assert (W["shard"] == N["shard"]).all() and (W["row"] == N["row"]).all(), "arms scored different rows"
files = W["shard_files"]

refuted = np.zeros(len(W["row"]), bool); agree = np.zeros_like(refuted); scored = np.zeros_like(refuted)
clk = np.full(len(W["row"]), np.nan)
for s in np.unique(W["shard"]):
    f = str(files[s]); split = f.split("__")[0]
    z = np.load(f"data/movehead_cache/{split}/{f}")
    sc = np.load(f"data/movehead_cache/{SIDECAR}/{f}")
    mk = W["shard"] == s; r = W["row"][mk]
    cp = sc["sf_cp"][r].astype(float); cv = z["cand_valid"][r] > 0
    ok = (cp > -32001) & (sc["sf_valid"][r][:, None] > 0) & cv
    best = np.where(ok, cp, -1e9).max(1)
    top = np.where(cv, z["cand_logit"][r], -1e9).argmax(1)            # the prior's favourite
    cpt = cp[np.arange(len(r)), top]
    refuted[mk] = ok[np.arange(len(r)), top] & (best - cpt >= 100)
    eb = np.where(ok, (sc["sf_rank"][r] == 1), False)
    agree[mk] = (eb & (z["cand_idx"][r] == z["target"][r][:, None])).any(1)
    scored[mk] = ok.any(1)
    pq = f"data/positions/{PDIR.get(split, split)}/{f.split('__')[1][:-4]}.parquet"
    if "clk_self" in pd.read_parquet(pq).columns:
        clk[mk] = pd.read_parquet(pq, columns=["clk_self"]).clk_self.values[r]

keep = (W["elo"] >= MIN_ELO) & scored
pid = W["pid"]; g, inv = np.unique(pid, return_inverse=True)
rng = np.random.default_rng(23)
B = rng.integers(0, len(g), (2000, len(g)))


def gain(a, b, mk):
    """% NLL reduction of b over a on rows mk, with a player-bootstrap 95% CI."""
    sa, sb = np.bincount(inv[mk], a[mk], len(g)), np.bincount(inv[mk], b[mk], len(g))
    pt = 100 * (sa.sum() - sb.sum()) / sa.sum()
    A, Bb = sa[B].sum(1), sb[B].sum(1)
    lo, hi = np.percentile(100 * (A - Bb) / A, [2.5, 97.5])
    return {"pct": round(float(pt), 2), "ci": [round(float(lo), 2), round(float(hi), 2)]}


m3, nw, nn = W["nll3"], W["nllb"], N["nllb"]
tot = (nn - nw)[keep].sum()
out = {"rows": int(keep.sum()), "players": int(len(np.unique(pid[keep]))), "min_elo": MIN_ELO,
       "all": {"W_vs_m3": gain(m3, nw, keep), "N_vs_m3": gain(m3, nn, keep), "W_vs_N": gain(nn, nw, keep)}, "cells": {}}
for a in (True, False):
    for rf in (True, False):
        mk = keep & (agree == a) & (refuted == rf)
        if mk.sum() < 200:
            continue
        out["cells"][f"{'played' if a else 'avoided'}_engine_top|prior_{'refuted' if rf else 'sound'}"] = {
            "rows": int(mk.sum()), "row_share": round(float(mk.sum() / keep.sum()), 3),
            "W_vs_m3": gain(m3, nw, mk), "W_vs_N": gain(nn, nw, mk),
            "share_of_engine_reduction": round(float((nn - nw)[mk].sum() / tot), 3)}
dev = keep & ~agree & ~np.isnan(W["lpeb"]) & ~np.isnan(N["lpeb"])
ren = lambda nll, lpe: nll + np.log1p(-np.minimum(np.exp(lpe), 1 - 1e-6))
out["deviation_renormalized"] = {"rows": int(dev.sum()), "note": "engine's top move removed, both arms renormalized",
                                 "W_vs_N": gain(ren(nn, N["lpeb"]), ren(nw, W["lpeb"]), dev),
                                 "W_vs_m3": gain(ren(m3, W["lpe3"]), ren(nw, W["lpeb"]), dev)}
out["clock"] = {}
for lo, hi in ((0, 10), (10, 30), (30, 60), (60, 1e9)):
    for a in (None, True, False):
        mk = keep & (clk >= lo) & (clk < hi) & (True if a is None else agree == a)
        if mk.sum() >= 200:
            out["clock"][f"{lo}-{hi if hi < 1e9 else 'inf'}s" + ("" if a is None else ("|played" if a else "|avoided"))] = {
                "rows": int(mk.sum()), "agree_rate": round(float(agree[mk].mean()), 3),
                "W_vs_m3": gain(m3, nw, mk), "W_vs_N": gain(nn, nw, mk)}
print(json.dumps(out, indent=1))
