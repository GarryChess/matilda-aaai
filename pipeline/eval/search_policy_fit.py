"""Search-allocation probe, stage 2 (the fit): is WHERE to spend search
compute learnable from pre-search features? A deliberately minimal policy --
closed-form ridge regressors predicting each arm's NLL gain from strictly
pre-search features, then a Lagrangian sweep tracing the NLL-vs-compute
frontier on held-out PLAYERS. Feasibility probe for the candidate-token
contract ("which moves to search, and how deeply, becomes an action space"),
not a search-controller contribution.

Inputs : search_policy_rows.parquet   (stage 1: 3-arm NLLs + features)
         search_cost_receipt.json     (stage 0: measured d21/d14 cost ratio;
                                       falls back to the [3,10] band alone)
Outputs: search_policy_demo.json, figures/search_policy_pareto.{png,svg}

Baselines that keep it honest: the three fixed arms; the random-mixture
chord (any budget is reachable by mixing fixed arms -- the policy only
counts where it beats the chord); a hindsight oracle (the same allocation
rule with TRUE gains) bounding the learnable headroom. Player-disjoint
50/50 split (RandomState(0)); player-stratified bootstrap CIs (seed 23).

  .venv/bin/python eval/search_policy_fit.py
"""
from __future__ import annotations
import json, os

import numpy as np
import pandas as pd

RIDGE_LAM, SEED_SPLIT, SEED_BOOT, REPS = 1.0, 0, 23, 2000
# sensitivity band for the d21/d14 cost ratio: from the nominal time-cap
# ratio (30s/10s = 3, the floor) to beyond the measured ratio (~15x, see
# search_cost_receipt.json) -- claims must hold across the whole band
R_BAND = (3.0, 20.0)
MC = "data/movehead_cache/"


def featurize(df):
    f = [np.asarray(df.elo, np.float64) / 1000.0,
         np.asarray(df.ply, np.float64) / 40.0,
         np.log1p(np.asarray(df.tc_base, np.float64)) / 7.0,
         np.log1p(np.asarray(df.tc_inc, np.float64)),
         np.log1p(np.clip(np.asarray(df.clk_self, np.float64), 0, None)) / 7.0,
         np.asarray(df.win_prob, np.float64),
         np.abs(np.asarray(df.win_prob, np.float64) - 0.5),
         np.asarray(df.prior_entropy, np.float64),
         np.asarray(df.prior_top1, np.float64),
         np.asarray(df.prior_margin, np.float64),
         np.asarray(df.n_legal, np.float64) / 40.0]
    for ph in (0, 1, 2):
        f.append((np.asarray(df.phase) == ph).astype(np.float64))
    X = np.stack(f, 1)
    return np.hstack([X, np.ones((len(X), 1))])


def ridge_fit(X, y):
    A = X.T @ X + RIDGE_LAM * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ y)


def frontier(values, costs, nlls_by_arm, lambdas):
    """values/costs: (n, 3) predicted gain + cost per arm; returns per-lambda
    (mean_cost, mean_nll, arm shares) using ACTUAL nlls of the chosen arms."""
    pts = []
    for lam in lambdas:
        util = values - lam * costs
        pick = util.argmax(1)
        nll = nlls_by_arm[np.arange(len(pick)), pick].mean()
        pts.append({"lambda": float(lam), "cost": float(costs[np.arange(len(pick)), pick].mean()),
                    "nll": float(nll),
                    "share": [float((pick == a).mean()) for a in range(3)]})
    return pts


def chord_nll(fixed, cost):
    """lower envelope of segments between fixed points at a given mean cost"""
    (c0, n0), (c1, n1), (c2, n2) = fixed
    best = np.inf
    for (ca, na), (cb, nb) in (((c0, n0), (c1, n1)), ((c1, n1), (c2, n2)), ((c0, n0), (c2, n2))):
        if min(ca, cb) - 1e-12 <= cost <= max(ca, cb) + 1e-12 and abs(cb - ca) > 1e-12:
            t = (cost - ca) / (cb - ca)
            best = min(best, na + t * (nb - na))
    return best


def main():
    df = pd.read_parquet(os.environ.get("ROWS", MC + "search_policy_rows.parquet"))
    rec_p = MC + "search_cost_receipt.json"
    receipt = json.load(open(rec_p)) if os.path.exists(rec_p) else None
    r_meas = receipt["ratio_mean"] if receipt else None

    pids = np.sort(df.pid.unique())
    rng = np.random.RandomState(SEED_SPLIT)
    perm = rng.permutation(len(pids))
    train_p = set(pids[perm[: len(pids) // 2]])
    tr = df[df.pid.isin(train_p)]
    te = df[~df.pid.isin(train_p)].reset_index(drop=True)

    Xtr, Xte = featurize(tr), featurize(te)
    g14_tr = tr.nll_none.values - tr.nll_d14.values
    g21_tr = tr.nll_none.values - tr.nll_d21.values
    w14, w21 = ridge_fit(Xtr, g14_tr), ridge_fit(Xtr, g21_tr)
    v = np.stack([np.zeros(len(te)), Xte @ w14, Xte @ w21], 1)      # predicted
    vt = np.stack([np.zeros(len(te)), te.nll_none.values - te.nll_d14.values,
                   te.nll_none.values - te.nll_d21.values], 1)       # true (oracle)
    nlls = np.stack([te.nll_none.values, te.nll_d14.values, te.nll_d21.values], 1)

    lambdas = np.geomspace(3.0, 1e-4, 60)
    out = {"n_test_rows": int(len(te)), "n_test_players": int(te.pid.nunique()),
           "n_train_rows": int(len(tr)), "split_seed": SEED_SPLIT,
           "cost_ratio": {"measured": r_meas, "band": list(R_BAND),
                          "receipt": {k: receipt[k] for k in ("n", "sf", "hardware", "ratio_ci95")} if receipt else None},
           "frontiers": {}}

    rs = [("r_measured", r_meas)] if r_meas else []
    rs += [("r_lo", R_BAND[0]), ("r_hi", R_BAND[1])]
    for tag, r in rs:
        costs = np.tile(np.array([0.0, 1.0, r]), (len(te), 1))
        fixed = [(0.0, float(nlls[:, 0].mean())), (1.0, float(nlls[:, 1].mean())),
                 (r, float(nlls[:, 2].mean()))]
        pol = frontier(v, costs, nlls, lambdas)
        orc = frontier(vt, costs, nlls, lambdas)
        for p in pol:
            p["chord_nll"] = chord_nll(fixed, p["cost"])
        out["frontiers"][tag] = {"r": r, "fixed": fixed, "policy": pol, "oracle": orc}

    # headline @ half the all-d14 budget (cost = 0.5 d14-equivalents/position)
    r0 = rs[0][1]
    costs = np.tile(np.array([0.0, 1.0, r0]), (len(te), 1))
    fixed = [(0.0, float(nlls[:, 0].mean())), (1.0, float(nlls[:, 1].mean())), (r0, float(nlls[:, 2].mean()))]
    pol = out["frontiers"][rs[0][0]]["policy"]
    tgt = min(pol, key=lambda p: abs(p["cost"] - 0.5))
    lam_h = tgt["lambda"]
    util = v - lam_h * costs
    pick = util.argmax(1)
    picked_nll = nlls[np.arange(len(pick)), pick]
    ch = chord_nll(fixed, float(costs[np.arange(len(pick)), pick].mean()))
    # player-stratified bootstrap on (chord - policy) NLL at this budget
    te_pids = te.pid.values
    upids = np.unique(te_pids)
    idx_by_p = {p: np.where(te_pids == p)[0] for p in upids}
    brng = np.random.default_rng(SEED_BOOT)
    deltas = []
    for _ in range(REPS):
        sel = brng.choice(upids, size=len(upids), replace=True)
        ii = np.concatenate([idx_by_p[p] for p in sel])
        # chord fixed points recomputed on the SAME resample -- shared
        # player-level variance cancels in the difference
        fx = [(0.0, float(nlls[ii, 0].mean())), (1.0, float(nlls[ii, 1].mean())),
              (r0, float(nlls[ii, 2].mean()))]
        c = float(costs[ii, pick[ii]].mean())
        deltas.append(chord_nll(fx, c) - float(picked_nll[ii].mean()))
    # oracle at the same budget (learnable-headroom bound)
    upick = (vt - lam_h * costs).argmax(1)
    orc_nll = float(nlls[np.arange(len(upick)), upick].mean())
    orc_cost = float(costs[np.arange(len(upick)), upick].mean())
    # cost to MATCH the all-d14 NLL -- measured on the TWO-ARM (none/d14)
    # policy, which is r-free ("which positions deserve search at all"); the
    # 3-arm sweep can transiently buy overpriced d21 near cost 1, which makes
    # its match-cost an artifact of r rather than of the ranking
    d14_nll = float(nlls[:, 1].mean())
    costs2 = np.tile(np.array([0.0, 1.0, np.inf]), (len(te), 1))
    pol2 = frontier(v, costs2, nlls, lambdas)
    out["frontiers"]["two_arm"] = {"r": None, "policy": pol2,
                                   "fixed": [(0.0, float(nlls[:, 0].mean())), (1.0, d14_nll)]}
    match = [p for p in pol2 if p["nll"] <= d14_nll]
    match_cost = min(p["cost"] for p in match) if match else None
    # r-free headline: fraction of the none->d14 gain captured at half cost
    # (the chord captures exactly its cost share, so this IS the chord-beat
    # restated in gain units)
    none_nll = float(nlls[:, 0].mean())
    g_total = none_nll - d14_nll
    tgt2 = min(pol2, key=lambda p: abs(p["cost"] - 0.5))
    out["gain_capture_at_half_cost"] = {
        "cost": round(tgt2["cost"], 3),
        "captured_pct": round(100 * (none_nll - tgt2["nll"]) / g_total, 1),
        "chord_captured_pct": round(100 * tgt2["cost"], 1)}
    out["headline_at_half_d14_budget"] = {
        "r_used": r0, "cost": tgt["cost"], "policy_nll": round(float(picked_nll.mean()), 4),
        "chord_nll": round(ch, 4),
        "policy_vs_chord_nats": round(ch - float(picked_nll.mean()), 5),
        "policy_vs_chord_pct": round(100 * (ch - float(picked_nll.mean())) / ch, 2),
        "policy_vs_chord_ci95": [round(float(np.percentile(deltas, 2.5)), 5),
                                 round(float(np.percentile(deltas, 97.5)), 5)],
        "policy_vs_chord_pct_ci95": [round(100 * float(np.percentile(deltas, 2.5)) / ch, 1),
                                     round(100 * float(np.percentile(deltas, 97.5)) / ch, 1)],
        "oracle_nll_at_similar_budget": {"nll": round(orc_nll, 4), "cost": round(orc_cost, 3)},
        "share_none_d14_d21": tgt["share"], "boot": {"reps": REPS, "seed": SEED_BOOT, "unit": "player"}}
    out["cost_to_match_all_d14"] = {"r_used": r0, "all_d14_nll": round(d14_nll, 4),
                                    "policy_cost": round(match_cost, 3) if match_cost is not None else None}
    ex = json.load(open(MC + "exclusions.json"))
    import hashlib
    out["_provenance"] = {"exclusions": {"n_pids": len(ex["bad_pids"]),
                          "sha1": hashlib.sha1(json.dumps(ex["bad_pids"]).encode()).hexdigest()[:12]},
                          "rows": MC + "search_policy_rows.parquet"}
    json.dump(out, open(os.environ.get("OUT_JSON", MC + "search_policy_demo.json"), "w"), indent=1)
    h = out["headline_at_half_d14_budget"]
    print(json.dumps({"fixed_" + rs[0][0]: out["frontiers"][rs[0][0]]["fixed"], "headline": h}, indent=1))
    print("SEARCH POLICY FIT DONE", flush=True)


if __name__ == "__main__":
    main()
