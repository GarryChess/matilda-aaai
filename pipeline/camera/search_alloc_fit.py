"""Search-allocation probe, the fit: is where (and how much) to search predictable before searching?

Inputs
  analysis/search_alloc_rows.parquet   hi2800_query, and search_alloc_sq/sa14_sq_*/rows.parquet
                                       (style_query, 50 cluster slices): together every main-benchmark
                                       evaluation row; per-row NLL of the final model (3 seeds) with no search and
                                       with the prior's top-k candidates searched (k = 1..16), the
                                       model's own expected gain KL(p_k || p_none), and pre-search
                                       features (camera/search_alloc_pass.py)
  analysis/search_alloc_cost.json      measured cost of searching the top-k candidates, relative to
                                       the full 16-candidate search (eval/measure_topk_cost.py)
  perrow/lc0fC_n{100,800,3200}_s*, perrow/twinA_s*   Lc0 node-budget scores (2800+, style_query)

Settings
  binary   each position: no search or the full 16-candidate search
  ladder   each position: no search or search the prior's top k, k in {1, 2, 4, 8, 16}
  lc0      each position: no search (the engine-free model) or Lc0 at 100 / 800 / 3,200 nodes;
           cost = measured wall time relative to 800 nodes (analysis/search_alloc_lc0_cost.json)

Policies, all fitted on half of the players and evaluated on the other half (3 split seeds x 3
model seeds): for each option a regressor predicts the NLL gain over no search from pre-search
features only; each position takes the option maximizing predicted gain - lambda * cost, lambda
swept. Learners: ridge (closed form, standardized features) and gradient-boosted trees
(sklearn HistGradientBoostingRegressor). References on the same rows:
  fixed      one option everywhere; chord = random mixing of fixed options (any budget)
  expected   the same rule with the model's own expected gain KL(p_k || p_none): what the model itself
             believes each search buys (overstates it where the model is overconfident)
  post_search  boosted trees given the pre-search features plus each option's KL: the best this
             learner does once every search result is known -- the practical ceiling for any
             pre-search allocator (search is deterministic: repeat searches are identical,
             analysis/search_alloc_cost.json, so the remaining gap to `realized` is the human's
             move, not search noise)
  realized   the same rule with each row's realized gain: exploits the human's actual move, an upper
             bound no allocator can reach

Headline budget: half the cost of searching every position fully. Reported there: NLL of each
policy, % lower NLL than the chord, share of the full-search gain captured; player-bootstrap CI
(2,000 resamples, seed 23) on (chord - policy) for split seed 0, model seed 0, plus the spread.

  .venv/bin/python camera/search_alloc_fit.py      (from pipeline/)
Writes analysis/search_alloc.json (numbers + frontier curves for the figure).

Feeds: technical supplement, "Search-allocation probe" (numbers.json section search_alloc ->
\\NSearchAlloc... macros; figure cam_search_alloc). Reproduction: release/reproduce/search_alloc.md.
"""
from __future__ import annotations

import json

import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import os
C = os.environ.get("SA_CAMERA", "data/camera")
SQ_GLOB = os.environ.get("SA_SQ_GLOB", f"{C}/search_alloc_sq/sa14_sq_*/rows.parquet")
KEY = ["split", "shard", "row"]
BUDGET = 0.5
LAMBDAS = np.concatenate([[0.0], np.logspace(-5, 1.5, 300)])
REPS, BOOT_SEED = 2000, 23


def load_rows():
    import glob
    parts = [pd.read_parquet(f"{C}/analysis/search_alloc_rows.parquet")]  # hi2800_query (local pass)
    parts += [pd.read_parquet(f) for f in sorted(glob.glob(SQ_GLOB))]  # style_query (cluster)
    for x in parts:
        for c in ("split", "shard"):
            x[c] = x[c].astype(str)
    d = pd.concat(parts, ignore_index=True)
    assert not d.duplicated(KEY).any()
    # every row must reproduce the main table's per-row NLL with all 16 candidates searched
    for s in range(3):
        p = pd.read_parquet(f"{C}/perrow/matilda_s{s}.parquet", columns=KEY + ["nll"])
        p["split"] = p["split"].astype(str); p["shard"] = p["shard"].astype(str)
        j = d[KEY + [f"nll_16_s{s}"]].merge(p, on=KEY, how="left")
        ok = (j[f"nll_16_s{s}"] - j["nll"]).abs() < 1e-3
        assert ok.mean() > 0.999, (s, ok.mean())
    r = pd.read_parquet(f"{C}/benchmark/rows.parquet", columns=KEY + ["player", "ply", "phase", "clk_self"])
    r["split"] = r["split"].astype(str); r["shard"] = r["shard"].astype(str)
    d = d.merge(r, on=KEY, how="left")
    assert d["player"].notna().all()
    return d


def features(d, cand=True):
    f = {"elo": d["elo"] / 1000 if "elo" in d else d["elo_self"] / 1000, "ply": d["ply"] / 40,
         "tcb": np.log1p(d["tc_base"]) / 7, "tci": np.log1p(d["tc_inc"]),
         "clk": np.log1p(d["clk_self"].clip(lower=0).fillna(0)) / 7, "clk_na": d["clk_self"].isna().astype(float)}
    for ph in (0, 1, 2):
        f[f"ph{ph}"] = (d["phase"] == ph).astype(float)
    if cand:
        for j in range(16):
            f[f"pc{j + 1}"] = d[f"pc{j + 1}"]
        f.update(ent=d["prior_entropy"], marg=d["prior_margin"], nleg=d["n_legal"] / 40, ncand=d["n_cand"] / 16)
    else:
        f.update(p1=d["maia_p1"], ent=d["maia_entropy"])
    return np.column_stack([np.asarray(v, np.float64) for v in f.values()])


def ridge(Xtr, ytr, Xte, lam=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A = np.hstack([(Xtr - mu) / sd, np.ones((len(Xtr), 1))]); Bm = np.hstack([(Xte - mu) / sd, np.ones((len(Xte), 1))])
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ ytr)
    return Bm @ w


def gbm(Xtr, ytr, Xte):
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                                      l2_regularization=1.0, random_state=0)
    return m.fit(Xtr, ytr).predict(Xte)


def frontier(score, cost, nll):
    """score/nll: (n, options) with option 0 = no search (score 0, cost 0). Returns achieved
    (mean cost, mean nll) per lambda and the per-row choices."""
    pts, ch = [], []
    for lam in LAMBDAS:
        c = np.argmax(score - lam * cost[None, :], 1)
        pts.append((float(cost[c].mean()), float(nll[np.arange(len(c)), c].mean()))); ch.append(c)
    return np.array(pts), ch


def at_budget(pts, ch, cost, nll, b=BUDGET):
    """Lower envelope of the policy points, linearly mixed between the two bracketing points (a
    randomized choice between two lambdas): (nll at budget, per-row expected nll)."""
    o = np.argsort(pts[:, 0])
    P = pts[o]; CH = [ch[i] for i in o]
    hull = [0]
    for i in range(1, len(P)):
        if P[i, 1] < P[hull[-1], 1] - 1e-12:
            hull.append(i)
    P = P[hull]; CH = [CH[i] for i in hull]
    if b <= P[0, 0]:
        i = 0; w = 1.0; j = 0
    elif b >= P[-1, 0]:
        i = j = len(P) - 1; w = 1.0
    else:
        j = int(np.searchsorted(P[:, 0], b)); i = j - 1
        w = (P[j, 0] - b) / (P[j, 0] - P[i, 0])
    rows = np.arange(nll.shape[0])
    per = w * nll[rows, CH[i]] + (1 - w) * nll[rows, CH[j]]
    return float(per.mean()), per


def chord(cost, nll, b=BUDGET):
    """Random mixing of fixed options: lower convex envelope of (cost_o, mean nll_o)."""
    pts = sorted((float(cost[o]), float(nll[:, o].mean()), o) for o in range(len(cost)))
    hull = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1, _), (x2, y2, _) = hull[-2], hull[-1]
            if (y2 - y1) * (p[0] - x1) >= (p[1] - y1) * (x2 - x1):
                hull.pop()
            else:
                break
        hull.append(p)
    for (x1, y1, o1), (x2, y2, o2) in zip(hull, hull[1:]):
        if x1 <= b <= x2:
            w = (x2 - b) / (x2 - x1)
            return w * y1 + (1 - w) * y2, w * nll[:, o1] + (1 - w) * nll[:, o2], hull
    o = hull[-1][2]
    return float(nll[:, o].mean()), nll[:, o], hull


def boot(players, a, b):
    """CI of 100 * (sum a - sum b) / sum a over players."""
    codes, u = pd.factorize(players)
    A, Bs = np.bincount(codes, weights=a), np.bincount(codes, weights=b)
    W = np.random.default_rng(BOOT_SEED).multinomial(len(u), np.full(len(u), 1 / len(u)), size=REPS)
    r = 100 * (W @ A - W @ Bs) / (W @ A)
    return [round(float(np.percentile(r, 2.5)), 2), round(float(np.percentile(r, 97.5)), 2)]


def run_setting(name, d, opts, cost, nll_cols, kl_cols, cand=True, seeds=(0, 1, 2), split_seeds=(0, 1, 2)):
    if SMOKE:
        seeds, split_seeds = (0,), (0,)
    """opts: option labels, option 0 = no search. nll_cols/kl_cols: s -> list of column names."""
    X = features(d, cand)
    players = d["player"].values
    up = np.unique(players)
    res = {"options": opts, "cost": [round(float(c), 4) for c in cost], "fits": [], "curves": {}}
    for s in seeds:
        nll = d[nll_cols(s)].to_numpy(np.float64)
        gain = nll[:, :1] - nll  # gain over no search per option
        kl = d[kl_cols(s)].to_numpy(np.float64) if kl_cols else None
        for q in split_seeds:
            tr_p = set(np.random.RandomState(q).permutation(up)[: len(up) // 2])
            tr = np.array([p in tr_p for p in players]); te = ~tr
            nte, gte = nll[te], gain[te]
            fit = {"seed": s, "split": q, "n_test": int(te.sum()), "players_test": int(len(np.unique(players[te])))}
            fixed = [float(nte[:, o].mean()) for o in range(len(opts))]
            ch_nll, ch_per, hull = chord(cost, nte)
            fit["fixed"] = fixed; fit["chord"] = ch_nll
            scores = {}
            for lname, learner in (("ridge", ridge), ("gbm", gbm)):
                pred = np.zeros_like(gte)
                for o in range(1, len(opts)):
                    pred[:, o] = learner(X[tr], gain[tr, o], X[te])
                scores[lname] = pred
            if kl is not None:
                scores["expected"] = np.hstack([np.zeros((te.sum(), 1)), kl[te]])
                # post-search ceiling: the same boosted trees, also given what each search changed
                # (the model's KL per option) -- learnable only after paying for every search
                Xp = np.hstack([X, kl])
                pred = np.zeros_like(gte)
                for o in range(1, len(opts)):
                    pred[:, o] = gbm(Xp[tr], gain[tr, o], Xp[te])
                scores["post_search"] = pred
            scores["realized"] = gte
            for lname, sc in scores.items():
                pts, ch = frontier(sc, cost, nte)
                v, per = at_budget(pts, ch, cost, nte)
                fit[lname] = {"nll_at_budget": v,
                              "vs_chord_pct": 100 * (ch_nll - v) / ch_nll,
                              "captured_pct": 100 * (fixed[0] - v) / (fixed[0] - fixed[-1]) if fixed[0] != fixed[-1] else None}
                if s == 0 and q == 0:
                    fit[lname]["vs_chord_ci"] = boot(players[te], ch_per, per)
                    res["curves"][lname] = pts[np.argsort(pts[:, 0])].round(5).tolist()
                # cost at which the policy first matches searching every position fully
                full = fixed[-1] if len(opts) > 1 else None
                ok = pts[pts[:, 1] <= full]
                fit[lname]["cost_to_match_full"] = float(ok[:, 0].min()) if len(ok) else None
            if s == 0 and q == 0:
                res["curves"]["fixed"] = [[float(cost[o]), fixed[o]] for o in range(len(opts))]
                res["curves"]["chord"] = [[h[0], h[1]] for h in hull]
            res["fits"].append(fit)
            print(name, s, q, {k: round(fit[k]["vs_chord_pct"], 2) for k in scores}, flush=True)
    agg = {}
    for lname in res["fits"][0]:
        if isinstance(res["fits"][0][lname], dict):
            v = [f[lname]["vs_chord_pct"] for f in res["fits"]]
            c = [f[lname]["captured_pct"] for f in res["fits"] if f[lname]["captured_pct"] is not None]
            m = [f[lname]["cost_to_match_full"] for f in res["fits"]]
            agg[lname] = {"vs_chord_pct": round(float(np.mean(v)), 2), "vs_chord_range": [round(min(v), 2), round(max(v), 2)],
                          "captured_pct": round(float(np.mean(c)), 1) if c else None,
                          "vs_chord_ci_s0": res["fits"][0][lname].get("vs_chord_ci"),
                          "cost_to_match_full": round(float(np.mean(m)), 3) if all(x is not None for x in m) else None,
                          "nll_at_budget": round(float(np.mean([f[lname]["nll_at_budget"] for f in res["fits"]])), 4)}
    agg["fixed"] = [round(float(np.mean([f["fixed"][o] for f in res["fits"]])), 4) for o in range(len(opts))]
    agg["chord"] = round(float(np.mean([f["chord"] for f in res["fits"]])), 4)
    agg["n_test_mean"] = int(np.mean([f["n_test"] for f in res["fits"]]))
    agg["players_test_mean"] = int(np.mean([f["players_test"] for f in res["fits"]]))
    res["summary"] = agg
    return res


def lc0_rows():
    r = pd.read_parquet(f"{C}/benchmark/rows.parquet",
                        columns=KEY + ["player", "elo_self", "ply", "phase", "clk_self", "tc_base", "tc_inc", "maia_p1", "maia_entropy", "keep_v2"])
    for c in ("split", "shard"):
        r[c] = r[c].astype(str)
    d = r[(r["split"] == "style_query") & r["keep_v2"] & (r["elo_self"] >= 2800)]
    for s in range(3):
        for tag, f in (("none", f"twinA_s{s}"), ("n100", f"lc0fC_n100_s{s}"), ("n800", f"lc0fC_n800_s{s}"), ("n3200", f"lc0fC_n3200_s{s}")):
            p = pd.read_parquet(f"{C}/perrow/{f}.parquet", columns=KEY + ["nll"])
            p["split"] = p["split"].astype(str); p["shard"] = p["shard"].astype(str)
            d = d.merge(p.rename(columns={"nll": f"nll_{tag}_s{s}"}), on=KEY, how="inner")
    return d.reset_index(drop=True)


SMOKE = os.environ.get("SA_SMOKE") == "1"  # pipeline test: 10% of players, light trees, one seed
OUT_JSON = os.environ.get("SA_OUT_JSON", f"{C}/analysis/search_alloc.json")

if __name__ == "__main__":
    d = load_rows()
    if SMOKE:
        keep = set(np.random.RandomState(1).permutation(d["player"].unique())[: d["player"].nunique() // 10])
        d = d[d["player"].isin(keep)].reset_index(drop=True)
    cst = json.load(open(f"{C}/analysis/search_alloc_cost.json"))
    rel = {int(k): v["rel_cost"] for k, v in cst["cost"].items()}  # keys "1".."16"
    out = {"rows": int(len(d)), "players": int(d["player"].nunique()), "cost_source": cst}
    out["binary"] = run_setting("binary", d, ["none", "16"], np.array([0.0, 1.0]),
                                lambda s: [f"nll_none_s{s}", f"nll_16_s{s}"], lambda s: [f"kl16_s{s}"])
    ks = (1, 2, 4, 8, 16)
    out["ladder"] = run_setting("ladder", d, ["none"] + [str(k) for k in ks], np.array([0.0] + [rel[k] for k in ks]),
                                lambda s: [f"nll_none_s{s}"] + [f"nll_{k}_s{s}" for k in ks],
                                lambda s: [f"kl{k}_s{s}" for k in ks])
    hi = d[d["elo"] >= 2800].reset_index(drop=True)
    out["ladder_2800"] = run_setting("ladder_2800", hi, ["none"] + [str(k) for k in ks], np.array([0.0] + [rel[k] for k in ks]),
                                     lambda s: [f"nll_none_s{s}"] + [f"nll_{k}_s{s}" for k in ks],
                                     lambda s: [f"kl{k}_s{s}" for k in ks])
    out["ladder_2800"]["rows"] = int(len(hi)); out["ladder_2800"]["players"] = int(hi["player"].nunique())
    l = lc0_rows()
    if SMOKE:
        l = l[l["player"].isin(set(np.random.RandomState(1).permutation(l["player"].unique())[:40]))].reset_index(drop=True)
    lcp = f"{C}/analysis/search_alloc_lc0_cost.json"
    lc = json.load(open(lcp)) if os.path.exists(lcp) else {"n": 0, "cost": {b: {"rel_cost": int(b) / 800, "rel_cost_ci95": [0, 0]} for b in ("100", "800", "3200", "12800")}, "placeholder": True}
    lrel = [lc["cost"][b]["rel_cost"] for b in ("100", "800", "3200")]
    out["lc0_cost_source"] = lc
    out["lc0"] = run_setting("lc0", l, ["none", "n100", "n800", "n3200"], np.array([0.0] + lrel),
                             lambda s: [f"nll_{t}_s{s}" for t in ("none", "n100", "n800", "n3200")], None, cand=False)
    out["lc0"]["rows"] = int(len(l)); out["lc0"]["players"] = int(l["player"].nunique())
    out["lc0"]["note"] = "none = the engine-free model trained on the same data (A); Lc0 = the Lc0-trained model (C); cost = measured time relative to 800 nodes"
    json.dump(out, open(OUT_JSON, "w"), indent=1)
    print(json.dumps({k: out[k]["summary"] for k in ("binary", "ladder", "ladder_2800", "lc0")}, indent=1))
