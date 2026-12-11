"""Summarize the history-aware-prior Go rebuild for one era into
<cache>/eval/summary.json: prior / no-search / with-search / KataGo human-blend
NLL and top-1, gains vs the prior with player-clustered bootstrap CIs
(compute_metrics: 2000 reps, seed 23), the search marginal per seed (seed 0 =
the paper's seed; seeds 1, 2 in <cache>/seeds/seed<N>), and the old
(history-free) run on the same rows for reference.

  python eval/hist_summary.py --cache data/rerank_pro_hist --old data/rerank_pro
Run from go_pipeline/.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, "eval")
from compute_metrics import rel_nll_ci, marginal_ci, top1_ci, REPS, SEED


def R(x, n=4):
    return round(float(x), n)


def heads_block(df, rng_seed=SEED):
    out = {"n_rows": int(len(df))}
    for h in ("prior", "noeng", "eng", "generic", "personal"):
        out[h] = {"nll": R(df[f"nll_{h}"].mean()), "top1": top1_ci(df, h, np.random.default_rng(rng_seed))}
    for h in ("noeng", "eng", "personal"):
        out[f"{h}_vs_prior"] = rel_nll_ci(df, "prior", h, np.random.default_rng(rng_seed))
    out["search_marginal"] = marginal_ci(df, np.random.default_rng(rng_seed))
    out["identity_personal_vs_generic"] = rel_nll_ci(df, "generic", "personal", np.random.default_rng(rng_seed))
    out["top1_pp"] = {h: R(100 * (df[f"top1_{h}"].mean() - df.top1_prior.mean()), 3) for h in ("noeng", "eng")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--band", default=None, help="restrict every perrow (new, seeds, old) to one band (KGS)")
    ap.add_argument("--out", default=None, help="output json (default <cache>/eval/summary.json)")
    args = ap.parse_args()
    E = f"{args.cache}/eval"

    def rd(path):
        d = pd.read_parquet(path)
        return d[d.band == args.band].reset_index(drop=True) if args.band else d
    df = rd(f"{E}/perrow.parquet")
    res = {"cache": args.cache, "band": args.band, "prior": "humanv0, rank_<clip(rank-30,1,9)>d profile, pre-root history ON "
                                         "(ignorePreRootHistory=false), 1 root symmetry, nnRandomize=false",
           "bootstrap": {"reps": REPS, "seed": SEED, "cluster": "player"}}
    res["seed0"] = heads_block(df)
    # seeds
    per_seed = {0: res["seed0"]}
    for s in (1, 2):
        p = f"{args.cache}/seeds/seed{s}/eval/perrow.parquet"
        if os.path.exists(p):
            d = rd(p)
            assert (d.game_id.values == df.game_id.values).all() and (d.ply.values == df.ply.values).all()
            per_seed[s] = heads_block(d)
    res["seeds"] = {str(s): {"eng_vs_prior": b["eng_vs_prior"]["pct"], "noeng_vs_prior": b["noeng_vs_prior"]["pct"],
                             "marginal": b["search_marginal"]["pct"], "marginal_ci": b["search_marginal"]["ci95"],
                             "nll_eng": b["eng"]["nll"], "nll_noeng": b["noeng"]["nll"],
                             "top1_eng": b["eng"]["top1"]["acc"], "top1_noeng": b["noeng"]["top1"]["acc"]}
                    for s, b in per_seed.items()}
    m = np.array([v["marginal"] for v in res["seeds"].values()])
    res["seeds_marginal_mean_sd"] = [R(m.mean(), 3), R(m.std(ddof=1), 3) if len(m) > 1 else None]
    # blend (KataGo coupled human search, history ON) on the same eval rows
    hbp = f"{E}/human_blend.json"
    if os.path.exists(hbp):
        hb = json.load(open(hbp)).get("katago_default")
        if hb:
            res["human_blend_katago_default"] = {
                "n_rows": hb["n_rows"], "n_rows_full_eval": hb["n_rows_full_eval"],
                "heads": {k: {"nll": v["nll"], "top1": v["top1"]} for k, v in hb["heads"].items()},
                "anchor_check_vs_new_prior": hb["anchor_check"],
                "diffs": {k: hb["diffs"][k] for k in ("hb_visits_vs_prior", "hb_psv_vs_prior", "eng_vs_hb_visits",
                                                       "eng_vs_hb_psv", "noeng_vs_hb_visits", "eng_vs_hb_prior",
                                                       "hb_visits_vs_hb_prior", "hb_prior_vs_prior")
                          if k in hb["diffs"]},
                "note": "diff `X_vs_Y` = % NLL reduction of X relative to Y (positive = X better); "
                        "top1_diff_pp = top1(X) - top1(Y). hb_prior is the human net inside the blend "
                        "(2 root symmetries, history on); prior is this run's 1-symmetry prior."}
    # old (history-free) run on the same rows
    old = rd(f"{args.old}/eval/perrow.parquet")
    key = ["game_id", "ply", "target"]
    mm = df[key].merge(old, on=key, how="left", validate="1:1")
    res["same_rows_as_old"] = bool(mm.nll_prior.notna().all() and len(old) == len(df))
    ob = heads_block(old)
    res["old_history_free"] = {"cache": args.old, "prior_nll": ob["prior"]["nll"], "prior_top1": ob["prior"]["top1"]["acc"],
                               "eng_nll": ob["eng"]["nll"], "noeng_nll": ob["noeng"]["nll"],
                               "eng_vs_prior": ob["eng_vs_prior"]["pct"], "marginal": ob["search_marginal"]["pct"],
                               "marginal_ci": ob["search_marginal"]["ci95"],
                               "noeng_vs_prior": ob["noeng_vs_prior"]["pct"],
                               "personal_vs_prior": ob["personal_vs_prior"]["pct"],
                               "identity_personal_vs_generic": ob["identity_personal_vs_generic"]}
    # new prior vs old prior / old with-search, same rows
    d2 = df[key + ["nll_prior", "nll_eng", "pid"]].merge(
        old[key + ["nll_prior", "nll_eng"]].rename(columns={"nll_prior": "nll_oldprior", "nll_eng": "nll_oldeng"}), on=key)
    res["new_prior_vs_old_prior"] = rel_nll_ci(d2, "oldprior", "prior", np.random.default_rng(SEED))
    res["new_prior_vs_old_with_search"] = rel_nll_ci(d2, "oldeng", "prior", np.random.default_rng(SEED))
    res["new_with_search_vs_old_with_search"] = rel_nll_ci(d2, "oldeng", "eng", np.random.default_rng(SEED))
    for f in ("decomp.json", "robustness_disjoint.json"):
        if os.path.exists(f"{E}/{f}"):
            res[f.replace(".json", "")] = json.load(open(f"{E}/{f}"))
    dst = args.out or f"{E}/summary.json"
    json.dump(res, open(dst, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("seeds", "seeds_marginal_mean_sd", "old_history_free",
                                          "new_prior_vs_old_prior", "new_with_search_vs_old_with_search")}, indent=1))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
