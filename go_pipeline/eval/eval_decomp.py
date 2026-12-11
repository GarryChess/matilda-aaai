"""Decompose the pro engine marginal into its mechanism slices.

Partitions the eval rows by (played move == search top-1?) x (prior's top
choice refuted?), where refuted means the prior's top candidate loses at
least T points of score lead against the search-best candidate. For each
slice: the engine marginal (with-search gain minus no-search gain, % NLL vs
the prior) and its share of the total NLL reduction. Also reports how often
the mover avoided the prior's refuted top choice.

Needs the per-row eval (eval_rerank.py), the featurized eval shards (for the
prior's top choice), and the per-candidate annotation.

  python eval/eval_decomp.py --cache data/rerank_pro          # AI-era pros
  python eval/eval_decomp.py --cache data/rerank_pro_pre      # pre-AI pros

Writes <cache>/eval/decomp.json (consumed by tools/make_paper_tables.py and
pipeline/tools/verify_paper_numbers.py).
"""
from __future__ import annotations
import argparse, glob, json, os

import numpy as np
import pandas as pd

THRESHOLDS = (0.5, 1.0, 2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/rerank_pro")
    ap.add_argument("--feat", default=None, help="featurized eval dir (default derived from --cache)")
    ap.add_argument("--ann", default=None, help="annotation parquet (default derived from --cache)")
    ap.add_argument("--band", default=None, help="restrict perrow to one band (KGS: claim/mid; needs --feat/--ann)")
    ap.add_argument("--out", default=None, help="output json (default <cache>/eval/decomp.json)")
    args = ap.parse_args()

    tag = os.path.basename(args.cache.rstrip("/")).replace("rerank_pro", "")  # "" or "_pre"
    feat_dir = args.feat or f"data/feat_pro{tag}/pro_eval"
    ann_path = args.ann or f"data/annotate_pro{tag}/annotation_pro.parquet"

    perrow = pd.read_parquet(f"{args.cache}/eval/perrow.parquet")
    if args.band:
        perrow = perrow[perrow["band"] == args.band].reset_index(drop=True)
    ann = pd.read_parquet(ann_path, columns=["game_id", "ply", "cand_vocab", "lead_loss"])
    ann["game_id"] = ann["game_id"].astype(str)

    feats = []
    for f in sorted(glob.glob(f"{feat_dir}/positions_*.npz")):
        z = np.load(f)
        feats.append(pd.DataFrame({
            "game_id": z["game_id"].astype(str), "ply": z["ply"].astype(np.int64),
            "target": z["target"].astype(np.int64),
            "prior_top1": z["policy"].astype(np.float32).argmax(1).astype(np.int64)}))
    feat = pd.concat(feats, ignore_index=True).drop_duplicates(["game_id", "ply", "target"])

    df = perrow.copy()
    df["ply"] = df["ply"].astype(np.int64)
    df = df.merge(feat, on=["game_id", "ply", "target"], how="left", validate="1:1")
    assert df["prior_top1"].notna().all(), "featurized-eval join failed"

    a1 = ann.rename(columns={"cand_vocab": "prior_top1", "lead_loss": "p1_lead_loss"})
    df = df.merge(a1, on=["game_id", "ply", "prior_top1"], how="left")
    df = df[df["search_covered"] & df["played_is_cand"] & df["p1_lead_loss"].notna()].copy()
    df["agree"] = df["played_search_top1"].astype(bool)
    df["played_prior_top1"] = df["target"] == df["prior_top1"]

    def gain(sl, col):
        return float(100 * (sl["nll_prior"].mean() - sl[col].mean()) / sl["nll_prior"].mean())

    out = {"_provenance": {"cache": args.cache, "ann": ann_path, "band": args.band, "thresholds": list(THRESHOLDS)},
           "n_analyzed": int(len(df)),
           "overall_marginal": round(gain(df, "nll_eng") - gain(df, "nll_noeng"), 3)}
    total_red = (df["nll_noeng"] - df["nll_eng"]).sum()
    for T in THRESHOLDS:
        ref = df["p1_lead_loss"] >= T
        res = {"frac_refuted": round(float(ref.mean()), 3),
               "avoid_rate_when_refuted": round(float((~df["played_prior_top1"])[ref].mean()), 3),
               "avoid_rate_when_not": round(float((~df["played_prior_top1"])[~ref].mean()), 3)}
        for name, mk in [("agree_refuted", df["agree"] & ref), ("agree_clean", df["agree"] & ~ref),
                         ("deviate_refuted", ~df["agree"] & ref), ("deviate_clean", ~df["agree"] & ~ref)]:
            sl = df[mk]
            if len(sl) < 50:
                res[name] = {"n": int(len(sl))}
                continue
            res[name] = {"n": int(len(sl)),
                         "marginal_pct": round(gain(sl, "nll_eng") - gain(sl, "nll_noeng"), 3),
                         "share_of_total_reduction": round(float((sl["nll_noeng"] - sl["nll_eng"]).sum() / total_red), 3)}
        out[f"lead_loss>={T}"] = res

    dst = args.out or f"{args.cache}/eval/decomp.json"
    json.dump(out, open(dst, "w"), indent=1)
    print(json.dumps(out, indent=1))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
