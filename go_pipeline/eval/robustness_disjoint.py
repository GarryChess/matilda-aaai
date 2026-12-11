"""Game-disjoint robustness check. The train/eval split is per (player, game),
so a game can appear in train via one player's moves and in eval via the
opponent's -- near-identical board positions across the split. This re-scores
the headline metrics on ONLY the eval rows whose game never appears in train
(the leakage-free subset) and reports them next to the full-eval numbers.

The seed-paired engine marginal is already leakage-immune by construction (both
twins see identical train data), so the expectation is: marginal ~unchanged,
absolute vs-prior gains possibly smaller. This check makes that measurable.

  python eval/robustness_disjoint.py --cache data/rerank_pro
Writes <cache>/eval/robustness_disjoint.json (+ prints a table).
"""
from __future__ import annotations
import argparse, glob, json, sys
import numpy as np, pandas as pd

sys.path.insert(0, "eval")
from compute_metrics import rel_nll_ci, marginal_ci, SEED


def train_game_ids(cache, band_names):
    gids = set()
    for nm in band_names:
        for f in sorted(glob.glob(f"{cache}/{nm}_train/*.npz")):
            gids.update(np.load(f, allow_pickle=True)["game_id"].astype(str).tolist())
    return gids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/rerank")
    args = ap.parse_args()
    man = json.load(open(f"{args.cache}/manifest.json"))
    band_names = [b[1] for b in man["bands"]]
    df = pd.read_parquet(f"{args.cache}/eval/perrow.parquet")
    tg = train_game_ids(args.cache, band_names)
    df["disjoint"] = ~df.game_id.astype(str).isin(tg)

    out = {}
    for band in band_names:
        out[band] = {}
        for label, sub in [("all", df[df.band == band]),
                           ("game_disjoint", df[(df.band == band) & df.disjoint])]:
            eng = rel_nll_ci(sub, "prior", "eng", np.random.default_rng(SEED))
            noeng = rel_nll_ci(sub, "prior", "noeng", np.random.default_rng(SEED))
            mc = marginal_ci(sub, np.random.default_rng(SEED))
            out[band][label] = {"n": int(len(sub)),
                                "eng_vs_prior": eng["pct"], "eng_ci": eng["ci95"],
                                "noeng_vs_prior": noeng["pct"],
                                "marginal": mc["pct"], "marginal_ci": mc["ci95"]}
            print(f"[{band}][{label:13s}] n={len(sub):>6,}  eng=+{eng['pct']:.2f}% "
                  f"noeng=+{noeng['pct']:.2f}%  marginal={mc['pct']:+.3f}% ci{mc['ci95']}", flush=True)
    json.dump(out, open(f"{args.cache}/eval/robustness_disjoint.json", "w"), indent=2)
    print(f"-> {args.cache}/eval/robustness_disjoint.json", flush=True)


if __name__ == "__main__":
    main()
