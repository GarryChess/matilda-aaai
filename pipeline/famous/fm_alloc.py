"""Famous-players appendix: what the pre-search allocation policy of the search-allocation probe
(camera/search_alloc_fit.py, boosted trees) would do on each champion decision -- for the private
per-decision log only (where search would and would not be spent).

Training (same as the probe): on every main-benchmark evaluation decision (the probe's row tables on
the cluster: camera/analysis/search_alloc_rows.parquet + runs/sa14_sq_*/rows.parquet, with ply,
phase and clock from camera/benchmark/rows.parquet), one HistGradientBoostingRegressor per option
k in {1, 2, 4, 8, 16} predicts the NLL gain of searching the prior's top-k candidates over no search
(target = mean over the three seeds of nll_none - nll_k), from the strictly pre-search features of
search_alloc_fit.features(cand=True). Choices: (a) binary -- search all 16 when the predicted gain
exceeds the benchmark median (half the positions searched); (b) ladder -- argmax over options of
predicted gain - lambda * measured cost (analysis/search_alloc_cost.json), lambda set so the mean
cost on the benchmark is half a full search.

Champion decisions: the same features from the logs (famous/log/fm_W_s0) and the Maia-3 23M caches;
these games have no clocks, so the clock feature is 0 with the missing-clock flag set -- outside the
benchmark's range (recorded in the schema doc).

Output (private): famous/log/fm_alloc/alloc.parquet keyed by (player, game_key, ply): pred_gain_k1..16,
choice_binary (0/16), choice_ladder (0/1/2/4/8/16).

  ../env/venv/bin/python famous/fm_alloc.py      (from code/ on the cluster)
"""
from __future__ import annotations

import glob, json, os, sys
from pathlib import Path

import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

R = Path(os.environ["RUN_ROOT"])
CAM = R / "camera"
OUT = R / "famous" / "log" / "fm_alloc"; OUT.mkdir(parents=True, exist_ok=True)
KEY = ["split", "shard", "row"]
OPTS = [1, 2, 4, 8, 16]


def features(d):  # = camera/search_alloc_fit.features(d, cand=True)
    f = {"elo": d["elo"] / 1000, "ply": d["ply"] / 40, "tcb": np.log1p(d["tc_base"]) / 7, "tci": np.log1p(d["tc_inc"]),
         "clk": np.log1p(d["clk_self"].clip(lower=0).fillna(0)) / 7, "clk_na": d["clk_self"].isna().astype(float)}
    for ph in (0, 1, 2):
        f[f"ph{ph}"] = (d["phase"] == ph).astype(float)
    for j in range(16):
        f[f"pc{j + 1}"] = d[f"pc{j + 1}"]
    f.update(ent=d["prior_entropy"], marg=d["prior_margin"], nleg=d["n_legal"] / 40, ncand=d["n_cand"] / 16)
    return np.column_stack([np.asarray(v, np.float64) for v in f.values()])


def train():
    parts = [pd.read_parquet(CAM / "analysis" / "search_alloc_rows.parquet")]
    parts += [pd.read_parquet(f) for f in sorted(glob.glob(str(R / "runs/sa14_sq_*/rows.parquet")))]
    for x in parts:
        for c in ("split", "shard"):
            x[c] = x[c].astype(str)
    d = pd.concat(parts, ignore_index=True)
    r = pd.read_parquet(CAM / "benchmark" / "rows.parquet", columns=KEY + ["ply", "phase", "clk_self"])
    r["split"] = r["split"].astype(str); r["shard"] = r["shard"].astype(str)
    d = d.merge(r, on=KEY, how="left")
    X = features(d)
    models, preds = {}, {}
    for k in OPTS:
        y = np.mean([d[f"nll_none_s{s}"] - d[f"nll_{k}_s{s}"] for s in range(3)], 0)
        models[k] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                                                  l2_regularization=1.0, random_state=0).fit(X, y)
        preds[k] = models[k].predict(X)
    cost = json.load(open(CAM / "analysis" / "search_alloc_cost.json"))["cost"]
    c = np.array([0.0] + [cost[str(k)]["rel_cost"] if str(k) in cost else 1.0 for k in OPTS])
    P = np.column_stack([np.zeros(len(X))] + [preds[k] for k in OPTS])
    lo, hi = 0.0, 1.0
    for _ in range(60):  # lambda giving mean cost 0.5 on the benchmark
        lam = (lo + hi) / 2
        mc = c[np.argmax(P - lam * c[None, :], 1)].mean()
        lo, hi = (lam, hi) if mc > 0.5 else (lo, lam)
    thr = float(np.median(preds[16]))
    print(f"trained on {len(X):,} decisions; lambda {lam:.4g}; binary threshold {thr:.4g}", flush=True)
    return models, c, lam, thr


def champion_features():
    W = pd.concat([pd.read_parquet(f, columns=["player", "game_key", "ply", "dir", "prior_p", "cand_valid", "prior_entropy"])
                   for f in glob.glob(str(R / "famous/log/fm_W_s0/fm_*_0/part_*.parquet"))], ignore_index=True)
    pos = pd.concat([pd.read_parquet(p, columns=["champion", "game_key", "ply", "elo_self", "tc_base", "tc_inc"])
                     .assign(dir=Path(p).parent.name, stem=Path(p).stem) for p in glob.glob(str(R / "code/data/positions/fm_*_0/positions_*.parquet"))])
    pos = pos.rename(columns={"champion": "player"})
    nleg, phase = [], []
    for p in glob.glob(str(R / "code/data/movehead_cache/fm_*_0/*.npz")):
        z = np.load(p); d = Path(p).parent.name; stem = Path(p).stem.split("__")[-1]
        meta = pd.read_parquet(R / f"code/data/positions/{d}/{stem}.parquet", columns=["champion", "game_key", "ply"])
        meta["n_legal"] = z["legal_mask"].astype(bool).sum(1); meta["phase"] = z["phase"]
        nleg.append(meta)
    extra = pd.concat(nleg).rename(columns={"champion": "player"})
    d = W.merge(pos.drop(columns=["dir", "stem"]), on=["player", "game_key", "ply"]).merge(extra, on=["player", "game_key", "ply"])
    pp = np.stack(d.prior_p.values) * np.stack(d.cand_valid.values)
    pc = -np.sort(-(pp / np.maximum(pp.sum(1, keepdims=True), 1e-12)), 1)
    for j in range(16):
        d[f"pc{j + 1}"] = pc[:, j]
    srt = -np.sort(-np.stack(d.prior_p.values), 1)
    d["prior_margin"] = srt[:, 0] - srt[:, 1]
    d["n_cand"] = np.stack(d.cand_valid.values).sum(1)
    d["elo"] = d["elo_self"]; d["clk_self"] = np.nan
    return d


def main():
    models, c, lam, thr = train()
    d = champion_features()
    X = features(d)
    out = d[["player", "game_key", "ply"]].copy()
    P = [np.zeros(len(X))]
    for k in OPTS:
        out[f"pred_gain_k{k}"] = models[k].predict(X).astype(np.float32); P.append(out[f"pred_gain_k{k}"].values)
    P = np.column_stack(P)
    out["choice_ladder"] = np.array([0] + OPTS)[np.argmax(P - lam * c[None, :], 1)]
    out["choice_binary"] = np.where(out["pred_gain_k16"] > thr, 16, 0)
    out.to_parquet(OUT / "alloc.parquet", index=False)
    json.dump({"lambda": lam, "binary_threshold": thr, "rows": int(len(out)),
               "share_searched_binary": float((out.choice_binary > 0).mean()),
               "ladder_counts": out.choice_ladder.value_counts().to_dict()}, open(OUT / "alloc_meta.json", "w"), indent=1)
    print("done", len(out), flush=True)


if __name__ == "__main__":
    main()
