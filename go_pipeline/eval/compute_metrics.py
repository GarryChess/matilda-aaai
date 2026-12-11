"""Compute the paper metrics from the per-row eval parquet, with player-clustered
bootstrap CIs (rliable-style: resample the cluster = player, 2000 reps, seed 23,
[2.5, 97.5]). Emits both parquet tables (a metrics superset) and a compact
metrics.json the figure scripts read.

  python eval/compute_metrics.py
Writes data/rerank/eval/{bands,per_rank,engine_marginal,rank_conditioning,
engine_split,ply_curves}.parquet and metrics.json
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np, pandas as pd
REPS, SEED = 2000, 23


def clusters(df):
    """Cluster id per row: player if seen (pid>0) else the game (so unseen players
    are not lumped into one giant pid=0 cluster)."""
    return np.where(df["pid"].values > 0, "p" + df["pid"].astype(str), "g" + df["game_id"].astype(str))


def rel_nll_ci(df, ref, col, rng):
    """Row-weighted % NLL reduction of col vs ref (ratio of cluster sums) + 95% CI."""
    cl = clusters(df)
    g = pd.DataFrame({"cl": cl, "r": df[f"nll_{ref}"].values, "c": df[f"nll_{col}"].values}) \
        .groupby("cl").agg(r=("r", "sum"), c=("c", "sum"))
    r, c = g.r.values, g.c.values
    point = 100 * (r.sum() - c.sum()) / r.sum()
    idx = rng.integers(0, len(g), size=(REPS, len(g)))
    boots = 100 * (r[idx].sum(1) - c[idx].sum(1)) / r[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(pct=round(float(point), 3), ci95=[round(float(lo), 3), round(float(hi), 3)],
                n=int(len(df)), n_clusters=int(len(g)))


def marginal_ci(df, rng):
    """Engine marginal: (eng vs prior) - (noeng vs prior) = 100*(Snoeng - Seng)/Sprior, cluster-bootstrapped."""
    cl = clusters(df)
    g = pd.DataFrame({"cl": cl, "p": df["nll_prior"].values, "e": df["nll_eng"].values,
                      "a": df["nll_noeng"].values}).groupby("cl").agg(p=("p", "sum"), e=("e", "sum"), a=("a", "sum"))
    p, e, a = g.p.values, g.e.values, g.a.values
    point = 100 * (a.sum() - e.sum()) / p.sum()
    idx = rng.integers(0, len(g), size=(REPS, len(g)))
    boots = 100 * (a[idx].sum(1) - e[idx].sum(1)) / p[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(pct=round(float(point), 3), ci95=[round(float(lo), 3), round(float(hi), 3)], n=int(len(df)))


def top1_ci(df, col, rng):
    cl = clusters(df)
    g = pd.DataFrame({"cl": cl, "s": df[f"top1_{col}"].values, "n": 1}).groupby("cl").agg(s=("s", "sum"), n=("n", "sum"))
    s, nn = g.s.values, g.n.values
    point = s.sum() / nn.sum()
    idx = rng.integers(0, len(g), size=(REPS, len(g)))
    boots = s[idx].sum(1) / nn[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(acc=round(float(point), 4), ci95=[round(float(lo), 4), round(float(hi), 4)])


HEADS = ["prior", "noeng", "eng", "generic", "personal"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/rerank")
    args = ap.parse_args()
    OUT = f"{args.cache}/eval"
    df = pd.read_parquet(f"{OUT}/perrow.parquet")
    band_names = [b for b in ["claim", "mid", "pro"] if b in set(df.band)] or sorted(df.band.unique())
    print(f"loaded {len(df):,} rows, seen-player frac={df.seen_player.mean():.3f}", flush=True)
    metrics = {"_provenance": {"reps": REPS, "seed": SEED, "n_rows": int(len(df)),
                               "seen_player_frac": round(float(df.seen_player.mean()), 4)}}

    # 1. headline bands: each head's NLL / top1 / rel-nll% vs prior
    band_rows = []
    metrics["bands"] = {}
    for band in band_names:
        sub = df[df.band == band]
        metrics["bands"][band] = {"n": int(len(sub)), "prior_nll": round(float(sub.nll_prior.mean()), 4),
                                  "top1_prior": round(float(sub.top1_prior.mean()), 4)}
        for head in HEADS:
            rng = np.random.default_rng(SEED)
            relci = rel_nll_ci(sub, "prior", head, rng) if head != "prior" else {"pct": 0.0, "ci95": [0, 0]}
            t1 = top1_ci(sub, head, np.random.default_rng(SEED))
            metrics["bands"][band][f"{head}_vs_prior_pct"] = relci["pct"]
            metrics["bands"][band][f"{head}_vs_prior_ci"] = relci["ci95"]
            metrics["bands"][band][f"top1_{head}"] = t1["acc"]
            band_rows.append({"band": band, "head": head, "n": len(sub),
                              "nll": round(float(sub[f"nll_{head}"].mean()), 5),
                              "rel_nll_pct": relci["pct"], "rel_nll_lo": relci["ci95"][0], "rel_nll_hi": relci["ci95"][1],
                              "top1": t1["acc"], "top1_lo": t1["ci95"][0], "top1_hi": t1["ci95"][1]})
    pd.DataFrame(band_rows).to_parquet(f"{OUT}/bands.parquet", index=False)

    # 2. finer per-rank (35..39) breakdown
    rank_rows = []
    for rk in sorted(df["rank"].unique()):
        sub = df[df["rank"] == rk]
        for head in HEADS:
            if head == "prior":
                continue
            relci = rel_nll_ci(sub, "prior", head, np.random.default_rng(SEED))
            rank_rows.append({"rank": int(rk), "dan": int(rk) - 30, "head": head, "n": len(sub),
                              "rel_nll_pct": relci["pct"], "rel_nll_lo": relci["ci95"][0], "rel_nll_hi": relci["ci95"][1],
                              "top1": round(float(sub[f"top1_{head}"].mean()), 4)})
    pd.DataFrame(rank_rows).to_parquet(f"{OUT}/per_rank.parquet", index=False)

    # 3. engine marginal (B - A) per band
    metrics["engine_marginal"] = {}
    em_rows = []
    for band in band_names:
        sub = df[df.band == band]
        mc = marginal_ci(sub, np.random.default_rng(SEED))
        eng = rel_nll_ci(sub, "prior", "eng", np.random.default_rng(SEED))
        noeng = rel_nll_ci(sub, "prior", "noeng", np.random.default_rng(SEED))
        metrics["engine_marginal"][band] = {"eng_vs_prior": eng["pct"], "noeng_vs_prior": noeng["pct"],
                                             "marginal": mc["pct"], "marginal_ci": mc["ci95"]}
        em_rows.append({"band": band, "eng_vs_prior": eng["pct"], "noeng_vs_prior": noeng["pct"],
                        "marginal": mc["pct"], "marginal_lo": mc["ci95"][0], "marginal_hi": mc["ci95"][1], "n": len(sub)})
    pd.DataFrame(em_rows).to_parquet(f"{OUT}/engine_marginal.parquet", index=False)

    # 4. rank-conditioning / preservation: gain by the played move's rank in the PRIOR
    rp = df["rank_prior"].values
    df["prior_bucket"] = pd.Categorical(
        np.select([rp == 1, rp == 2, rp <= 5, rp <= 16, rp <= 24],
                  ["1", "2", "3-5", "6-16", "17-24"], "outside"),
        categories=["1", "2", "3-5", "6-16", "17-24", "outside"], ordered=True)
    rc_rows = []
    metrics["rank_conditioning"] = {}
    for band in band_names:
        metrics["rank_conditioning"][band] = {}
        for buck in ["1", "2", "3-5", "6-16", "17-24", "outside"]:
            sub = df[(df.band == band) & (df.prior_bucket == buck)]
            if len(sub) < 50:
                continue
            eng = rel_nll_ci(sub, "prior", "eng", np.random.default_rng(SEED))
            per = rel_nll_ci(sub, "prior", "personal", np.random.default_rng(SEED))
            metrics["rank_conditioning"][band][buck] = {"eng": eng["pct"], "eng_ci": eng["ci95"],
                                                        "personal": per["pct"], "n": len(sub)}
            rc_rows.append({"band": band, "prior_bucket": buck, "n": len(sub),
                            "eng_vs_prior": eng["pct"], "eng_lo": eng["ci95"][0], "eng_hi": eng["ci95"][1],
                            "personal_vs_prior": per["pct"]})
    pd.DataFrame(rc_rows).to_parquet(f"{OUT}/rank_conditioning.parquet", index=False)

    # 5. engine split: gain where played == search top1 vs not (2b)
    es_rows = []
    metrics["engine_split"] = {}
    for band in band_names:
        metrics["engine_split"][band] = {}
        for label, mask in [("engine_move", df.played_search_top1), ("non_engine", df.search_covered & ~df.played_search_top1)]:
            sub = df[(df.band == band) & mask]
            if len(sub) < 50:
                continue
            eng = rel_nll_ci(sub, "prior", "eng", np.random.default_rng(SEED))
            metrics["engine_split"][band][label] = {"eng": eng["pct"], "eng_ci": eng["ci95"], "n": len(sub)}
            es_rows.append({"band": band, "split": label, "n": len(sub),
                            "eng_vs_prior": eng["pct"], "eng_lo": eng["ci95"][0], "eng_hi": eng["ci95"][1]})
    pd.DataFrame(es_rows).to_parquet(f"{OUT}/engine_split.parquet", index=False)

    # 6. per-ply curves
    df["ply_bucket"] = pd.cut(df.ply, [0, 20, 40, 60, 100, 400], labels=["0-20", "20-40", "40-60", "60-100", "100+"])
    pc_rows = []
    metrics["ply_curves"] = {}
    for band in band_names:
        metrics["ply_curves"][band] = {}
        for pb in ["0-20", "20-40", "40-60", "60-100", "100+"]:
            sub = df[(df.band == band) & (df.ply_bucket == pb)]
            if len(sub) < 50:
                continue
            eng = rel_nll_ci(sub, "prior", "eng", np.random.default_rng(SEED))
            per = rel_nll_ci(sub, "prior", "personal", np.random.default_rng(SEED))
            metrics["ply_curves"][band][pb] = {"eng": eng["pct"], "eng_ci": eng["ci95"],
                                               "personal": per["pct"], "n": len(sub)}
            pc_rows.append({"band": band, "ply_bucket": pb, "n": len(sub),
                            "eng_vs_prior": eng["pct"], "eng_lo": eng["ci95"][0], "eng_hi": eng["ci95"][1],
                            "personal_vs_prior": per["pct"]})
    pd.DataFrame(pc_rows).to_parquet(f"{OUT}/ply_curves.parquet", index=False)

    json.dump(metrics, open(f"{OUT}/metrics.json", "w"), indent=2)
    print(f"METRICS DONE -> {OUT}/metrics.json + 6 parquet tables", flush=True)


if __name__ == "__main__":
    main()
