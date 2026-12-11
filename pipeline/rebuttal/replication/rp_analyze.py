"""Replication (rp_) step 6: every number of the prospective replication, computed on the cluster from the
per-row scores, with make_numbers.py's conventions (gain = 100*(NLL_ref - NLL)/NLL_ref on matched
rows; per-row NLL averaged over the 3 seeds; 95% player bootstrap, 2,000 reps, seed 23; blitz =
tc_base + 40*tc_inc < 480; bands by the mover's rating).

Split: RP_SPLIT=rp_query (all six months; the paper's numbers) or rp_early (July + September,
an early read; its JSON is marked "partial": true and is never cited by the paper).
Inputs : ../runs/<split>_{W,N}_s{0,1,2}/eval_base_3k_<split>_<split>_sidecar_v8.npz   (rp_runs_<split>.txt)
         data/positions/<split>/positions_NNNN.parquet, data/positions/<split>_manifest.json
         data/movehead_cache/<split>_masks/_meta.json, data/rebuttal/lichess_users_rp_<date>.json
Outputs: data/camera/analysis/replication.json (rp_query) | replication_early.json (rp_early)
         (small; pulled to the laptop; make_numbers.py sec_replication reads replication.json only)
         ../camera/perrow/<split>_rows.parquet     (per-row, stays on the cluster; ships in the release)

  ../env/venv/bin/python rebuttal/replication/rp_analyze.py
"""
from __future__ import annotations

import glob, json, os

import numpy as np, pandas as pd

REPS, SEED = 2000, 23
BANDS = [("2500-2800", 2500, 2800), ("2800-2900", 2800, 2900), ("2900-3000", 2900, 3000),
         ("2800+", 2800, 9999), ("3000+", 3000, 9999), ("2500+", 2500, 9999)]
R = os.environ.get("RUN_ROOT", ".") + "/runs"
SPLIT = os.environ.get("RP_SPLIT", "rp_query")  # rp_query = all six months (paper); rp_early = early read
F = f"eval_base_3k_{SPLIT}_{SPLIT}_sidecar_v8.npz"
OUTJ = "data/camera/analysis/" + ("replication.json" if SPLIT == "rp_query" else f"replication_{SPLIT.split('_')[-1]}.json")


def boot_gain(pid, a, b):
    codes, uniq = pd.factorize(pid)
    A = np.bincount(codes, weights=a); B = np.bincount(codes, weights=b)
    rng = np.random.default_rng(SEED)
    W = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=REPS)
    g = 100 * (W @ A - W @ B) / (W @ A)
    return float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))


def gain(d, ref, col):
    if len(d) < 200:
        return None
    a, b = d[ref].values.astype(float), d[col].values.astype(float)
    lo, hi = boot_gain(d["player"].values, a, b)
    return {"gain": round(float(100 * (a.sum() - b.sum()) / a.sum()), 3), "n": int(len(d)),
            "players": int(d["player"].nunique()), "nll_ref": round(float(a.mean()), 4),
            "nll": round(float(b.mean()), 4), "ci": [round(lo, 2), round(hi, 2)]}


def by_band(d, ref, col):
    return {n: g for n, lo, hi in BANDS if (g := gain(d[(d.elo_self >= lo) & (d.elo_self < hi)], ref, col))}


def load(arm):
    fr = []
    for s in range(3):
        z = np.load(f"{R}/{SPLIT}_{arm}_s{s}/{F}")
        names = z["shard_files"]
        fr.append(pd.DataFrame({"file": names[z["shard"]], "row": z["row"], "nll3": z["nll3"],
                                "nll": z["nllb"], "t13": z["t13"], "t1": z["t1b"]}))
    for f in fr[1:]:
        assert len(f) == len(fr[0]) and (f[["file", "row"]].values == fr[0][["file", "row"]].values).all()
    out = fr[0][["file", "row", "nll3", "t13"]].copy()
    out["nll"] = np.mean([f.nll.values for f in fr], 0)
    out["t1"] = np.mean([f.t1.values for f in fr], 0)
    return out, [f.nll.values for f in fr]


def main():
    W, Ws = load("W"); N, Ns = load("N")
    assert (W[["file", "row"]].values == N[["file", "row"]].values).all()
    assert np.allclose(W.nll3.values, N.nll3.values)  # same Maia-3 reference rows
    d = W.rename(columns={"nll3": "nll_m3", "t13": "top1_m3", "t1": "top1"})
    d["nll_n"] = N.nll.values
    meta = []
    for fname, g in d.groupby("file", sort=False):
        st = fname.split("__")[-1].replace(".npz", "")
        p = pd.read_parquet(f"data/positions/{SPLIT}/{st}.parquet",
                            columns=["player", "elo_self", "tc_base", "tc_inc", "seen", "game_id", "month", "ply"])
        meta.append(p.iloc[g.row.values].reset_index(drop=True).set_index(g.index))
    d = d.join(pd.concat(meta))
    d["blitz"] = (d.tc_base + 40 * d.tc_inc) < 480
    users = json.load(open(sorted(glob.glob("data/rebuttal/lichess_users_rp_*.json"))[-1]))
    d["titled"] = d.player.map(lambda n: users.get(n, {}).get("title") not in (None, "BOT"))
    os.makedirs("../camera/perrow", exist_ok=True)
    d.to_parquet(f"../camera/perrow/{SPLIT}_rows.parquet", index=False)
    B = d[d.blitz]
    man = json.load(open(f"data/positions/{SPLIT}_manifest.json"))
    out = {"split": SPLIT, "partial": bool(man.get("partial")), "months": man["months"],
           "manifest": {k: v for k, v in man.items() if k != "pid"},
           "accounts": json.load(open(f"data/movehead_cache/{SPLIT}_masks/_meta.json")) | {"titled_open": None},
           "blitz": {"matilda": by_band(B, "nll_m3", "nll"), "noengine": by_band(B, "nll_m3", "nll_n"),
                     "engine_marginal": by_band(B, "nll_n", "nll")},
           "mixed": {"matilda": by_band(d, "nll_m3", "nll"), "engine_marginal": by_band(d, "nll_n", "nll")},
           "blitz_unseen": {"matilda": by_band(B[~B.seen], "nll_m3", "nll"), "engine_marginal": by_band(B[~B.seen], "nll_n", "nll")},
           "blitz_seen": {"matilda": by_band(B[B.seen], "nll_m3", "nll")},
           "blitz_titled": {"matilda": by_band(B[B.titled], "nll_m3", "nll"), "engine_marginal": by_band(B[B.titled], "nll_n", "nll")}}
    # per-seed gains (spread), blitz
    blz = d.blitz.values
    out["blitz_seeds"] = {}
    for n, lo, hi in BANDS:
        mk = blz & (d.elo_self.values >= lo) & (d.elo_self.values < hi)
        if mk.sum() >= 200:
            a = d.nll_m3.values[mk]
            out["blitz_seeds"][n] = [round(float(100 * (a.sum() - w[mk].sum()) / a.sum()), 3) for w in Ws]
    # top-1 accuracy, blitz
    out["blitz_top1"] = {n: {"m3": round(100 * float(x.top1_m3.mean()), 2), "model": round(100 * float(x.top1.mean()), 2)}
                         for n, lo, hi in BANDS if len(x := B[(B.elo_self >= lo) & (B.elo_self < hi)]) >= 200}
    # 3000+ concentration
    t = B[B.elo_self >= 3000]
    if len(t):
        rc = t.player.value_counts(); top3 = list(rc.index[:3])
        out["top3k_concentration"] = {"accounts": int(len(rc)), "top3_accounts": top3,
                                      "top3_row_share": round(100 * float(rc.iloc[:3].sum() / rc.sum()), 1),
                                      "top3": gain(t[t.player.isin(top3)], "nll_m3", "nll"),
                                      "rest": gain(t[~t.player.isin(top3)], "nll_m3", "nll"),
                                      "titled": gain(t[t.titled], "nll_m3", "nll")}
    os.makedirs(os.path.dirname(OUTJ), exist_ok=True)
    json.dump(out, open(OUTJ, "w"), indent=1)
    print(json.dumps(out["blitz"], indent=1))


if __name__ == "__main__":
    main()
