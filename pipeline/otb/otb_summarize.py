"""Over-the-board (OTB) test, step 7: gains on the OTB decisions from the per-row eval dumps,
computed on the cluster so only a small JSON leaves the cluster (paper: supplement "Over-the-board
games"; read by camera/make_numbers.py sec_otb into numbers.json `otb`).

Inputs : runs/otb_{W,N}_s{0,1,2}/eval_base_3k_<dir>_otb_sidecar_v8.npz   (train_rb.py MODE=eval dumps:
         per row nllb, t1b, nll3, t13, split/shard/row keys) for dir = otb_<class>_<offset>;
         code/data/positions/<dir>/positions_NNNN.parquet (fide_self, player = FIDE ID, game_id)
Outputs: otb/otb_summary.json, copied to pipeline/data/camera/analysis/otb.json:
         per class (blitz, rapid) x offset (m200..p200): rows, games, players; Matilda vs Maia-3 and
         no-engine vs Maia-3 gains (3-seed per-row mean NLL), the engine marginal (Matilda vs
         no-engine), top-1 accuracies, all with 95% player-bootstrap CIs, overall and by FIDE band
         (2400-2500, 2500-2600, 2600-2700, 2700+); per-seed gains.
Statistics are camera/make_numbers.py's: gain = 100 (sum ref - sum model) / sum ref on matched rows,
player bootstrap (players resampled with replacement, 2,000 reps, seed 23), bands with >= 200 rows.

  python otb/otb_summarize.py <runs_dir> <code_root> <out.json>
"""
from __future__ import annotations

import glob, json, sys
from pathlib import Path

import numpy as np, pandas as pd

RUNS, CODE, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
REPS, SEED = 2000, 23
OFFS = ("m200", "m100", "0", "p100", "p200")
BANDS = [("2400-2500", 2400, 2500), ("2500-2600", 2500, 2600), ("2600-2700", 2600, 2700), ("2700+", 2700, 9999), ("2400+", 2400, 9999)]


def boot(pid, a, b, diff=False):
    codes, uniq = pd.factorize(pid)
    rng = np.random.default_rng(SEED)
    W = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=REPS)
    if diff:
        g = 100 * (W @ np.bincount(codes, weights=a - b)) / (W @ np.bincount(codes))
    else:
        A, B = np.bincount(codes, weights=a), np.bincount(codes, weights=b)
        g = 100 * (W @ A - W @ B) / (W @ A)
    return [round(float(np.percentile(g, 2.5)), 2), round(float(np.percentile(g, 97.5)), 2)]


def gain(d, ref, col):
    a, b = d[ref].to_numpy(float), d[col].to_numpy(float)
    return {"gain": round(float(100 * (a.sum() - b.sum()) / a.sum()), 3), "n": int(len(d)),
            "players": int(d["player"].nunique()), "ci": boot(d["player"].values, a, b)}


def load(run, d):
    fs = sorted(glob.glob(str(RUNS / run / f"eval_base_3k_{d}_otb_sidecar_v8.npz")))
    if not fs:
        return None
    z = np.load(fs[0], allow_pickle=True)
    return pd.DataFrame({"shard": z["shard"], "row": z["row"], "nll": z["nllb"], "top1": z["t1b"],
                         "nll_m3": z["nll3"], "top1_m3": z["t13"]})


def main():
    out = {}
    for cls in ("blitz", "rapid"):
        for off in OFFS:
            d = f"otb_{cls}_{off}"
            pqs = sorted((CODE / "data/positions" / d).glob("positions_*.parquet"))
            if not pqs:
                continue
            P = pd.concat([pd.read_parquet(p, columns=["fide_self", "player", "game_id", "sens"]).assign(shard=k, row=np.arange(len(pd.read_parquet(p, columns=["ply"]))))
                           for k, p in enumerate(pqs)], ignore_index=True)
            W = [load(f"otb_W_s{s}", d) for s in range(3)]
            N = [load(f"otb_N_s{s}", d) for s in range(3)]
            if any(x is None for x in W + N):
                out[d] = {"status": "missing dumps"}
                continue
            key = ["shard", "row"]
            base = W[0][key]
            for f in W[1:] + N:
                assert (f[key].values == base.values).all(), d
            J = base.copy()
            J["nll"] = np.mean([f["nll"] for f in W], axis=0); J["top1"] = np.mean([f["top1"] for f in W], axis=0)
            J["nll_n"] = np.mean([f["nll"] for f in N], axis=0); J["top1_n"] = np.mean([f["top1"] for f in N], axis=0)
            J["nll_m3"], J["top1_m3"] = W[0]["nll_m3"].values, W[0]["top1_m3"].values
            J = J.merge(P, on=key, how="left", validate="one_to_one")
            r = {"rows": int(len(J)), "games": int(J["game_id"].nunique()), "players": int(J["player"].nunique()),
                 "seeds_vs_m3": [round(float(100 * (f["nll_m3"].sum() - f["nll"].sum()) / f["nll_m3"].sum()), 3) for f in W]}
            for name, lo, hi in BANDS:
                x = J[(J["fide_self"] >= lo) & (J["fide_self"] < hi)]
                if len(x) < 200:
                    continue
                r[name] = {"matilda_vs_m3": gain(x, "nll_m3", "nll"), "noengine_vs_m3": gain(x, "nll_m3", "nll_n"),
                           "engine_marginal": gain(x, "nll_n", "nll"),
                           "top1": {"m3": round(100 * float(x["top1_m3"].mean()), 2), "matilda": round(100 * float(x["top1"].mean()), 2),
                                    "diff_ci": boot(x["player"].values, x["top1"].to_numpy(float), x["top1_m3"].to_numpy(float), diff=True)}}
            if off == "0":  # the sensitivity subset at the headline mapping, for like-for-like comparison
                x = J[J["sens"].astype(bool) & (J["fide_self"] >= 2400)]
                r["sens_subset_2400+"] = {"matilda_vs_m3": gain(x, "nll_m3", "nll"), "engine_marginal": gain(x, "nll_n", "nll")}
            out[d] = r
            print(d, json.dumps({k: (v["matilda_vs_m3"]["gain"], v["matilda_vs_m3"]["ci"]) for k, v in r.items() if isinstance(v, dict) and "matilda_vs_m3" in v}), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
