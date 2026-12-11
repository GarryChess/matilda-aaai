"""Search grid, step 4: accuracy vs measured compute for every setting, and the best frontier.

Inputs: data/sg/positions.parquet (band, ply bin, player, population weight), data/sg/out/*.parquet
(measured seconds per search), data/sg/scores/{final,depth}_s{0,1,2}.parquet.
Per model (seed-averaged per-row NLL and top-1, as in camera/make_numbers.py) and per setting:
mean NLL, gain vs no search and vs the production setting d14_k16 (% NLL, 95% player-bootstrap
CI, 2,000 reps, seed 23), top-1, mean / median / p90 measured seconds per position.
Frontier: the lower convex envelope of (mean seconds, mean NLL) over all settings plus "none" --
any point on it is reachable by randomly mixing the two settings at its ends, so it is the best
fixed allocation at every budget; settings strictly above it are dominated.
Slices: the same table and envelope within each Elo band and each ply bin. Means are over the
stratified sample; `pop_weighted` repeats the headline with the population weights.

  ../env/venv/bin/python rebuttal/searchgrid/sg_analyze.py      ($RUN_ROOT/code)
  -> data/camera/analysis/search_grid.json, data/sg/rows_final.parquet (per-row table for figures)
Feeds: supplement search-grid section; numbers.json `search_grid` (camera/make_numbers.py sec_search_grid).
"""
import glob, json, os

import numpy as np, pandas as pd

REPS, BSEED = 2000, 23
REF = "d14_k16"


def boot_ci(pid, a, b, w=None):
    """95% player-bootstrap CI of 100 * (mean a - mean b) / mean a."""
    u, inv = np.unique(pid, return_inverse=True)
    w = np.ones(len(a)) if w is None else w
    sa, sb, sw = np.bincount(inv, a * w), np.bincount(inv, b * w), np.bincount(inv, w)
    rng = np.random.RandomState(BSEED); g = []
    for _ in range(REPS):
        k = rng.randint(0, len(u), len(u))
        A_, B_ = sa[k].sum() / sw[k].sum(), sb[k].sum() / sw[k].sum()
        g.append(100 * (A_ - B_) / A_)
    return [round(float(np.percentile(g, 2.5)), 3), round(float(np.percentile(g, 97.5)), 3)]


def envelope(pts):
    """lower convex hull of {name: (sec, nll)} -> ordered list of names on the frontier."""
    items = sorted(pts.items(), key=lambda kv: (kv[1][0], kv[1][1]))
    hull = []
    for name, (x, y) in items:
        while len(hull) >= 2:
            (n1, (x1, y1)), (n2, (x2, y2)) = hull[-2], hull[-1]
            if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) <= 0:
                hull.pop()
            else:
                break
        if hull and y >= hull[-1][1][1]:
            continue  # more compute, no better: dominated
        hull.append((name, (x, y)))
    return [n for n, _ in hull]


def table(D, sec_of, w=None):
    out = {}
    for s in sorted(D.setting.unique()):
        x = D[D.setting == s]
        out[s] = {"nll": round(float(np.average(x.nll, weights=None if w is None else x[w])), 5),
                  "top1": round(100 * float(np.average(x.top1, weights=None if w is None else x[w])), 2),
                  "sec_mean": round(float(sec_of.get(s, {}).get("mean", 0.0)), 4), "n": int(len(x))}
    return out


def main():
    P = pd.read_parquet("data/sg/positions.parquet", columns=["pos_id", "pid", "band", "plybin", "w_pop"])
    S = pd.concat([pd.read_parquet(f, columns=["pos_id", "setting", "sec", "depth", "nodes"]) for f in sorted(glob.glob("data/sg/out/chunk_*.parquet"))])
    S = S.merge(P[["pos_id", "band", "plybin"]], on="pos_id")
    res = {"n_positions": int(P.pos_id.nunique()), "n_players": int(P.pid.nunique()),
           "settings": sorted(S.setting.unique()), "measured_sec": {}, "models": {}}
    for s, g in S.groupby("setting"):
        res["measured_sec"][s] = {"mean": round(float(g.sec.mean()), 4), "median": round(float(g.sec.median()), 4),
                                  "p90": round(float(np.percentile(g.sec, 90)), 4), "mean_depth": round(float(g.depth.mean()), 2),
                                  "mean_nodes": int(g.nodes.mean())}
    sec_of = res["measured_sec"]
    for model in ("final", "depth"):
        fs = sorted(glob.glob(f"data/sg/scores/{model}_s*.parquet"))
        if not fs:
            continue
        frs = [pd.read_parquet(f, columns=["pos_id", "setting", "nll", "top1"]) for f in fs]
        D = frs[0][["pos_id", "setting"]].copy()
        D["nll"] = np.mean([f.nll.values for f in frs], 0); D["top1"] = np.mean([f.top1.values.astype(float) for f in frs], 0)
        D = D.merge(P, on="pos_id")
        if model == "final":
            D.to_parquet("data/sg/rows_final.parquet", index=False)
        M = {"seeds": len(fs), "all": table(D, sec_of), "pop_weighted": table(D, sec_of, "w_pop")}
        piv = D.pivot_table(index="pos_id", columns="setting", values="nll")
        pid = P.set_index("pos_id").loc[piv.index, "pid"].values
        for s in piv.columns:
            M["all"][s]["vs_none_pct"] = round(float(100 * (piv["none"].mean() - piv[s].mean()) / piv["none"].mean()), 3)
            M["all"][s]["vs_none_ci"] = boot_ci(pid, piv["none"].values, piv[s].values)
            if REF in piv.columns:
                M["all"][s]["vs_d14_pct"] = round(float(100 * (piv[REF].mean() - piv[s].mean()) / piv[REF].mean()), 3)
                M["all"][s]["vs_d14_ci"] = boot_ci(pid, piv[REF].values, piv[s].values)
        pts = {s: (v["sec_mean"], v["nll"]) for s, v in M["all"].items()}
        M["frontier"] = envelope(pts)
        M["dominated"] = sorted(set(pts) - set(M["frontier"]))
        for col in ("band", "plybin"):
            M[f"by_{col}"] = {}
            for lv, g in D.groupby(col):
                sec_l = {s: {"mean": float(S[(S[col] == lv) & (S.setting == s)].sec.mean())} for s in g.setting.unique() if s != "none"}
                t = table(g, sec_l)
                M[f"by_{col}"][lv] = {"table": t, "frontier": envelope({s: (v["sec_mean"], v["nll"]) for s, v in t.items()}),
                                      "n_positions": int(g.pos_id.nunique()), "n_players": int(g.pid.nunique())}
        res["models"][model] = M
    os.makedirs("data/camera/analysis", exist_ok=True)
    json.dump(res, open("data/camera/analysis/search_grid.json", "w"), indent=1)
    f = res["models"].get("final", {})
    print(json.dumps({"frontier": f.get("frontier"), "n": res["n_positions"]}))


if __name__ == "__main__":
    main()
