"""sa56 summary: does deeper search help once the model knows the depth?

Inputs (cluster, from code/): data/camera/analysis/sa56_depth_rows_s{0,1,2}.parquet (sample run) or,
with SCALE=1, ../runs/sa56_scale_s{s}/eval_<arm>.npz (full benchmark). Row attributes (ply, phase,
blitz) from ../camera/benchmark/rows.parquet keyed (split, shard, row).

Per seed and averaged over seeds (per-row NLL averaged first, as make_numbers.py does):
  gain_vs_none[arm]  100 * (NLL_none - NLL_arm) / NLL_none, final model (orig) and depth-aware
  marginal          d21 (and deeper tiers) vs d14 for the depth-aware model, and for the final model
sliced overall, by phase (opening ply <= 30 / middlegame / endgame as in the benchmark), by Elo band.
CIs: player bootstrap, 2,000 reps, seed 23 (unit = player).

  [SCALE=1] ../env/venv/bin/python rebuttal/searchalloc/summarize.py > out.json
Feeds: supplement search-allocation section (depth ladder / end-to-end); numbers.json `search_depth`.
"""
import glob, json, os, sys

import numpy as np, pandas as pd

SCALE = os.environ.get("SCALE") == "1"
B = pd.read_parquet("../camera/benchmark/rows.parquet", columns=["shard", "row", "ply", "phase", "clk_self", "seen_key"])


def load_seed(s):
    if not SCALE:
        p = f"data/camera/analysis/sa56_depth_rows_s{s}.parquet"
        return pd.read_parquet(p) if os.path.exists(p) else None
    d = f"{os.environ.get('RUNS', '../runs/sa56_scale')}_s{s}"
    fs = sorted(glob.glob(f"{d}/eval_*.npz"))
    if not fs:
        return None
    out = None
    for f in fs:
        a = os.path.basename(f)[5:-4]
        z = np.load(f)
        x = pd.DataFrame({"base": z["base"], "row": z["row"], "pid": z["pid"], "elo": z["elo"], "nll_m3": z["nll_m3"],
                          f"nll_orig_{a}": z["nll_orig"], f"nll_depth_{a}": z["nll_depth"]})
        out = x if out is None else out.merge(x.drop(columns=["pid", "elo", "nll_m3"]), on=["base", "row"])
    return out


def boot(pid, a, b, reps=2000, seed=23):
    """CI of 100 * (sum a - sum b) / sum a, players resampled."""
    rng = np.random.RandomState(seed)
    g = pd.DataFrame({"p": pid, "a": a, "b": b}).groupby("p").sum()
    A, Bv = g.a.values, g.b.values
    idx = rng.randint(0, len(g), (reps, len(g)))
    v = 100 * (A[idx].sum(1) - Bv[idx].sum(1)) / A[idx].sum(1)
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]


def g(df, ref, col, ci=True):
    a, b = df[ref].values, df[col].values
    out = {"gain": round(float(100 * (a.mean() - b.mean()) / a.mean()), 3), "n": int(len(df)), "players": int(df.pid.nunique())}
    if ci and len(df) > 200:
        out["ci"] = boot(df.pid.values, a, b)
    return out


seeds = [d for d in (load_seed(s) for s in range(3)) if d is not None]
if not seeds:
    sys.exit("no results yet")
arms = sorted({c[len("nll_depth_"):] for c in seeds[0].columns if c.startswith("nll_depth_")},
              key=lambda a: -1 if a == "none" else int(a[1:]))
cols = [c for c in seeds[0].columns if c.startswith("nll_")]
M = seeds[0][["base", "row", "pid", "elo"]].copy()
for c in cols:
    M[c] = np.mean([s.set_index(["base", "row"]).loc[list(zip(M.base, M.row)), c].values for s in seeds], 0)
# attach phase / ply from the benchmark rows (base = '<split>__positions_XXXX.npz')
B2 = B.rename(columns={"shard": "base"})[["base", "row", "ply", "phase", "clk_self", "seen_key"]]
if os.path.exists("data/camera/analysis/search_policy_rows_s0.parquet"):  # sample rows incl. heldout splits
    P = pd.read_parquet("data/camera/analysis/search_policy_rows_s0.parquet", columns=["src_dir", "shard", "row", "ply", "phase"])
    P["base"] = P.src_dir + "__" + P.shard + ".npz"
    B2 = pd.concat([B2, P[["base", "row", "ply", "phase"]]]).drop_duplicates(["base", "row"])  # sample: no clock/seen
M = M.merge(B2, on=["base", "row"], how="left")
M["slice_phase"] = np.where(M.ply <= 30, "opening (ply<=30)", np.where(M.phase == 2, "endgame", "middlegame"))
deep = [a for a in arms if a not in ("none", "d6", "d10", "d14")]
res = {"seeds": len(seeds), "arms": arms, "n_rows": int(len(M)), "players": int(M.pid.nunique())}
for name, sel in [("all", np.ones(len(M), bool))] + [(f"phase:{p}", (M.slice_phase == p).values) for p in sorted(M.slice_phase.unique())] + \
                 [(f"elo:{lo}-{hi}", ((M.elo >= lo) & (M.elo < hi)).values) for lo, hi in ((2500, 2800), (2800, 9999))]:
    x = M[sel]
    if len(x) < 200:
        continue
    r = {"n": int(len(x)), "mean_nll": {k: round(float(x[f"nll_{k}"].mean()), 4) for k in
                                        [f"orig_{a}" for a in arms] + [f"depth_{a}" for a in arms] + ["m3"] if f"nll_{k}" in x}}
    r["gain_vs_none_orig"] = {a: g(x, "nll_orig_none", f"nll_orig_{a}", ci=False) for a in arms if a != "none"}
    r["gain_vs_none_depth"] = {a: g(x, "nll_depth_none", f"nll_depth_{a}", ci=False) for a in arms if a != "none"}
    r["depth_vs_orig_same_evidence"] = {a: g(x, f"nll_orig_{a}", f"nll_depth_{a}") for a in arms}
    r["deeper_vs_d14_depth_model"] = {a: g(x, "nll_depth_d14", f"nll_depth_{a}") for a in arms if a in ("d21",) + tuple(deep)}
    r["deeper_vs_d14_orig_model"] = {a: g(x, "nll_orig_d14", f"nll_orig_{a}") for a in arms if a in ("d21",) + tuple(deep)}
    r["depth_model_d21_vs_final_model_d14"] = g(x, "nll_orig_d14", "nll_depth_d21") if "d21" in arms else None
    res[name] = r
PLY = [(1, 6), (7, 12), (13, 18), (19, 24), (25, 30), (31, 40), (41, 60), (61, 10 ** 6)]
CLOCK = [("<10s", 0, 10), ("10-30s", 10, 30), ("30-60s", 30, 60), (">60s", 60, 1e9)]


def report(x):
    """Per-depth mean NLL (final model and depth-aware), deeper-vs-d14 with player-bootstrap CIs."""
    r = {"n": int(len(x)), "players": int(x.pid.nunique()),
         "nll_orig": {a: round(float(x[f"nll_orig_{a}"].mean()), 4) for a in arms},
         "nll_depth": {a: round(float(x[f"nll_depth_{a}"].mean()), 4) for a in arms}}
    for mdl in ("orig", "depth"):
        for a in [a for a in arms if a in ("d21",) + tuple(deep)]:
            r[f"{a}_vs_d14_{mdl}"] = g(x, f"nll_{mdl}_d14", f"nll_{mdl}_{a}", ci=len(x) >= 200)
        r[f"d14_vs_none_{mdl}"] = g(x, f"nll_{mdl}_none", f"nll_{mdl}_d14", ci=len(x) >= 200)
    return r


fine = {"ply": {}, "clock": {}, "seen_x_ply": {}}
for lo, hi in PLY:
    x = M[(M.ply >= lo) & (M.ply <= hi)]
    if len(x) >= 50:
        fine["ply"][f"{lo}-{hi if hi < 10 ** 6 else 'inf'}"] = report(x)
if "clk_self" in M and M.clk_self.notna().any():
    for name, lo, hi in CLOCK:
        x = M[(M.clk_self >= lo) & (M.clk_self < hi)]
        if len(x) >= 50:
            fine["clock"][name] = report(x)
if "seen_key" in M and M.seen_key.notna().any():
    for lo, hi in PLY[:6]:
        for sk in (True, False):
            x = M[(M.ply >= lo) & (M.ply <= hi) & (M.seen_key.fillna(False).astype(bool) == sk)]
            if len(x) >= 50:
                fine["seen_x_ply"][f"{'seen' if sk else 'novel'}|{lo}-{hi}"] = report(x)
ELO = [(2500, 2600), (2600, 2700), (2700, 2800), (2800, 2900), (2900, 3000), (3000, 10 ** 6)]
MIN_PLAYERS = 20


def cell(x):
    r = {"n": int(len(x)), "players": int(x.pid.nunique()), "few_players": bool(x.pid.nunique() < MIN_PLAYERS)}
    ci = len(x) >= 200 and not r["few_players"]
    for mdl in ("orig", "depth"):
        r[f"nll_{mdl}"] = {a: round(float(x[f"nll_{mdl}_{a}"].mean()), 4) for a in arms}
        diffs = [("d14_vs_none", "none", "d14"), ("d10_vs_d14", "d14", "d10"), ("d21_vs_d14", "d14", "d21")] + \
                [(f"{a}_vs_d14", "d14", a) for a in deep]
        for name, ref, col in diffs:
            if f"nll_{mdl}_{col}" in x and f"nll_{mdl}_{ref}" in x:
                r[f"{name}_{mdl}"] = g(x, f"nll_{mdl}_{ref}", f"nll_{mdl}_{col}", ci=ci)
    return r


grid = {}
for lo, hi in PLY:
    for elo_lo, elo_hi in ELO:
        x = M[(M.ply >= lo) & (M.ply <= hi) & (M.elo >= elo_lo) & (M.elo < elo_hi)]
        if len(x):
            grid[f"{lo}-{hi if hi < 10 ** 6 else 'inf'}|{elo_lo}-{elo_hi if elo_hi < 10 ** 6 else 'inf'}"] = cell(x)
fine["ply_x_elo"] = grid
fine["ply_x_elo_note"] = f"few_players = fewer than {MIN_PLAYERS} players in the cell (no CI computed)"
res["fine"] = fine
out = os.environ.get("OUT_JSON")
if out:  # per-row seed-mean outputs for later figures
    M.to_parquet(out.replace(".json", "_rows.parquet"), index=False)
    json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
