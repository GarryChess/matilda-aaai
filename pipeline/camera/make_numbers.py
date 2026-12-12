"""Every number in the camera-ready paper and supplement, from one place.

Inputs (pipeline/data/camera/): benchmark/rows.parquet (+ benchmark/row_extras.parquet),
perrow/<model>.parquet, analysis/*.json. Output: numbers.json (nested, by key) and
numbers.tex (one \\newcommand per scalar the paper quotes).

Conventions (stated once, used everywhere):
  gain      = 100 * (NLL_ref - NLL_model) / NLL_ref on matched rows (ref = Maia-3 unless named)
  rows      = strict-clean (keep_v2) rows of the main benchmark (style_query + hi2800_query)
              unless a section says otherwise
  seeds     = per-row NLL averaged over the 3 training seeds, then one gain; `seeds` lists the
              per-seed gains (spread)
  CI        = 95% player bootstrap: players resampled with replacement, 2,000 reps, seed 23
  blitz     = tc_base + 40 * tc_inc < 480 (Lichess rule); the primary convention
  2800+     = mover Elo >= 2800 (pooled 2800-2900, 2900-3000, 3000+)

  .venv/bin/python camera/make_numbers.py          (from pipeline/)
"""
from __future__ import annotations

import hashlib, json, os, re, sys

import numpy as np, pandas as pd

C = "data/camera"
KEY = ["split", "shard", "row"]
BANDS = [("2500-2600", 2500, 2600), ("2600-2700", 2600, 2700), ("2700-2800", 2700, 2800),
         ("2800-2900", 2800, 2900), ("2900-3000", 2900, 3000), ("3000+", 3000, 9999),
         ("2500-2800", 2500, 2800), ("2800+", 2800, 9999), ("2500+", 2500, 9999)]
LO_BANDS = [(f"{lo}-{lo + 250}", lo, lo + 250) for lo in range(1000, 2500, 250)] + [("1000-2500", 1000, 2500)]
REPS, BOOT_SEED = 2000, 23
N = {}  # the output tree


# --------------------------------------------------------------------------- data
def load_rows():
    r = pd.read_parquet(f"{C}/benchmark/rows.parquet")
    e = pd.read_parquet(f"{C}/benchmark/row_extras.parquet")
    for d in (r, e):
        for k in ("split", "shard"):
            d[k] = d[k].astype(str)
    r = r.merge(e, on=KEY, how="left", validate="one_to_one")
    return r


ROWS = load_rows()
_cache = {}


def model(name, cols=("nll", "top1", "nll_m3", "top1_m3")):
    """One model's per-row parquet joined to the row attributes (only rows the model scored)."""
    if name not in _cache:
        d = pd.read_parquet(f"{C}/perrow/{name}.parquet")
        for k in ("split", "shard"):
            d[k] = d[k].astype(str)
        _cache[name] = d
    d = _cache[name]
    return d[[c for c in KEY + list(cols) if c in d.columns]]


def seeded(prefix, cols=("nll", "top1", "nll_m3", "top1_m3"), seeds=(0, 1, 2)):
    """Per-row mean over seeds (NLL averaged; top-1 averaged = expected accuracy), plus the
    per-seed frames for spreads. Rows must be identical across seeds."""
    fr = [model(f"{prefix}_s{s}", cols) for s in seeds]
    base = fr[0][KEY].copy()
    for f in fr[1:]:
        assert len(f) == len(base) and (f[KEY].values == base.values).all(), prefix
    out = base
    for c in cols:
        if c in fr[0].columns:
            out[c] = np.mean([f[c].astype(float).values for f in fr], axis=0)
    return out, fr


def attach(d):
    return d.merge(ROWS, on=KEY, how="left", validate="one_to_one")


# --------------------------------------------------------------------------- stats
def boot_gain(pid, a, b, reps=REPS, seed=BOOT_SEED):
    """Player-bootstrap CI of 100 * (sum a - sum b) / sum a."""
    codes, uniq = pd.factorize(pid)
    A = np.bincount(codes, weights=a); B = np.bincount(codes, weights=b)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=reps)
    g = 100 * (W @ A - W @ B) / (W @ A)
    return float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))


def boot_diff(pid, a, b, reps=REPS, seed=BOOT_SEED):
    """Player-bootstrap CI of 100 * mean(a - b) (points; top-1 differences)."""
    codes, uniq = pd.factorize(pid)
    D = np.bincount(codes, weights=a - b); n = np.bincount(codes)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=reps)
    g = 100 * (W @ D) / (W @ n)
    return float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))


def gain(d, ref="nll_m3", col="nll", mask=None, ci=True):
    if mask is not None:
        d = d[mask]
    if len(d) == 0:
        return None
    a, b = d[ref].values.astype(float), d[col].values.astype(float)
    fin = np.isfinite(a) & np.isfinite(b)
    nonfinite = int((~fin).sum())
    if nonfinite:  # e.g. engine-only gives the played move zero probability: report, score the rest
        d, a, b = d[fin], a[fin], b[fin]
        if len(d) == 0:
            return None
    out = {"gain": round(float(100 * (a.sum() - b.sum()) / a.sum()), 3), "n": int(len(d)),
           "players": int(d["player"].nunique()),
           "nll_ref": round(float(a.mean()), 4), "nll": round(float(b.mean()), 4)}
    if nonfinite:
        out["nonfinite_rows"] = nonfinite
    if ci:
        lo, hi = boot_gain(d["player"].values, a, b)
        out["ci"] = [round(lo, 2), round(hi, 2)]
    return out


def band_mask(d, lo, hi):
    return (d["elo_self"] >= lo) & (d["elo_self"] < hi)


def by_band(d, bands=BANDS, ref="nll_m3", col="nll", extra=None, ci=True):
    out = {}
    for name, lo, hi in bands:
        mk = band_mask(d, lo, hi)
        if extra is not None:
            mk &= extra
        if mk.sum() >= 200:
            out[name] = gain(d, ref, col, mk, ci)
    return out


def seed_spread(frames, mask_fn, ref="nll_m3", col="nll"):
    vals = []
    for f in frames:
        f = attach(f)
        mk = mask_fn(f)
        a, b = f.loc[mk, ref].values.astype(float), f.loc[mk, col].values.astype(float)
        vals.append(round(float(100 * (a.sum() - b.sum()) / a.sum()), 3))
    return vals


MAIN = lambda d: d["split"].isin(["style_query", "hi2800_query"]) & d["keep_v2"]
BLITZ = lambda d: d["blitz"].astype(bool)


# --------------------------------------------------------------------------- sections
def sec_audit():
    bj = json.load(open(f"{C}/benchmark/benchmark.json"))
    rq = json.load(open("data/rebuttal/requery_summary_2026-10-25.json"))
    mk = json.load(open(f"{C}/analysis/masks_v2_meta.json"))
    N["audit"] = {"requery": rq, "benchmark": {k: v for k, v in bj.items() if k in ("per_split", "per_band", "titled_per_band")},
                  "masks": {"accounts_excluded": mk["n_bad_names"], "rows": mk["rows"], "rows_excluded": mk["excluded"],
                            "pct_rows_excluded": round(100 * mk["excluded"] / mk["rows"], 1),
                            "per_split_kept": {k: v["rows"] - v["excluded"] for k, v in mk["per_split"].items()},
                            "per_split_pct_excluded": {k: round(100 * v["excluded"] / v["rows"], 1) for k, v in mk["per_split"].items()}},
                  "behavior": {band: {grp: {**v, "agree_median": round(100 * v["agree_median"], 0), "agree_rowmean": round(100 * v["agree_rowmean"], 0)}
                                      for grp, v in g.items()} for band, g in json.load(open(f"{C}/analysis/behavior_check.json")).items()},
                  "coverage": json.load(open(f"{C}/analysis/coverage_v8.json"))}


def sec_main():
    d, fr = seeded("matilda", cols=("nll", "top1", "nll_m3", "top1_m3", "lpe", "lpe_m3"))
    d = attach(d); m = MAIN(d)
    out = {}
    for conv, extra in (("mixed", None), ("blitz", BLITZ(d))):
        sel = m if extra is None else (m & extra)
        out[conv] = by_band(d[sel])
        out[conv + "_seeds"] = {name: seed_spread(fr, lambda f, lo=lo, hi=hi, e=extra: MAIN(f) & band_mask(f, lo, hi) & (BLITZ(f) if e is not None else True))
                                for name, lo, hi in BANDS if name in out[conv]}
        out[conv + "_top1"] = {}
        for name, lo, hi in BANDS:
            mk = sel & band_mask(d, lo, hi)
            if mk.sum() >= 200:
                x = d[mk]; lo_, hi_ = boot_diff(x["player"].values, x["top1"].values, x["top1_m3"].values)
                out[conv + "_top1"][name] = {"m3": round(100 * float(x["top1_m3"].mean()), 2),
                                             "model": round(100 * float(x["top1"].mean()), 2),
                                             "diff_ci": [round(lo_, 2), round(hi_, 2)]}
    sp = out["blitz_seeds"]
    out["seed_range_max_2800plus"] = round(max(max(v) - min(v) for k, v in sp.items() if k in ("2800-2900", "2900-3000", "2800+")), 2)
    out["seed_range_max_3000plus"] = round(max(sp["3000+"]) - min(sp["3000+"]), 2)
    out["top16_coverage_pct"] = {name: round(100 * float((d.loc[m & band_mask(d, lo, hi), "maia_rank"] <= 16).mean()), 1)
                                 for name, lo, hi in BANDS}
    # per split (the rebuttal quoted style_query and hi2800_query separately)
    out["per_split"] = {sp: by_band(d[m & (d["split"] == sp)], ci=False) for sp in ("style_query", "hi2800_query")}
    # hi3k: the earlier 3000+ window, corrected Maia-3 prior
    h = d[(d["split"] == "hi3k_query") & d["keep_v2"]]
    out["hi3k"] = gain(h)
    # per-player share improving (players with >= 50 rows)
    for name, lo, hi in (("2800+", 2800, 9999), ("2500-2800", 2500, 2800), ("3000+", 3000, 9999)):
        x = d[m & band_mask(d, lo, hi)]
        g = x.groupby("player").agg(n=("nll", "size"), a=("nll_m3", "sum"), b=("nll", "sum"))
        g = g[g.n >= 50]
        out.setdefault("players_improving", {})[name] = {"players": int(len(g)), "share": round(100 * float((g.b < g.a).mean()), 1),
                                                         "median_gain": round(float((100 * (g.a - g.b) / g.a).median()), 2)}
    # titled (FIDE-titled open accounts) and opponent-clean
    out["titled"] = by_band(d[m & d["titled"].astype(bool)], bands=[b for b in BANDS if b[0] in ("2500-2800", "2800+", "3000+")])
    oc = d["opp_status"].eq("open")
    out["opp_clean"] = {"matched": by_band(d[m & d["opp_status"].notna()], bands=[b for b in BANDS if b[0] in ("2800+", "3000+")]),
                        "opp_open": by_band(d[m & oc], bands=[b for b in BANDS if b[0] in ("2800+", "3000+")])}
    N["main"] = out
    return d


def sec_control(dm):
    n, nfr = seeded("noengine", cols=("nll", "top1", "nll_m3", "top1_m3", "lpe", "lpe_m3"))
    n = attach(n); m = MAIN(n)
    out = {"noengine": {c: by_band(n[m & (BLITZ(n) if c == "blitz" else True)]) for c in ("mixed", "blitz")},
           "noengine_seeds": {name: seed_spread(nfr, lambda f, lo=lo, hi=hi: MAIN(f) & band_mask(f, lo, hi)) for name, lo, hi in BANDS},
           "hi3k_noengine": gain(n[(n["split"] == "hi3k_query") & n["keep_v2"]])}
    # engine marginal = no-engine model as reference
    j = dm[KEY + ["nll", "player", "elo_self", "blitz", "keep_v2"]].merge(n[KEY + ["nll"]].rename(columns={"nll": "nll_n"}), on=KEY)
    mk = j["split"].isin(["style_query", "hi2800_query"]) & j["keep_v2"]
    out["engine_marginal"] = {c: by_band(j[mk & (j["blitz"].astype(bool) if c == "blitz" else True)], ref="nll_n") for c in ("mixed", "blitz")}
    # 3000+ blitz concentration: the three accounts with the most rows vs the rest, and titled vs
    # untitled accounts -- gain over Maia-3 and engine marginal on each subset
    t = j.merge(dm[KEY + ["nll_m3", "titled"]], on=KEY)
    t = t[mk & t["blitz"].astype(bool) & (t["elo_self"] >= 3000)]
    rc = t["player"].value_counts()
    top3 = list(rc.index[:3])
    conc = {"top3_accounts": top3, "top3_row_share": round(100 * float(rc.iloc[:3].sum() / rc.sum()), 1)}
    for lab, sel in (("top3", t["player"].isin(top3)), ("rest", ~t["player"].isin(top3)),
                     ("titled", t["titled"].astype(bool)), ("untitled", ~t["titled"].astype(bool))):
        x = t[sel]
        conc[lab] = {"vs_m3": gain(x, ref="nll_m3"), "engine_marginal": gain(x, ref="nll_n"),
                     "accounts": int(x["player"].nunique())}
    out["top3k_concentration"] = conc
    # temperature: best fitted temperature variant
    N["control"] = out
    return n


def sec_baselines(dm):
    rows = MAIN(dm)
    out = {}
    pick = [b for b in BANDS if b[0] in ("2500-2800", "2800+", "3000+", "2800-2900", "2900-3000")]
    # engine-only is not scored on v8 features (its dump column is empty); the rebuttal's July-feature
    # run put it far below Maia-3, and it is not reported in the camera-ready
    for b in ("temp", "temp_band", "temp_ctx", "temp_top1", "engine_bet", "cond_logit", "pikl"):
        x = attach(model(f"bl_{b}", cols=("nll", "nll_m3")))
        out[b] = by_band(x[MAIN(x) & BLITZ(x)], bands=pick)
    ft = attach(model("maia3ft"))
    out["maia3ft"] = by_band(ft[MAIN(ft) & BLITZ(ft)], bands=pick)
    out["maia3ft_note"] = "Maia-3 reference recomputed in the fine-tune pipeline (nll3r); same rows"
    a, _ = seeded("e1attn"); mlp, _ = seeded("e1mlp")
    a, mlp = attach(a), attach(mlp)
    out["e1attn"] = by_band(a[MAIN(a) & BLITZ(a)], bands=pick); out["e1mlp"] = by_band(mlp[MAIN(mlp) & BLITZ(mlp)], bands=pick)
    out["matilda"] = by_band(dm[rows & BLITZ(dm)], bands=pick)  # blitz: the table's convention
    # Allie: policy on matched rows (NLL + top-1), search on its stratified sample (top-1)
    al = attach(model("allie_policy")); al = al[al["keep_v2"].astype(bool) & BLITZ(al)]
    out["allie_policy"] = {name: {**gain(al[band_mask(al, lo, hi)]),
                                  "top1_m3": round(100 * float(al.loc[band_mask(al, lo, hi), "top1_m3"].mean()), 2),
                                  "top1": round(100 * float(al.loc[band_mask(al, lo, hi), "top1"].mean()), 2)}
                           for name, lo, hi in pick if band_mask(al, lo, hi).sum() >= 200}
    se = attach(model("allie_search", cols=("nll", "top1", "nll_m3", "top1_m3", "top1_policy")))
    se = se.merge(dm[KEY + ["top1"]].rename(columns={"top1": "top1_matilda"}), on=KEY, how="left")
    res = {}
    for name, lo, hi in pick:
        x = se[band_mask(se, lo, hi)]
        if len(x) < 200:
            continue
        r = {"n": int(len(x)), "players": int(x["player"].nunique())}
        for k in ("top1_m3", "top1", "top1_policy", "top1_matilda"):
            v = x[k].dropna()
            r[k] = round(100 * float(v.astype(float).mean()), 2)
        lo_, hi_ = boot_diff(x["player"].values, x["top1"].astype(float).values, x["top1_m3"].astype(float).values)
        r["search_minus_m3_ci"] = [round(lo_, 2), round(hi_, 2)]
        xm = x.dropna(subset=["top1_matilda"])
        lo_, hi_ = boot_diff(xm["player"].values, xm["top1_matilda"].astype(float).values, xm["top1_m3"].astype(float).values)
        r["matilda_minus_m3_ci_same_rows"] = [round(lo_, 2), round(hi_, 2)]
        res[name] = r
    out["allie_search"] = res
    rec = {}
    for b in ("temp", "temp_ctx", "engine_bet", "cond_logit", "pikl", "maia3ft"):
        rec[b] = {bd: round(100 * out[b][bd]["gain"] / out["matilda"][bd]["gain"], 0) for bd in ("2800+", "3000+") if out[b].get(bd)}
    out["recovered_pct"] = rec
    N["baselines"] = out


def sec_engines(dm):
    out = {}
    z, _ = seeded("matilda_lc0zs"); z = attach(z)
    ref = dm[KEY + ["nll"]].rename(columns={"nll": "nll_sf"})
    j = z.merge(ref, on=KEY)
    mk = j["keep_v2"].astype(bool) & (j["split"] == "style_query")
    out["zero_shot_full"] = {"lc0": by_band(j[mk], bands=[b for b in BANDS if b[0] in ("2800+", "3000+")]),
                             "sf": by_band(j[mk], col="nll_sf", bands=[b for b in BANDS if b[0] in ("2800+", "3000+")])}
    # Table 4: engine marginal = twin A (no engine) as reference, on the twin eval rows
    # dumps are named by the engine FEATURES at eval time: SF-trained B is native on sf files,
    # Lc0-trained C is native on lc0 files; the other file of each pair is the zero-shot swap
    A, _ = seeded("twinA"); B, _ = seeded("twinB"); Cc, _ = seeded("twinC_lc0feat")
    Bl, _ = seeded("twinB_lc0feat"); Cl, _ = seeded("twinC")
    def marg(x, nm):
        j = attach(A[KEY + ["nll"]].rename(columns={"nll": "nll_a"}).merge(x[KEY + ["nll"]], on=KEY))
        j = j[j["split"] == "style_query"]
        return by_band(j, ref="nll_a", bands=[b for b in BANDS if b[0] in ("2800-2900", "2900-3000", "3000+", "2800+")])
    out["table4"] = {"sf": marg(B, "B"), "lc0": marg(Cc, "C"), "sf_model_lc0_features": marg(Bl, "Bl"), "lc0_model_sf_features": marg(Cl, "Cl")}
    # SF - Lc0 paired difference CI at 2800+ / 3000+
    j = attach(B[KEY + ["nll"]].rename(columns={"nll": "nll_b"}).merge(Cc[KEY + ["nll"]].rename(columns={"nll": "nll_c"}), on=KEY)
               .merge(A[KEY + ["nll"]].rename(columns={"nll": "nll_a"}), on=KEY))
    j = j[j["split"] == "style_query"]
    diff = {}
    for name, lo, hi in (("2800+", 2800, 9999), ("3000+", 3000, 9999)):
        x = j[band_mask(j, lo, hi)]
        codes, uniq = pd.factorize(x["player"]); An = np.bincount(codes, weights=x["nll_a"]); Bn = np.bincount(codes, weights=x["nll_b"]); Cn = np.bincount(codes, weights=x["nll_c"])
        rng = np.random.default_rng(BOOT_SEED); W = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=REPS)
        g = 100 * ((W @ An - W @ Bn) - (W @ An - W @ Cn)) / (W @ An)
        diff[name] = {"sf_minus_lc0": round(float(100 * ((An.sum() - Bn.sum()) - (An.sum() - Cn.sum())) / An.sum()), 3),
                      "ci": [round(float(np.percentile(g, 2.5)), 2), round(float(np.percentile(g, 97.5)), 2)], "players": int(len(uniq))}
    out["table4_diff"] = diff
    # 2500-2800 engine pair (wave-7-annotated rows)
    e6a, _ = seeded("e6twinA"); e6b, _ = seeded("e6twinB")
    j = attach(e6a[KEY + ["nll", "nll_m3"]].rename(columns={"nll": "nll_a"}).merge(e6b[KEY + ["nll"]], on=KEY))
    out["e6"] = {"engine_vs_m3": by_band(j, bands=[b for b in BANDS if b[0] in ("2500-2600", "2600-2700", "2700-2800", "2500-2800")]),
                 "noengine_vs_m3": by_band(j, col="nll_a", bands=[b for b in BANDS if b[0] in ("2500-2800",)]),
                 "marginal": by_band(j, ref="nll_a", bands=[b for b in BANDS if b[0] in ("2500-2600", "2600-2700", "2700-2800", "2500-2800")])}
    N["engines"] = out


def sec_mechanism(dm, dn):
    """2x2: played the engine's top move x prior's top choice refuted (cp loss >= 100), W vs N;
    plus the renormalized deviation test (engine's top move removed from both models)."""
    j = dm[KEY + ["nll", "lpe", "nll_m3", "player", "elo_self", "keep_v2", "sf_valid_v8", "sf_top1_v8", "m3top_cploss_v8", "clk_self", "blitz"]].merge(
        dn[KEY + ["nll", "lpe"]].rename(columns={"nll": "nll_n", "lpe": "lpe_n"}), on=KEY)
    j = j[j["split"].isin(["style_query", "hi2800_query"]) & j["keep_v2"] & j["blitz"].astype(bool) & (j["elo_self"] >= 2800) & j["sf_valid_v8"].astype(bool)]
    out = {"rows": int(len(j)), "players": int(j["player"].nunique()), "all": gain(j, ref="nll_n"),
           "played_engine_pct": round(100 * float(j["sf_top1_v8"].astype(bool).mean()), 1)}
    refuted = j["m3top_cploss_v8"] >= 100
    played = j["sf_top1_v8"].astype(bool)
    tot = (j["nll_n"] - j["nll"]).sum()
    for pn, pm in (("played_engine", played), ("avoided_engine", ~played)):
        for rn, rm in (("prior_sound", ~refuted), ("prior_refuted", refuted)):
            x = j[pm & rm]
            out[f"{pn}__{rn}"] = {**gain(x, ref="nll_n"), "row_share": round(100 * len(x) / len(j), 1),
                                  "share_of_reduction": round(100 * float((x["nll_n"] - x["nll"]).sum() / tot), 1)}
    out["vs_m3_played_engine"] = gain(j[played]); out["vs_m3_avoided_engine"] = gain(j[~played])
    # renormalized deviation test on rows where the human did not play the engine's move
    x = j[~played & j["lpe"].notna() & j["lpe_n"].notna()].copy()
    for c, l in (("nll", "lpe"), ("nll_n", "lpe_n")):
        x[c + "_renorm"] = x[c] + np.log1p(-np.exp(np.minimum(x[l].values, -1e-7)))
    out["renormalized_deviation"] = gain(x, ref="nll_n_renorm", col="nll_renorm")
    # clock (mover's clock, where recorded)
    ck = {}
    for name, lo, hi in (("<10s", 0, 10), ("10-30s", 10, 30), ("30-60s", 30, 60), (">60s", 60, 1e9)):
        x = j[(j["clk_self"] >= lo) & (j["clk_self"] < hi)]
        if len(x) >= 200:
            ck[name] = {**gain(x, ref="nll_n"), "agreement": round(100 * float(x["sf_top1_v8"].mean()), 1),
                        "total_vs_m3": gain(x, ci=False)["gain"]}
    out["clock"] = ck
    N["mechanism"] = out


def sec_loelo():
    d, fr = seeded("matilda_loelo"); d = attach(d)
    out = {"bands": by_band(d, bands=LO_BANDS), "seeds": seed_spread(fr, lambda f: f["elo_self"] >= 0)}
    out["top1_bands"] = {name: {"m3": round(100 * float(d.loc[band_mask(d, lo, hi), "top1_m3"].mean()), 2),
                                "model": round(100 * float(d.loc[band_mask(d, lo, hi), "top1"].mean()), 2)} for name, lo, hi in LO_BANDS}
    out["top1"] = {"m3": round(100 * float(d["top1_m3"].mean()), 2), "model": round(100 * float(d["top1"].mean()), 2)}
    bg = [v["gain"] for k, v in out["bands"].items() if k != "1000-2500"]
    out["band_min"], out["band_max"] = round(min(bg), 2), round(max(bg), 2)
    s = attach(model("submitted_loelo")); out["submitted"] = by_band(s, bands=LO_BANDS, ci=False)
    N["loelo"] = out


def sec_breakdowns(dm):
    """Supplement: game phase / ply, prior-rank conditioning, move classes, seen-key, game
    overlap, matched protocol; Base stage vs final stage; submitted checkpoint on clean rows."""
    m = MAIN(dm) & BLITZ(dm) & (dm["elo_self"] >= 2500)  # blitz: the paper's primary convention
    out = {}
    out["phase"] = {str(p): by_band(dm[m & (dm["phase"] == p)], bands=[b for b in BANDS if b[0] in ("2500-2800", "2800+")]) for p in (0, 1, 2)}
    plyb = [(1, 10), (10, 20), (20, 30), (30, 40), (40, 60), (60, 80), (80, 120), (120, 400)]
    out["ply"] = {f"{a}-{b}": by_band(dm[m & (dm["ply"] >= a) & (dm["ply"] < b)], bands=[x for x in BANDS if x[0] in ("2500-2800", "2800+")], ci=False) for a, b in plyb}
    out["maia_rank"] = {str(k): by_band(dm[m & (dm["maia_rank"].clip(upper=5) == k)], bands=[x for x in BANDS if x[0] in ("2500-2800", "2800+")]) for k in (1, 2, 3, 4, 5)}
    out["rank_share"] = {str(k): round(100 * float((dm.loc[m & (dm["elo_self"] >= 2800), "maia_rank"].clip(upper=5) == k).mean()), 1) for k in (1, 2, 3, 4, 5)}
    out["outside_share"] = round(100 * float((dm.loc[m, "maia_rank"] == 17).mean()), 2)
    out["outside_top16"] = by_band(dm[m & (dm["maia_rank"] == 17)], bands=[x for x in BANDS if x[0] in ("2500+",)])
    tags = ["quiet_pawn", "castle", "check", "mate", "rook_open", "rook_semiopen", "knight_threat", "knight_fork", "knight_defend"]
    out["move_class"] = {t: {"n": int((m & dm[t].fillna(False).astype(bool)).sum()),
                             **by_band(dm[m & dm[t].fillna(False).astype(bool)], bands=[x for x in BANDS if x[0] in ("2500-2800", "2800+")])} for t in tags if t in dm}
    # class base rates on the clean blitz 2500+ rows (supplement, move-tag provenance) and the highest
    # evaluated rating (supplement, rating-input handling)
    out["class_rate_pct"] = {t: round(100 * float((m & dm[t].fillna(False).astype(bool)).sum()) / int(m.sum()), 3)
                             for t in tags if t in dm}
    out["max_elo_eval"] = int(dm.loc[m, "elo_self"].max())
    pr = json.load(open("data/movehead_cache/elo_response_probe.json"))
    out["elo_probe"] = {pos: {e: {"p_top": v["p_top"], "tv": v["tv_vs_2600"]} for e, v in pr[pos]["by_elo"].items()}
                        for pos in ("opening", "middlegame", "endgame")}
    out["seen_key"] = {k: by_band(dm[m & (dm["seen_key"].fillna(False).astype(bool) == v)], bands=[x for x in BANDS if x[0] in ("2800+", "3000+", "2500+")]) for k, v in (("seen", True), ("unseen", False))}
    out["seen_key_share"] = {name: round(100 * float(dm.loc[m & band_mask(dm, lo, hi), "seen_key"].fillna(False).astype(bool).mean()), 1) for name, lo, hi in BANDS}
    out["game_overlap_free"] = by_band(dm[m & ~dm["game_overlap"].fillna(False).astype(bool)], bands=[x for x in BANDS if x[0] in ("2800+", "3000+", "2500+")])
    out["matched_protocol"] = by_band(dm[m & dm["matched_protocol"].fillna(False).astype(bool)], bands=[x for x in BANDS if x[0] in ("2800+", "3000+", "2500+")])
    bs, _ = seeded("matilda_basestage"); bs = attach(bs)
    out["base_stage"] = by_band(bs[MAIN(bs) & BLITZ(bs)])
    sub = attach(model("submitted")); out["submitted_on_clean"] = by_band(sub[MAIN(sub) & BLITZ(sub)], ci=False)
    par = attach(model("parent")); out["parent_on_clean"] = by_band(par[MAIN(par) & BLITZ(par)], ci=False)
    N["breakdowns"] = out


def sec_analysis_json():
    out = {}
    for k in ("dual_depth", "search_policy"):
        out[k] = {f"s{s}": json.load(open(f"{C}/analysis/{k}_s{s}.json")) for s in range(3) if os.path.exists(f"{C}/analysis/{k}_s{s}.json")}
    dd = out.get("dual_depth", {})
    if dd:
        out["dual_depth_mean"] = {b: {"d21_minus_d14_pp": round(float(np.mean([dd[s]["model"][b]["d21_minus_d14_pp"] for s in dd])), 2),
                                      "n": dd["s0"]["model"][b]["n"]} for b in dd["s0"]["model"]}
        out["dual_depth_mean"]["median_abs_cp_delta_note"] = "mean |dcp| is dominated by mate scores; see supplement"
    # Cluster: rebuttal/chrono_split.py on the final model (e1w_W) and the no-engine model (e1w_N), 3 seeds each.
    # Matilda's numbers average its own three seeds only (the no-engine runs are reported separately).
    ch = json.load(open(f"{C}/analysis/chrono_split.json"))
    W = [v for k, v in ch.items() if "/e1w_W_s" in k]; Nn = [v for k, v in ch.items() if "/e1w_N_s" in k]
    assert len(W) == 3, list(ch)
    out["chrono"] = {"seen_gain": round(float(np.mean([v["seen_in_base"]["gain_pct"] for v in W])), 2),
                     "unseen_gain": round(float(np.mean([v["unseen"]["gain_pct"] for v in W])), 2),
                     "seen_players": W[0]["seen_in_base"]["players"], "unseen_players": W[0]["unseen"]["players"],
                     "noengine_seen_gain": round(float(np.mean([v["seen_in_base"]["gain_pct"] for v in Nn])), 2) if Nn else None,
                     "noengine_unseen_gain": round(float(np.mean([v["unseen"]["gain_pct"] for v in Nn])), 2) if Nn else None}
    sp = out.get("search_policy", {})
    if sp:
        h = [sp[k]["headline_at_half_d14_budget"] for k in sorted(sp)]
        gc = [sp[k]["gain_capture_at_half_cost"] for k in sorted(sp)]
        out["search_policy_mean"] = {
            "captured_pct": round(float(np.mean([x["captured_pct"] for x in gc])), 1),
            "chord_captured_pct": round(float(np.mean([x["chord_captured_pct"] for x in gc])), 1),
            "policy_vs_chord_pct": round(float(np.mean([x["policy_vs_chord_pct"] for x in h])), 2),
            "policy_vs_chord_ci_s0": [float(v) for v in h[0]["policy_vs_chord_pct_ci95"]],
            "test_rows": sp["s0"]["n_test_rows"], "test_players": sp["s0"]["n_test_players"],
            "cost_ratio": sp["s0"]["cost_ratio"]["measured"], "cost_ratio_ci": [float(v) for v in sp["s0"]["cost_ratio"]["receipt"]["ratio_ci95"]]}
    N["analysis"] = out


def sec_frontier():
    """Lc0 node budget: the Lc0-trained engine pair (C) scored zero-shot with Lc0 features at
    100 / 800 / 3,200 (/ 12,800 at 3000+) nodes, vs the Stockfish-trained pair (B) on Stockfish
    features, as engine marginals over the no-engine pair (A); plus the paired Lc0 - SF CI."""
    A, _ = seeded("twinA"); Bsf, _ = seeded("twinB")
    out = {}
    for tag, budgets, band in (("2800+", ("n100", "n800", "n3200"), (2800, 9999)),
                              ("3000+", ("n100", "n800", "n3200", "n12800"), (3000, 9999))):
        r = {}
        for nb in budgets:
            pre = f"lc0fC_{nb}" if tag == "2800+" else f"lc0f3kC_{nb}"
            try:
                Cn, _ = seeded(pre)
            except FileNotFoundError:
                continue
            j = attach(A[KEY + ["nll"]].rename(columns={"nll": "nll_a"})
                       .merge(Cn[KEY + ["nll"]].rename(columns={"nll": "nll_c"}), on=KEY)
                       .merge(Bsf[KEY + ["nll"]].rename(columns={"nll": "nll_b"}), on=KEY))
            j = j[(j["split"] == "style_query") & band_mask(j, *band)]
            if len(j) < 200:
                continue
            g_c = gain(j, ref="nll_a", col="nll_c", ci=False)
            codes, uniq = pd.factorize(j["player"]); An = np.bincount(codes, weights=j["nll_a"])
            Bn = np.bincount(codes, weights=j["nll_b"]); Cn_ = np.bincount(codes, weights=j["nll_c"])
            rng = np.random.default_rng(BOOT_SEED); W = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=REPS)
            d = 100 * ((W @ An - W @ Cn_) - (W @ An - W @ Bn)) / (W @ An)
            r[nb] = {"lc0_marginal": g_c["gain"], "n": g_c["n"], "players": g_c["players"],
                     "lc0_minus_sf": round(float(100 * ((An.sum() - Cn_.sum()) - (An.sum() - Bn.sum())) / An.sum()), 2),
                     "ci": [round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2)]}
        out[tag] = r
    N["frontier"] = out


def sec_go():
    """Go is unaffected by the chess account audit: its numbers are read from the Go pipeline's
    own artifacts (recomputable with go_pipeline/eval/compute_metrics.py), plus the KataGo
    human-blend baseline."""
    G = "../go_pipeline/data"
    out = {}
    # history-aware prior (KataGo human net with pre-root move history): the *_hist caches
    for era, d in (("kgs", "rerank"), ("pro2025", "rerank_pro"), ("pro2014", "rerank_pro_pre")):
        assert os.path.exists(f"{G}/{d}_hist/eval/metrics.json") or era == "kgs", d
        d = d + "_hist" if os.path.exists(f"{G}/{d}_hist/eval/metrics.json") else d
        e = {"cache": d}
        for f in ("metrics", "decomp", "robustness_disjoint", "human_blend", "summary"):
            fp = f"{G}/{d}/eval/{f}.json"
            if os.path.exists(fp):
                e[f] = json.load(open(fp))
        # derived: identity (personal vs generic, % NLL) per band, and seed means of the marginal
        der = {}
        for b, x in e.get("metrics", {}).get("bands", {}).items():
            if "generic_vs_prior_pct" in x and "personal_vs_prior_pct" in x:
                g = x["prior_nll"] * (1 - x["generic_vs_prior_pct"] / 100)
                pn = x["prior_nll"] * (1 - x["personal_vs_prior_pct"] / 100)
                der[b] = {"identity_pct": round(100 * (g - pn) / g, 2)}
        sm = e.get("summary", {}).get("seeds_marginal_mean_sd")
        if sm:
            der["seed_mean_marginal"] = round(sm[0], 2)
        for b in ("mid", "claim"):  # KGS: one summary per band
            bs = e.get("summary", {}).get(b, {}).get("seeds_marginal_mean_sd")
            if bs:
                der.setdefault(b, {})["seed_mean_marginal"] = round(bs[0], 2)
        dc = e.get("summary", {}).get("decomp", {}).get("lead_loss>=1.0")
        if dc:
            der["avoid_refuted_pct"] = round(100 * dc["avoid_rate_when_refuted"])
            der["avoid_not_pct"] = round(100 * dc["avoid_rate_when_not"])
        hb = e.get("summary", {}).get("human_blend_katago_default", {}).get("diffs", {})
        if "hb_visits_vs_hb_prior" in hb:  # positive = how much worse the blend is than its own network
            der["blend_loss_vs_own_net_pct"] = round(-hb["hb_visits_vs_hb_prior"]["nll_reduction_pct"], 2)
        e["derived"] = der
        out[era] = e
    N["go"] = out


def sec_search_alloc():
    """Search-allocation probe (camera/search_alloc_pass.py -> search_alloc_fit.py): summaries of
    the binary (no search vs full), top-k ladder and Lc0 node-budget settings, and the measured
    top-k search costs (eval/measure_topk_cost.py)."""
    a = json.load(open(f"{C}/analysis/search_alloc.json"))
    cst = a["cost_source"]
    out = {"rows": a["rows"], "players": a["players"],
           "cost": {k: {"rel": v["rel_cost"], "ci": v["rel_cost_ci95"]} for k, v in cst["cost"].items()},
           "cost_n": cst["n"], "noise_identical_pct": cst["noise"]["identical_results_pct"]}
    # fixed top-k everywhere: share of the full (16-candidate) gain, all rows and 2800+
    for st, key in (("ladder", "topk_capture"), ("ladder_2800", "topk_capture_2800")):
        fx = dict(zip(a[st]["options"], a[st]["summary"]["fixed"]))
        out[key] = {k: round(100 * (fx["none"] - fx[k]) / (fx["none"] - fx["16"]), 1) for k in ("1", "2", "4", "8")}
    fb = a["binary"]["summary"]["fixed"]
    out["full_search_gain_pct"] = round(100 * (fb[0] - fb[1]) / fb[0], 2)
    lc = a["lc0_cost_source"]
    out["lc0_cost"] = {k: {"rel": v["rel_cost"], "ci": v["rel_cost_ci95"]} for k, v in lc["cost"].items()}
    out["lc0_cost_n"] = lc["n"]
    for st in ("binary", "ladder", "ladder_2800", "lc0"):
        sm = a[st]["summary"]
        out[st] = {"n_test": sm["n_test_mean"], "players_test": sm["players_test_mean"], "chord_nll": sm["chord"],
                   "fixed_nll": dict(zip(a[st]["options"], sm["fixed"]))}
        for pol in ("ridge", "gbm", "post_search", "expected", "realized"):
            if pol in sm:
                x = sm[pol]
                out[st][pol] = {"vs_chord_pct": x["vs_chord_pct"], "vs_chord_ci": x["vs_chord_ci_s0"],
                                "vs_chord_range": x["vs_chord_range"], "captured_pct": x["captured_pct"],
                                "cost_to_match_full": x["cost_to_match_full"], "nll": x["nll_at_budget"]}
        if st in ("lc0", "ladder_2800"):
            out[st]["rows"] = a[st]["rows"]; out[st]["players_all"] = a[st]["players"]
    N["search_alloc"] = out


def sec_replication():
    """Prospective replication on Lichess games from June-November 2026 (after the benchmark
    window), scored with the frozen camera-ready checkpoints. Computed on the cluster by
    rebuttal/replication/rp_analyze.py with this file's conventions (seed-mean per-row NLL,
    player bootstrap 2,000 reps seed 23, blitz rule, mover-rating bands)."""
    p = f"{C}/analysis/replication.json"
    if os.path.exists(p):
        r = json.load(open(p))
        assert r.get("split") == "rp_query" and not r.get("partial") and len(r["months"]) == 6, "paper cites the six-month run only"
        r["accounts"].pop("titled_open", None)
        r.get("top3k_concentration", {}).pop("top3_accounts", None)   # no account names in public numbers
        N["replication"] = r


def sec_otb():
    """Over-the-board games (Lichess broadcast database, elite rapid/blitz 2024-2026), scored with
    the frozen camera-ready checkpoints at the approved FIDE-to-Lichess rating map and +/-100,
    +/-200 offsets. Computed on the cluster by otb/otb_summarize.py with this file's conventions
    (seed-mean per-row NLL, player bootstrap 2,000 reps seed 23, bands >= 200 rows); the rating
    map's fit is otb/otb_linkage.py's conversion.json (release/reproduce/otb.md)."""
    out = {}
    for name, f in (("scores", "otb.json"), ("conversion", "otb_conversion.json"), ("data", "otb_data.json")):
        p = f"{C}/analysis/{f}"
        if os.path.exists(p):
            out[name] = json.load(open(p))
    if out:
        N["otb"] = out


def sec_m79():
    """Item 3 of the camera-ready audit: the recipe with Maia-3 79M as the frozen prior
    (rebuttal/m79/, release/reproduce/maia3_79m.md). Per-row m79_s*/m79_noengine_s* carry the
    79M prior as nll_m3. Reported on blitz main-benchmark rows that both priors scored:
    gain over Maia-3 79M, the engine marginal (with vs without engine features, both on 79M),
    and the 23M-based Matilda on the same rows (gain over its own prior, its own engine marginal,
    and absolute NLL). The 79M parent is base_h8_tc with he.0 re-initialized (make_parent_m79.py)."""
    if not all(os.path.exists(f"{C}/perrow/{p}_s{s}.parquet") for p in ("m79", "m79_noengine") for s in range(3)):
        return
    w, wfr = seeded("m79"); n, _ = seeded("m79_noengine", cols=("nll",))
    m23, _ = seeded("matilda", cols=("nll", "nll_m3"))
    n23, _ = seeded("noengine", cols=("nll",))
    d = w.merge(n.rename(columns={"nll": "nll_n79"}), on=KEY, how="inner")
    d = d.merge(m23.rename(columns={"nll": "nll_23", "nll_m3": "nll_m3_23"}), on=KEY, how="inner")
    d = d.merge(n23.rename(columns={"nll": "nll_n23"}), on=KEY, how="inner")
    d = attach(d); m = MAIN(d) & BLITZ(d)
    out = {"rows_matched": int(m.sum()),
           "vs_m79": by_band(d[m], ref="nll_m3", col="nll"),
           "noengine_vs_m79": by_band(d[m], ref="nll_m3", col="nll_n79"),
           "engine_marginal": by_band(d[m], ref="nll_n79", col="nll"),
           "m23_vs_m23": by_band(d[m], ref="nll_m3_23", col="nll_23", ci=False),
           "m79prior_vs_m23prior": by_band(d[m], ref="nll_m3_23", col="nll_m3"),
           "m79_vs_m23prior": by_band(d[m], ref="nll_m3_23", col="nll"),
           "m79_vs_m23matilda": by_band(d[m], ref="nll_23", col="nll"),
           "m23_engine_marginal": by_band(d[m], ref="nll_n23", col="nll_23"),
           "seeds": {name: seed_spread(wfr, lambda f, lo=lo, hi=hi: MAIN(f) & BLITZ(f) & band_mask(f, lo, hi))
                     for name, lo, hi in BANDS if name in ("2500-2800", "2800+", "3000+")}}
    h = d[(d["split"] == "hi3k_query") & d["keep_v2"]]
    if len(h):
        out["hi3k"] = {"vs_m79": gain(h, ref="nll_m3", col="nll"), "engine_marginal": gain(h, ref="nll_n79", col="nll")}
    pc = f"{C}/analysis/m79_prior_check.json"
    if os.path.exists(pc):
        out["prior_check"] = json.load(open(pc))
        # Maia-3 23M top-1 as a share of Maia-3 79M's (blitz), quoted in Section 4.2
        out["top1_ratio_pct"] = {b: round(100 * c["m23"]["top1"] / c["m79"]["top1"], 1)
                                 for b, c in out["prior_check"].items() if b.endswith("blitz")}
    N["m79"] = out


# --------------------------------------------------------------------------- tex macros
def sec_famous():
    """arXiv-only appendix "Ten champions": per-champion gains over Maia-3 23M on the chessgames.com
    collections (fast and classical games), from famous/fm_summarize.py on the cluster (aggregates only;
    the game records are not redistributed). Game-level bootstrap CIs."""
    f = json.load(open(f"{C}/analysis/famous.json"))
    N["famous"] = {k: v for k, v in f.items() if k != "_clean"}
    N["famous"]["clean"] = {k: {"kept_games": v.get("kept_games"), "games_in_file": v.get("games_in_file"),
                                "decisions_fast": v.get("decisions", {}).get("fast"),
                                "decisions_classical": v.get("decisions", {}).get("classical"),
                                "years": v.get("years")} for k, v in f["_clean"].items() if not k.startswith("_")}
    N["famous"]["clean_pooled"] = f["_clean"].get("_pooled", {})
    # Matilda on the Maia-3 79M prior (famous/fm79_summarize.py; same rows, reference and bootstrap):
    # new fields only (matilda79, top1_matilda79; pooled m3_79m, matilda79_vs_m3_79m, top-1 rates)
    p79 = f"{C}/analysis/famous_m79.json"
    if os.path.exists(p79):
        m79 = json.load(open(p79))
        assert m79.get("_check_23m_cells_match_fm_summary"), "famous_m79.json: 23M cells differ from famous.json"
        for pl, cells in m79.items():
            if pl.startswith("_") and pl != "_pooled":
                continue
            for gt, c in cells.items():
                dst = N["famous"].setdefault(pl, {}).setdefault(gt, {})
                for k, v in c.items():
                    if k not in dst:
                        dst[k] = v
                    else:
                        assert dst[k] == v, f"famous_m79.json: {pl} {gt} {k} differs from famous.json"
        N["famous"]["m79_engine_overlap"] = m79.get("_engine_overlap", {})


def sec_style():
    """Personalization on the final model: style vectors trained with Matilda frozen.
    identity = personal vs generic (row-0) vector on the same rows; personal vs Maia-3 is the
    main table's personalized column. Blitz, clean rows, seeds averaged."""
    cols = ("nll", "top1", "nll_m3", "top1_m3", "nll_generic", "top1_generic", "nll_personal", "top1_personal")
    d, fr = seeded("style", cols=cols)
    d = attach(d); m = MAIN(d) & BLITZ(d)
    out = {"identity_blitz": by_band(d[m], ref="nll_generic", col="nll_personal"),
           "identity_blitz_seeds": {name: seed_spread(fr, lambda f, lo=lo, hi=hi: MAIN(f) & BLITZ(f) & band_mask(f, lo, hi), ref="nll_generic", col="nll_personal")
                                    for name, lo, hi in BANDS},
           "personal_vs_m3_blitz": by_band(d[m], ref="nll_m3", col="nll_personal"),
           "generic_vs_m3_blitz": by_band(d[m], ref="nll_m3", col="nll_generic", ci=False),
           "top1_blitz": {}}
    for name, lo, hi in BANDS:
        x = d[m & band_mask(d, lo, hi)]
        if len(x) >= 200:
            lo_, hi_ = boot_diff(x["player"].values, x["top1_personal"].values, x["top1_generic"].values)
            out["top1_blitz"][name] = {"m3": round(100 * float(x["top1_m3"].mean()), 2),
                                       "generic": round(100 * float(x["top1_generic"].mean()), 2),
                                       "personal": round(100 * float(x["top1_personal"].mean()), 2),
                                       "identity_diff_ci": [round(lo_, 2), round(hi_, 2)]}
    # ---- famous-player case studies (publicly attributed accounts; all rows, both time controls)
    FAMOUS = [("Magnus Carlsen", "DrNykterstein"), ("Alireza Firouzja", "alireza2003"),
              ("Daniil Dubov", "Vladimirovich9000"), ("Sergei Zhigalko", "Zhigalko_Sergei"),
              ("Hovhannes Gabuzyan", "GABUZYAN_CHESSMOOD")]  # Msb2: no rows in the camera benchmark
    ne, _ = seeded("noengine"); bs, _ = seeded("matilda_basestage"); mt, _ = seeded("matilda")
    # model columns on every held-out split incl. the earlier 3000+ window (hi3k_query, corrected
    # prior); the personal vector was scored on style_query + hi2800_query only
    j = attach(mt[KEY + ["nll", "nll_m3"]].rename(columns={"nll": "nll_matilda"}))
    for nm, x in (("noengine", ne), ("base", bs)):
        j = j.merge(x[KEY + ["nll"]].rename(columns={"nll": "nll_" + nm}), on=KEY, how="left")
    j = j.merge(d[KEY + ["nll_personal", "nll"]].rename(columns={"nll": "nll_generic"}), on=KEY, how="left")
    j = j[j["split"].isin(["style_query", "hi2800_query", "hi3k_query"]) & j["keep_v2"]]
    fam = {}
    for real, acct in FAMOUS:
        x = j[j["player"] == acct]
        if len(x) == 0:
            fam[acct] = {"name": real, "n": 0}
            continue
        g_ = lambda c: round(float(100 * (x["nll_m3"].sum() - x[c].sum()) / x["nll_m3"].sum()), 2)
        fam[acct] = {"name": real, "n": int(len(x)), "clean": bool(x["keep_v2"].all()),
                     "elo": int(round(x["elo_self"].mean())), "noengine": g_("nll_noengine"),
                     "base": g_("nll_base"), "matilda": g_("nll_matilda")}
        y = x[x["nll_personal"].notna()]
        if len(y) >= 100:  # identity on the rows the personal vector was scored on
            fam[acct]["identity"] = round(float(100 * (y["nll_generic"].sum() - y["nll_personal"].sum()) / y["nll_generic"].sum()), 2)
            fam[acct]["identity_n"] = int(len(y))
    out["famous"] = fam
    # ---- post-hoc club vectors and k-shot (self-contained dumps: pid / elo / time control)
    PHC = ("nll", "top1", "nll_generic", "top1_generic", "nll_m3", "top1_m3", "pid", "elo", "tc_base", "tc_inc")
    def ph(prefix):
        if not all(os.path.exists(f"{C}/perrow/{prefix}_s{s}.parquet") for s in range(3)):
            return None
        x, _ = seeded(prefix, cols=PHC)
        x["player"] = x["pid"].round().astype(np.int64); x["elo_self"] = x["elo"]
        x["blitz"] = (x["tc_base"] + 40 * x["tc_inc"]) < 480
        return x
    full = ph("ph_full")
    if full is not None:
        out["club_identity"] = by_band(full, bands=LO_BANDS, ref="nll_generic", col="nll")
        out["club_identity_blitz"] = by_band(full[full["blitz"]], bands=LO_BANDS, ref="nll_generic", col="nll")
        out["club_matilda_vs_m3"] = by_band(full, bands=LO_BANDS, ref="nll_m3", col="nll_generic", ci=False)
    for init in ("zero", "proto"):
        curve = {}
        for k in ((0, 10, 50, 100, 500) if init == "proto" else (10, 50, 100, 500)):
            x = ph(f"ph_k{k}" if init == "zero" else f"ph_proto_k{k}")
            if x is not None:
                curve[str(k)] = gain(x, ref="nll_generic", col="nll")
        if curve:
            out[f"kshot_{init}"] = curve
    z = out.get("kshot_zero", {})
    ks = sorted(int(k) for k in z)
    for a, b in zip(ks, ks[1:]):
        ga, gb = z[str(a)]["gain"], z[str(b)]["gain"]
        if ga < 0 <= gb:
            out["kshot_break_even_k"] = int(round(a + (b - a) * (-ga) / (gb - ga), -1))
    pr = f"{C}/analysis/style_probe.json"
    if os.path.exists(pr):
        P = json.load(open(pr))
        out["probe"] = {r: {**P[r]["mean"], "seeds": [P[r][f"s{s}"]["r2"] for s in range(3)],
                            "n": P[r]["s0"]["n"], "top4_var": P[r]["s0"]["spectrum"]["top4"]}
                        for r in ("token", "club") if P[r].get("mean")}
    N.setdefault("style", {}).update(out)


def sec_sa56_e2e():
    """End-to-end search allocation with live, timed Stockfish (rebuttal/searchalloc/e2e_live.py),
    3 seeds x 3,000 held-out positions: per-position policy vs the best fixed mixture of depths at
    the policy's measured cost (the "envelope"), vs the weaker none/depth-14 mixture, and each
    fixed depth vs depth 14. Per-seed values; `mean` averages the seeds."""
    E = [json.load(open(f"{C}/analysis/sa56_e2e_s{s}.json")) for s in range(3)]
    out = {"positions_per_seed": E[0]["n_live"], "players_per_seed": E[0]["n_players_B"]}
    for s, e in enumerate(E):
        h = e["headline"]
        out[f"s{s}"] = {"policy_sec": h["policy_sec"], "captured_pct": h["captured_pct_of_d14_gain"],
                        "vs_envelope": {"pct": h["policy_vs_envelope_pct"], "ci": h["policy_vs_envelope_ci95"]},
                        "vs_mix": {"pct": h["policy_vs_mix_pct"], "ci": h["ci95"]},
                        "envelope_deeper_share_pct": round(100 * h["envelope_weight_on_deeper"], 1),
                        "share_pct": {k: round(100 * v, 1) for k, v in h["share"].items()},
                        "vs_d14": {k: {"pct": v["pct"], "ci": v["ci95"]} for k, v in e["fixed_vs_d14"].items()}}
    out["mean"] = {"policy_sec": round(float(np.mean([e["headline"]["policy_sec"] for e in E])), 3),
                   "captured_pct": round(float(np.mean([e["headline"]["captured_pct_of_d14_gain"] for e in E])), 1),
                   "vs_envelope_pct": round(float(np.mean([e["headline"]["policy_vs_envelope_pct"] for e in E])), 2),
                   "vs_mix_pct": round(float(np.mean([e["headline"]["policy_vs_mix_pct"] for e in E])), 2),
                   "sec": {k: round(float(np.mean([e["measured_sec_per_arm"][k]["mean"] for e in E])), 3) for k in E[0]["measured_sec_per_arm"]}}
    N["sa56_e2e"] = out


def sec_search_grid():
    """Depth x top-k x time search grid (rebuttal/searchgrid/: sg_select*.py -> sg_search.py ->
    sg_score.py -> sg_analyze.py): every setting actually searched and timed on the same held-out
    positions. Per model and setting: NLL, top-1, measured seconds, gain vs no search and vs the
    production setting (depth 14, all 16 candidates) with player-bootstrap CIs, and whether the
    setting lies on the best accuracy-vs-compute frontier (lower convex envelope); the same per
    Elo band and ply bin."""
    g = json.load(open(f"{C}/analysis/search_grid.json"))
    key = lambda s: {"t0.05_k16": "t50ms", "t0.2_k16": "t200ms", "t0.5_k16": "t500ms", "t2.0_k16": "t2000ms"}.get(s, s.replace("_", ""))
    out = {"positions": g["n_positions"], "players": g["n_players"],
           "sec": {key(s): {"mean": v["mean"], "median": v["median"], "p90": v["p90"], "depth": v["mean_depth"]} for s, v in g["measured_sec"].items()}}
    for model, M in g["models"].items():
        fr = set(M["frontier"])
        o = {"seeds": M["seeds"], "frontier_size": len(fr),
             # categorical facts the text states, recomputed here so a rerun cannot silently contradict them
             "frontier_only_all16": int(all(f == "none" or f.endswith("_k16") for f in fr)),
             "frontier_deepest": max([int(f[1:].split("_")[0]) for f in fr if f.startswith("d")] or [0]),
             "frontier_topk_count": sum(1 for f in fr if f.startswith("d") and not f.endswith("_k16"))}
        for s, v in M["all"].items():
            o[key(s)] = {"nll": v["nll"], "top1": v["top1"], "on_frontier": int(s in fr),
                         **({"vs_none": {"pct": v["vs_none_pct"], "ci": v["vs_none_ci"]}} if "vs_none_pct" in v else {}),
                         **({"vs_d14": {"pct": v["vs_d14_pct"], "ci": v["vs_d14_ci"]}} if "vs_d14_pct" in v else {})}
        for col in ("band", "plybin"):
            o["by_" + col] = {lv: {key(s): {"nll": t["nll"], "on_frontier": int(s in set(x["frontier"])),
                                            **({"vs_d14_pct": round(100 * (x["table"]["d14_k16"]["nll"] - t["nll"]) / x["table"]["d14_k16"]["nll"], 2)}
                                               if "d14_k16" in x["table"] else {})}
                                   for s, t in x["table"].items()}
                              | {"positions": x["n_positions"], "players": x["n_players"]} for lv, x in M.get("by_" + col, {}).items()}
        out[model] = o
    N["search_grid"] = out


def sec_search_depth():
    """Depth ladder with a depth-aware model (rebuttal/searchalloc/: depth_scale.py -> summarize.py).
    full: every strict-clean main-benchmark row annotated at depths 6/10/14/21, final model and the
    depth-aware fine-tune (3 seeds, per-row NLL averaged over seeds before slicing); deep: the
    stratified depth-28 subsample (half plies <= 30). Per slice: n, players, % change vs depth 14
    (positive = deeper is better) with player-bootstrap CIs; fine ply bins, clock buckets,
    seen/novel x early ply and a ply x Elo grid (cells with < 20 players flagged)."""
    def gv(x):
        return {"pct": x["gain"], **({"ci": x["ci"]} if "ci" in x else {}), "n": x["n"], "players": x["players"]}
    out = {}
    for tag, f in (("full", "sa56_depth_scale_summary.json"), ("deep", "sa56_depth_deep_summary.json")):
        p = f"{C}/analysis/{f}"
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        a = r["all"]
        o = {"rows": r["n_rows"], "players": r["players"], "seeds": r["seeds"],
             "nll_orig": {k[5:]: v for k, v in a["mean_nll"].items() if k.startswith("orig_")},
             "nll_depth": {k[6:]: v for k, v in a["mean_nll"].items() if k.startswith("depth_")}}
        for mdl, key in (("depth", "deeper_vs_d14_depth_model"), ("orig", "deeper_vs_d14_orig_model")):
            o[f"vs_d14_{mdl}"] = {k: gv(v) for k, v in a[key].items()}
        o["depth_vs_orig_same_evidence"] = {k: gv(v) for k, v in a["depth_vs_orig_same_evidence"].items()}
        F = r["fine"]
        o["ply"] = {b: {k: gv(v) for k, v in c.items() if k.endswith(("_depth", "_orig")) and isinstance(v, dict) and "gain" in v}
                         | {"n": c["n"], "players": c["players"]} for b, c in F["ply"].items()}
        o["clock"] = {b: {k: gv(v) for k, v in c.items() if isinstance(v, dict) and "gain" in v} | {"n": c["n"]} for b, c in F.get("clock", {}).items()}
        o["seen_x_ply"] = {b: {k: gv(v) for k, v in c.items() if isinstance(v, dict) and "gain" in v} | {"n": c["n"]} for b, c in F.get("seen_x_ply", {}).items()}
        o["ply_x_elo"] = {b: {k: gv(v) for k, v in c.items() if isinstance(v, dict) and "gain" in v}
                          | {"n": c["n"], "players": c["players"], "few_players": int(c["few_players"])} for b, c in F.get("ply_x_elo", {}).items()}
        out[tag] = o
    N["search_depth"] = out


def macro_name(path):
    s = re.sub(r"[^A-Za-z0-9]+", " ", path).title().replace(" ", "")
    for d, w in zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]):
        s = s.replace(d, w)
    return "N" + s


def write_tex(tree, path):
    lines = ["% generated by camera/make_numbers.py -- do not edit"]
    def walk(t, p):
        if isinstance(t, dict):
            for k, v in t.items():
                walk(v, f"{p} {k}")
        elif isinstance(t, (int, float)) and not isinstance(t, bool):
            if p.split()[-1] in ("gain", "r2", "shuffled_control", "nll_reduction_pct", "marginal", "pct", "eng_vs_prior", "noeng_vs_prior") and isinstance(t, float):
                v = f"{t:.2f}".replace("-0.00", "0.00")   # gains and R^2 always two decimals (0.10, not 0.1)
            elif isinstance(t, int) or float(t).is_integer():
                v = f"{int(t):,}".replace(",", "{,}")   # {,}: no extra space after the comma in math mode
            elif round(t, 1) == round(t, 2):
                v = f"{t:.1f}"
            else:
                v = f"{t:.2f}" if abs(t) < 100 else f"{t:.1f}"
            lines.append(f"\\newcommand{{\\{macro_name(p)}}}{{{v}}}")
        elif isinstance(t, list) and len(t) == 2 and all(isinstance(x, float) for x in t):
            lines.append(f"\\newcommand{{\\{macro_name(p)}}}{{[{t[0]:.2f}, {t[1]:.2f}]}}".replace("-0.00", "0.00"))
    walk(tree, "")
    open(path, "w").write("\n".join(lines) + "\n")
    return len(lines) - 1


if __name__ == "__main__":
    only = set(sys.argv[1:])
    run = lambda name: not only or name in only
    if only and os.path.exists(f"{C}/numbers.json"):  # partial run: update those sections, keep the rest
        N.update(json.load(open(f"{C}/numbers.json")))
    if run("audit"):
        sec_audit()
    dm = sec_main()
    dn = sec_control(dm) if run("control") or run("mechanism") else None
    if run("baselines"):
        sec_baselines(dm)
    if run("engines"):
        sec_engines(dm)
    if run("mechanism"):
        sec_mechanism(dm, dn)
    if run("loelo"):
        sec_loelo()
    if run("breakdowns"):
        sec_breakdowns(dm)
    if run("analysis"):
        sec_analysis_json()
    if run("go"):
        sec_go()
    if run("frontier"):
        sec_frontier()
    if run("search_alloc") and os.path.exists(f"{C}/analysis/search_alloc.json"):
        sec_search_alloc()
    if run("search_grid") and os.path.exists(f"{C}/analysis/search_grid.json"):
        sec_search_grid()
    if run("sa56_e2e") and os.path.exists(f"{C}/analysis/sa56_e2e_s0.json"):
        sec_sa56_e2e()
    if run("search_depth") and os.path.exists(f"{C}/analysis/sa56_depth_scale_summary.json"):
        sec_search_depth()
    if run("style"):
        sec_style()
    if run("m79"):
        sec_m79()
    if run("replication"):
        sec_replication()
    if run("otb"):
        sec_otb()
    if run("famous") and os.path.exists(f"{C}/analysis/famous.json"):
        sec_famous()
    N["_provenance"] = {"rows_sha1": hashlib.sha1(open(f"{C}/benchmark/rows.parquet", "rb").read()).hexdigest()[:12],
                        "models": json.load(open(f"{C}/perrow/models.json")).keys().__len__(),
                        "conventions": __doc__.split("Conventions")[1].split("  .venv")[0].strip()}
    json.dump(N, open(f"{C}/numbers.json", "w"), indent=1)
    k = write_tex(N, f"{C}/numbers.tex")
    print(f"numbers.json written; {k} macros", flush=True)
