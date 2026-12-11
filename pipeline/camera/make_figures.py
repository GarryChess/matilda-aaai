"""Every chess figure of the camera-ready supplement, from the camera bundle.

Inputs: the same bundle as make_numbers.py (pipeline/data/camera/): numbers.json for every value
it already holds, perrow/<model>.parquet joined to benchmark rows for what it lacks (CI bands,
per-band slices), analysis/search_policy_s*.json. Conventions, row joins, gain() and the
player bootstrap (2,000 reps, seed 23) are imported from make_numbers.py, so every point
and interval here is computed exactly as the numbers the text quotes.

Rows: strict-clean (keep_v2) main benchmark (style_query + hi2800_query). The breakdown and
mechanism figures use the same row selection as numbers.json's `breakdowns` / `mechanism`
sections, which are blitz (the paper's primary convention), and asserts every point against it;
--all-tc draws all time controls instead (asserts off). gm_bands uses blitz, as the main table does.

Outputs (paper/aaai/figures/cam_<name>.png; the July files stay until the text switches):
  cam_ply_curves, cam_rank_conditioning, cam_move_classes, cam_engine_split, cam_clock,
  cam_search_policy_pareto, cam_gm_bands
Personalization figures (identity_vs_elo, kshot_curve, famous_players, famous_style_space,
disentanglement_v2, style_space_overlay) and the identity series of ply_curves / move_classes /
gm_bands wait for perrow/style_s{0,1,2}.parquet (nll_generic, nll_personal): skipped while absent.
Go figures are not touched (Go is unaffected by the chess account audit).

  .venv/bin/python camera/make_figures.py [--all-tc]          (from pipeline/)
"""
from __future__ import annotations

import argparse, json, os, sys

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_numbers as mn  # noqa: E402  (loads the benchmark rows at import)
from make_numbers import KEY, C, MAIN, BLITZ, attach, seeded, gain, band_mask  # noqa: E402

OUT = "../paper/aaai/figures"
BLUE, GREEN, GRAY, LIGHT = "#2B5D95", "#2E8B57", "#8A94A1", "#7FA5CB"
INK = "#1A1A1A"
DPI = 300
NUM = json.load(open(f"{C}/numbers.json"))
STYLE_SEEDS = [f"{C}/perrow/style_s{s}.parquet" for s in range(3)]
HAVE_STYLE = all(os.path.exists(p) for p in STYLE_SEEDS)
TWO_BANDS = [("2500-2800", 2500, 2800, LIGHT, "s--"), ("2800+", 2800, 9999, BLUE, "o-")]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8})


def save(fig, name):
    fig.tight_layout()
    p = f"{OUT}/cam_{name}.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    print(f"wrote {p}", flush=True)


def style(ax, zero="h"):
    if zero:
        (ax.axhline if zero == "h" else ax.axvline)(0, color="k", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def check(fig_val, ref, what, tol=0.002):
    """A figure point recomputed from perrow must equal the number numbers.json holds."""
    if ref is None:
        return
    assert abs(fig_val - ref) <= tol, f"{what}: figure {fig_val} != numbers.json {ref}"


def err(v):
    """(point, [lo, hi]) -> yerr pair for matplotlib."""
    return [[v["gain"] - v["ci"][0]], [v["ci"][1] - v["gain"]]]


# --------------------------------------------------------------------------- data
def load(blitz):
    dm, _ = seeded("matilda", cols=("nll", "top1", "nll_m3", "top1_m3", "lpe"))
    dm = attach(dm)
    dn, _ = seeded("noengine", cols=("nll", "lpe"))
    sel = MAIN(dm) & (BLITZ(dm) if blitz else True)
    return dm, dn, sel


def style_rows():
    """Identity series source: per-row generic / personal NLL of the style model, averaged over
    seeds (make_numbers.seeded convention). None until perrow/style_s{0,1,2}.parquet exist."""
    if not HAVE_STYLE:
        return None
    s, _ = seeded("style", cols=("nll_generic", "nll_personal", "nll_m3"))
    return attach(s)


def identity_series(mask_fn):
    """Second series for slice figures: identity gain = personal vs generic on the slice."""
    s = style_rows()
    if s is None:
        return None
    return lambda: gain(s, ref="nll_generic", col="nll_personal", mask=mask_fn(s))


# --------------------------------------------------------------------------- 1. ply
PLY = [(1, 10, "<10"), (10, 20, "10-19"), (20, 30, "20-29"), (30, 40, "30-39"), (40, 60, "40-59"),
       (60, 80, "60-79"), (80, 120, "80-119"), (120, 400, "120+")]


def fig_ply(dm, sel, blitz):
    ref = NUM["breakdowns"]["ply"]
    x = np.arange(len(PLY))
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    res = {}
    for band, lo, hi, color, fmt in TWO_BANDS:
        pts = []
        for a, b, _ in PLY:
            g = gain(dm, mask=sel & band_mask(dm, lo, hi) & (dm["ply"] >= a) & (dm["ply"] < b))
            if blitz:
                check(g["gain"], ref[f"{a}-{b}"][band]["gain"], f"ply {a}-{b} {band}")
            pts.append(g)
        y = np.array([p["gain"] for p in pts]); l = np.array([p["ci"][0] for p in pts]); h = np.array([p["ci"][1] for p in pts])
        ax.plot(x, y, fmt, color=color, lw=1.8, ms=4.5, label=f"{band} (Matilda vs Maia-3)")
        ax.fill_between(x, l, h, color=color, alpha=0.18, lw=0)
        res[band] = {lab: (p["gain"], p["ci"], p["n"]) for (_, _, lab), p in zip(PLY, pts)}
    ax.set_xticks(x); ax.set_xticklabels([p[2] for p in PLY])
    ax.set_xlabel("ply"); ax.set_ylabel("relative NLL gain vs Maia-3 (%)")
    ax.set_title("Gains grow from the opening into the middlegame", fontsize=10)
    style(ax); ax.legend(frameon=False, loc="upper left")
    save(fig, "ply_curves")
    return res


# --------------------------------------------------------------------------- 2. rank
RANKS = [(1, "1st"), (2, "2nd"), (3, "3rd"), (4, "4th"), (5, "5th or\nlower")]


def fig_rank(dm, sel, blitz):
    ref = NUM["breakdowns"]["maia_rank"]
    rk = dm["maia_rank"]
    fig, ax = plt.subplots(figsize=(6.8, 3.7))
    w, res = 0.38, {}
    xs = np.arange(len(RANKS) + 1)
    for i, (band, lo, hi, color, _) in enumerate(TWO_BANDS):
        bm = sel & band_mask(dm, lo, hi)
        pts = []
        for k, _ in RANKS:  # make_numbers convention: rank clipped at 5 (so 5+ includes outside top-16)
            g = gain(dm, mask=bm & (rk.clip(upper=5) == k))
            if blitz:
                check(g["gain"], ref[str(k)][band]["gain"], f"rank {k} {band}")
            pts.append(g)
        pts.append(gain(dm, mask=bm & (rk == 17)))  # 17 = outside Maia-3's top-16
        off = (i - 0.5) * w
        for xi, p in zip(xs, pts):
            ax.bar(xi + off, p["gain"], w, yerr=err(p), color=color, capsize=2.5, error_kw={"lw": 0.9},
                   label=band if xi == 0 else None)
        res[band] = {lab: (p["gain"], p["ci"], p["n"]) for lab, p in zip([r[1].replace("\n", " ") for r in RANKS] + ["outside top-16"], pts)}
        tot = int(bm.sum())
        res[band]["row_share_pct"] = [round(100 * p["n"] / tot, 2) for p in pts]
    ax.axvline(len(RANKS) - 0.5, color=GRAY, lw=0.6, ls=":")
    ax.set_xticks(xs); ax.set_xticklabels([r[1] for r in RANKS] + ["outside\ntop-16\n(within 5th+)"])
    ax.set_xlabel("played move's rank in Maia-3's candidate list")
    ax.set_ylabel("Matilda's gain vs Maia-3 (%)")
    ax.set_title("Re-ranking gains by where the prior placed the played move", fontsize=10)
    style(ax); ax.legend(frameon=False, loc="upper left")
    save(fig, "rank_conditioning")
    return res


# --------------------------------------------------------------------------- 3. move classes
CLS = [("quiet_pawn", "quiet pawn move"), ("castle", "castling"), ("check", "checking move"),
       ("mate", "checkmate"), ("rook_open", "rook to open file"), ("rook_semiopen", "rook to semi-open file"),
       ("knight_threat", "knight threatens R/Q"), ("knight_fork", "knight fork"), ("knight_defend", "knight defends")]


def fig_move_classes(dm, sel, blitz):
    ref = NUM["breakdowns"]["move_class"]
    bm = sel & (dm["elo_self"] >= 2800)
    tag = lambda d, t: d[t].fillna(False).astype(bool)
    # series: (label, color, function tag -> gain dict). The identity series (personal vs
    # generic, style model) joins automatically once perrow/style_s*.parquet exist.
    series = [("Matilda vs Maia-3", BLUE, lambda t: gain(dm, mask=bm & tag(dm, t)))]
    s = style_rows()
    if s is not None:
        sm = MAIN(s) & (s["elo_self"] >= 2800) & (BLITZ(s) if blitz else True)
        series.append(("identity (personal vs generic)", GREEN,
                       lambda t: gain(s, ref="nll_generic", col="nll_personal", mask=sm & tag(s, t))))
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    yy = np.arange(len(CLS))[::-1]
    offs = np.linspace(0.17, -0.17, len(series)) if len(series) > 1 else [0.0]
    res = {}
    for (lab, color, fn), off in zip(series, offs):
        for i, (t, name) in enumerate(CLS):
            g = fn(t)
            if lab.startswith("Matilda") and blitz:
                check(g["gain"], ref[t]["2800+"]["gain"], f"class {t}")
            ax.errorbar(g["gain"], yy[i] + off, xerr=err(g), fmt="o", color=color, ms=4.5, capsize=2.5,
                        label=lab if i == 0 else None)
            res.setdefault(lab, {})[t] = (g["gain"], g["ci"], g["n"])
    ns = res["Matilda vs Maia-3"]
    ax.set_yticks(yy); ax.set_yticklabels([f"{name}  (n={ns[t][2]:,})" for t, name in CLS])
    style(ax, "v")
    ax.set_xlabel("relative NLL gain (%)")
    ax.set_title("Gains by move class, 2800+ (95% player-bootstrap CIs)", fontsize=10)
    ax.legend(loc="upper right", frameon=False)
    save(fig, "move_classes")
    return res


# --------------------------------------------------------------------------- 4. engine split
def mech_rows(dm, dn, blitz):
    j = dm.merge(dn[KEY + ["nll", "lpe"]].rename(columns={"nll": "nll_n", "lpe": "lpe_n"}), on=KEY)
    m = MAIN(j) & (j["elo_self"] >= 2800) & j["sf_valid_v8"].astype(bool)
    if blitz:
        m &= BLITZ(j)
    return j[m].copy()


def fig_engine_split(j, blitz):
    M = NUM["mechanism"]
    played = j["sf_top1_v8"].astype(bool); refuted = j["m3top_cploss_v8"] >= 100
    cells = [("played_engine", played, "human played\nthe engine's top move"),
             ("avoided_engine", ~played, "human played\nanother move")]
    sub = [("prior_sound", ~refuted, "prior's top choice sound", LIGHT),
           ("prior_refuted", refuted, "prior's top choice refuted (≥100 cp)", BLUE)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.9), width_ratios=[3.2, 1.25])
    w, res = 0.36, {}
    for i, (pn, pm, plab) in enumerate(cells):
        for k, (rn, rm, rlab, color) in enumerate(sub):
            x = j[pm & rm]
            g = gain(x, ref="nll_n")
            share = round(100 * len(x) / len(j), 1)
            if blitz:
                check(g["gain"], M[f"{pn}__{rn}"]["gain"], f"cell {pn}/{rn}")
                check(share, M[f"{pn}__{rn}"]["row_share"], f"share {pn}/{rn}", 0.05)
            xi = i + (k - 0.5) * w
            a1.bar(xi, g["gain"], w, yerr=err(g), color=color, capsize=2.5, error_kw={"lw": 0.9},
                   label=rlab if i == 0 else None)
            yl = g["ci"][1] + 1.2 if g["gain"] >= 0 else g["ci"][0] - 1.2
            a1.text(xi, yl, f"{g['gain']:+.1f}%\n{share:.1f}% of rows",
                    ha="center", va="bottom" if g["gain"] >= 0 else "top", fontsize=7.5, color=INK)
            res[f"{pn}__{rn}"] = (g["gain"], g["ci"], g["n"], share)
    a1.set_xticks([0, 1]); a1.set_xticklabels([c[2] for c in cells])
    lo = min(v[1][0] for v in res.values()); hi = max(v[1][1] for v in res.values())
    a1.set_ylim(lo - 9, hi + 9)
    a1.set_ylabel("engine marginal: gain vs no-engine model (%)")
    a1.set_title("Where the engine features help (2800+)", fontsize=10)
    a1.legend(frameon=False, loc="upper right")
    style(a1)
    # renormalized deviation: engine's top move removed from both models, rows where the human avoided it
    x = j[~played & j["lpe"].notna() & j["lpe_n"].notna()].copy()
    for c, l in (("nll", "lpe"), ("nll_n", "lpe_n")):
        x[c + "_renorm"] = x[c] + np.log1p(-np.exp(np.minimum(x[l].values, -1e-7)))
    rd = gain(x, ref="nll_n_renorm", col="nll_renorm")
    al = gain(j, ref="nll_n")
    if blitz:
        check(rd["gain"], M["renormalized_deviation"]["gain"], "renormalized deviation")
        check(al["gain"], M["all"]["gain"], "mechanism all")
    for xi, g, color in ((0, al, GRAY), (1, rd, BLUE)):
        a2.bar(xi, g["gain"], 0.6, yerr=err(g), color=color, capsize=2.5, error_kw={"lw": 0.9})
        a2.text(xi, g["ci"][1] + 0.12, f"{g['gain']:+.2f}%", ha="center", va="bottom", fontsize=7.5)
    a2.set_xticks([0, 1]); a2.set_xticklabels(["all rows", "deviations,\nengine move\nremoved"])
    a2.set_ylim(0, max(al["ci"][1], rd["ci"][1]) * 1.25)
    a2.set_title("Deviations only", fontsize=10)
    style(a2)
    save(fig, "engine_split")
    res["all"] = (al["gain"], al["ci"], al["n"]); res["renormalized_deviation"] = (rd["gain"], rd["ci"], rd["n"])
    # the July text quoted the collapsed (agreement-only) split; report it for the text update
    res["collapsed_vs_noengine"] = {nm: gain(j[pm], ref="nll_n")["gain"] for nm, pm in (("played", played), ("avoided", ~played))}
    res["collapsed_vs_m3"] = {nm: gain(j[pm])["gain"] for nm, pm in (("played", played), ("avoided", ~played))}
    return res


# --------------------------------------------------------------------------- 5. clock
CLOCK = [("<10s", 0, 10), ("10-30s", 10, 30), ("30-60s", 30, 60), (">60s", 60, 1e9)]


def fig_clock(j, blitz):
    ck = NUM["mechanism"]["clock"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(CLOCK)); w = 0.36; res = {}
    for name, lo, hi in CLOCK:
        s = j[(j["clk_self"] >= lo) & (j["clk_self"] < hi)]
        em, tot = gain(s, ref="nll_n"), gain(s)  # total vs Maia-3: CI computed here (numbers.json has the point)
        if blitz:
            check(em["gain"], ck[name]["gain"], f"clock {name} marginal")
            check(tot["gain"], ck[name]["total_vs_m3"], f"clock {name} total")
        res[name] = {"engine_marginal": (em["gain"], em["ci"]), "total_vs_m3": (tot["gain"], tot["ci"]), "n": em["n"],
                     "agreement_pct": round(100 * float(s["sf_top1_v8"].astype(bool).mean()), 1)}
    for k, (key, color, lab) in enumerate((("total_vs_m3", BLUE, "total: Matilda vs Maia-3"),
                                            ("engine_marginal", LIGHT, "engine marginal: vs no-engine model"))):
        y = np.array([res[n][key][0] for n, _, _ in CLOCK])
        e = np.array([[res[n][key][0] - res[n][key][1][0], res[n][key][1][1] - res[n][key][0]] for n, _, _ in CLOCK]).T
        ax.bar(x + (k - 0.5) * w, y, w, yerr=e, color=color, capsize=2.5, error_kw={"lw": 0.9}, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\nn={res[n]['n']:,}\nagree {res[n]['agreement_pct']:.0f}%" for n, _, _ in CLOCK])
    ax.set_xlabel("mover's remaining clock")
    ax.set_ylabel("relative NLL gain (%)")
    ax.set_title("Gains by time pressure (2800+, 95% player-bootstrap CIs)", fontsize=10)
    ax.set_ylim(min(0, min(res[n]["engine_marginal"][1][0] for n, _, _ in CLOCK)) - 0.3,
                max(res[n]["total_vs_m3"][1][1] for n, _, _ in CLOCK) * 1.3)
    style(ax); ax.legend(frameon=False, loc="upper left")
    save(fig, "clock")
    return res


# --------------------------------------------------------------------------- 6. search policy
def fig_search_policy():
    S = [json.load(open(f"{C}/analysis/search_policy_s{s}.json")) for s in range(3)]
    grid = np.linspace(0, 8, 401)

    def curve(F, tag, kind):
        p = sorted(F[tag][kind], key=lambda q: q["cost"])
        c = np.array([q["cost"] for q in p]); n = np.array([q["nll"] for q in p])
        c, idx = np.unique(c, return_index=True)  # several lambdas give the same allocation
        n = n[idx]
        return np.where(grid <= c.max(), np.interp(grid, c, n), np.nan)

    # seeds share the player-disjoint split (split_seed 0) and differ in the trained model:
    # average each curve over seeds on a common compute grid
    # plain mean: defined only where every seed's curve reaches that compute
    mean = lambda tag, kind: np.mean([curve(s["frontiers"], tag, kind) for s in S], axis=0)
    r = S[0]["frontiers"]["r_measured"]["r"]
    fixed = np.mean([s["frontiers"]["r_measured"]["fixed"] for s in S], axis=0)
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    lo_c, hi_c = mean("r_lo", "policy"), mean("r_hi", "policy")
    ok = np.isfinite(lo_c) & np.isfinite(hi_c)
    ax.fill_between(grid[ok], lo_c[ok], hi_c[ok], color=BLUE, alpha=0.10, lw=0)
    for c in (lo_c, hi_c):
        ax.plot(grid, c, color=BLUE, lw=0.7, alpha=0.3)
    for s in S:  # per-seed policy, faint
        ax.plot(grid, curve(s["frontiers"], "r_measured", "policy"), color=BLUE, lw=0.6, alpha=0.35)
    ax.plot(grid, mean("r_measured", "policy"), "-", color=BLUE, lw=1.8,
            label="learned policy (ridge on pre-search features), mean of 3 seeds")
    ax.plot(grid, mean("r_measured", "oracle"), "--", color=GRAY, lw=1.1, label="hindsight oracle (noise-exploiting bound)")
    ax.plot(fixed[:, 0], fixed[:, 1], ":", color=GRAY, lw=1.2, label="fixed-depth mixtures (chord)")
    for (c, n), lab in zip(fixed, ("no search", "all d14/10s", "all d21/30s")):
        ax.plot([c], [n], "o", color=GRAY, ms=5)
        ax.annotate(lab, (c, n), textcoords="offset points", xytext=(6, 5) if c < 10 else (-10, 7),
                    ha="left" if c < 10 else "right", fontsize=8)
    H = [s["headline_at_half_d14_budget"] for s in S]
    pct = [h["policy_vs_chord_pct"] for h in H]; cis = [h["policy_vs_chord_pct_ci95"] for h in H]
    cost = float(np.mean([h["cost"] for h in H])); pn = float(np.mean([h["policy_nll"] for h in H]))
    ax.annotate(f"{np.mean(pct):.1f}% lower NLL than any fixed mix at about half\n"
                f"the all-d14 compute (seeds {', '.join(f'{p:.2f}' for p in pct)};\n"
                f"per-seed 95% CIs within [{min(c[0] for c in cis):.1f}, {max(c[1] for c in cis):.1f}])",
                (cost, pn), textcoords="offset points", xytext=(30, -62), fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.7, alpha=0.5))
    ax.set_xlim(-0.5, max(16.5, fixed[:, 0].max() + 1))
    ax.set_xlabel("search compute per position (d14-search equivalents)")
    ax.set_ylabel("full-vocabulary NLL (held-out players)")
    ax.set_title("Which positions deserve search is learnable before searching", fontsize=10)
    ax.legend(frameon=False, loc="upper right", fontsize=7.5)
    style(ax, zero=None)  # no zero line on an NLL axis
    save(fig, "search_policy_pareto")
    return {"policy_vs_chord_pct_by_seed": pct, "ci_by_seed": cis, "cost_by_seed": [round(h["cost"], 3) for h in H],
            "fixed_mean": fixed.round(4).tolist(), "captured_pct_by_seed": [s["gain_capture_at_half_cost"]["captured_pct"] for s in S],
            "cost_ratio": r}


# --------------------------------------------------------------------------- 7. gm bands
GM = ["2500-2600", "2600-2700", "2700-2800", "2800-2900", "2900-3000", "3000+"]


def fig_gm_bands():
    """Blitz (the main table's convention), straight from numbers.json."""
    mb, nb = NUM["main"]["blitz"], NUM["control"]["noengine"]["blitz"]
    mid = lambda b: 3050 if b == "3000+" else int(b[:4]) + 50
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6), width_ratios=[3, 1.4])
    series = [("Matilda vs Maia-3", BLUE, "o-", mb), ("no-engine variant vs Maia-3", GRAY, "s--", nb)]
    s = style_rows()
    if s is not None:  # personal series: Matilda + personal style vector vs Maia-3, same rows
        sm = MAIN(s) & BLITZ(s)
        series.append(("+personal vs Maia-3", GREEN, "^-", {b: gain(s, ref="nll_m3", col="nll_personal", mask=sm & band_mask(s, lo, hi))
                                                            for b, lo, hi in mn.BANDS if b in GM}))
    for lab, color, fmt, src in series:
        xs = np.array([mid(b) for b in GM]); y = np.array([src[b]["gain"] for b in GM])
        e = np.array([[src[b]["gain"] - src[b]["ci"][0], src[b]["ci"][1] - src[b]["gain"]] for b in GM]).T
        a1.errorbar(xs, y, yerr=e, fmt=fmt, color=color, lw=1.6, ms=4.5, capsize=2.5, label=lab)
    a1.set_xticks([mid(b) for b in GM]); a1.set_xticklabels([b.replace("-", "–") for b in GM], fontsize=8)
    a1.set_xlabel("mover Elo band (blitz)"); a1.set_ylabel("relative NLL improvement (%)")
    a1.set_title("Gains vs Maia-3 by band (95% player-bootstrap CIs)", fontsize=10)
    a1.legend(frameon=False, loc="upper left")
    h, hn = NUM["main"]["hi3k"], NUM["control"]["hi3k_noengine"]
    for xi, g, color in ((0, hn, GRAY), (1, h, BLUE)):
        a2.bar(xi, g["gain"], 0.6, yerr=err(g), color=color, capsize=2.5, error_kw={"lw": 0.9})
        a2.text(xi, g["ci"][1] + 0.2, f"{g['gain']:+.1f}%", ha="center", va="bottom", fontsize=8)
    a2.set_xticks([0, 1]); a2.set_xticklabels(["no-engine\nvariant", "Matilda"])
    a2.set_ylim(0, h["ci"][1] * 1.25)
    a2.set_title(f"3000+ window (hi3k_query,\n{h['players']} players, {h['n']:,} rows)", fontsize=9.5)
    for a in (a1, a2):
        style(a)
    save(fig, "gm_bands")
    return {"matilda": {b: (mb[b]["gain"], mb[b]["ci"]) for b in GM}, "noengine": {b: (nb[b]["gain"], nb[b]["ci"]) for b in GM},
            "hi3k": (h["gain"], h["ci"]), "hi3k_noengine": (hn["gain"], hn["ci"])}


# --------------------------------------------------------------------------- personalization
PERSONAL = ["identity_vs_elo", "kshot_curve", "famous_players", "famous_style_space", "disentanglement_v2", "style_space_overlay"]


def personalization():
    """k-shot learning curve (zero- and prototype-initialized), straight from numbers.json."""
    st = NUM.get("style", {})
    if "kshot_zero" not in st:
        print("skipped kshot: numbers.json has no style.kshot_zero yet", flush=True)
        return None
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    res = {}
    for key, lab, color, fmt in (("kshot_zero", "zero-initialized", BLUE, "o-"),
                                 ("kshot_proto", "prototype-initialized", GREEN, "s--")):
        c = st.get(key)
        if not c:
            continue
        ks = sorted(c, key=int)
        x = [max(int(k), 3) for k in ks]  # k = 0 (prototype only) drawn at the left edge
        y = [c[k]["gain"] for k in ks]
        e = np.array([[c[k]["gain"] - c[k]["ci"][0], c[k]["ci"][1] - c[k]["gain"]] for k in ks]).T
        ax.errorbar(x, y, yerr=e, fmt=fmt, color=color, lw=1.6, ms=4.5, capsize=2.5, label=lab)
        res[key] = {k: (c[k]["gain"], c[k]["ci"]) for k in ks}
    ax.set_xscale("log")
    ticks = [3, 10, 50, 100, 500]
    ax.set_xticks(ticks); ax.set_xticklabels(["0" if t == 3 else str(t) for t in ticks])
    ax.set_xlabel("decisions used to fit the new player's vector (k)")
    ax.set_ylabel("personal vs generic (%)")
    ax.set_title("New-player learning curve (held-out players)", fontsize=10)
    style(ax); ax.legend(frameon=False, loc="lower right")
    save(fig, "kshot")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-tc", dest="blitz", action="store_false",
                    help="all time controls instead of blitz (numbers.json is blitz, so asserts are skipped)")
    ap.add_argument("--json", default=None, help="also dump the plotted values here")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dm, dn, sel = load(a.blitz)
    R = {"rows": "blitz" if a.blitz else "all time controls (numbers.json breakdowns/mechanism)"}
    R["ply_curves"] = fig_ply(dm, sel, a.blitz)
    R["rank_conditioning"] = fig_rank(dm, sel, a.blitz)
    R["move_classes"] = fig_move_classes(dm, sel, a.blitz)
    j = mech_rows(dm, dn, a.blitz)
    R["engine_split"] = fig_engine_split(j, a.blitz)
    R["clock"] = fig_clock(j, a.blitz)
    R["search_policy_pareto"] = fig_search_policy()
    R["gm_bands"] = fig_gm_bands()
    R["kshot"] = personalization()
    if a.json:
        json.dump(R, open(a.json, "w"), indent=1)
