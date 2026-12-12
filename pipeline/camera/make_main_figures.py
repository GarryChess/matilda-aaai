"""DRAFT main-text figures (for the user's review; not yet in the paper).

  cam_mechanism.png       two panels, full text width: (a) where the engine features help --
                          engine marginal (Matilda vs the no-engine model, 2800+ blitz) by whether the
                          human played the engine's top move x whether the prior's top choice was
                          refuted (>=100 cp), plus all rows and the renormalized-deviation test;
                          (b) Matilda's gain over Maia-3 by move class, 2800+ blitz. Every value and
                          CI is read from numbers.json (`mechanism`, `breakdowns.move_class`).
  cam_ply_elo_heatmap.png Matilda's gain over Maia-3 by ply bin x Elo band (blitz, strict-clean main
                          benchmark, three seeds averaged per row), cells with < MIN_PLAYERS players
                          blanked; computed with make_numbers' row selection and gain().

  .venv/bin/python camera/make_main_figures.py        (from pipeline/)
"""
from __future__ import annotations

import json, os, sys

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
C = "data/camera"
OUT = "../paper/aaai/figures"
BLUE, GREEN, GRAY, LIGHT, INK = "#1F3A68", "#A8322D", "#8C8279", "#C99A2E", "#1A1A1A"
DPI = 300
MIN_PLAYERS = 20
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7})
N = json.load(open(f"{C}/numbers.json"))
CLS = [("knight_fork", "knight fork"), ("knight_threat", "knight attacks R/Q"), ("check", "check"),
       ("knight_defend", "knight defends"), ("rook_open", "rook to open file"), ("castle", "castling"),
       ("rook_semiopen", "rook to half-open file"), ("quiet_pawn", "quiet pawn move")]


def err(v):
    return [[v["gain"] - v["ci"][0]], [v["ci"][1] - v["gain"]]]


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def heat_data():
    from make_numbers import seeded, attach, MAIN, BLITZ
    d, _ = seeded("matilda", cols=("nll", "nll_m3"))
    d = attach(d); d = d[MAIN(d) & BLITZ(d)]
    PLY = [(0, 10, "1–10"), (10, 20, "11–20"), (20, 30, "21–30"), (30, 40, "31–40"), (40, 60, "41–60"),
           (60, 80, "61–80"), (80, 120, "81–120"), (120, 999, "121+")]
    ELO = [(2500, 2600, "2500"), (2600, 2700, "2600"), (2700, 2800, "2700"), (2800, 2900, "2800"),
           (2900, 9999, "2900+")]
    G = np.full((len(PLY), len(ELO)), np.nan); P = np.zeros_like(G)
    for i, (a, b, _) in enumerate(PLY):
        for j, (lo, hi, _) in enumerate(ELO):
            x = d[(d["ply"] >= a) & (d["ply"] < b) & (d["elo_self"] >= lo) & (d["elo_self"] < hi)]
            P[i, j] = x["player"].nunique()
            if P[i, j] >= MIN_PLAYERS and len(x) >= 200:
                G[i, j] = 100 * (x["nll_m3"].sum() - x["nll"].sum()) / x["nll_m3"].sum()
    json.dump({"gain": np.where(np.isfinite(G), np.round(G, 2), None).tolist(), "players": P.astype(int).tolist(),
               "ply_bins": [p[2] for p in PLY], "elo_bands": [e[2] for e in ELO], "min_players": MIN_PLAYERS},
              open(f"{C}/analysis/ply_elo_heatmap.json", "w"), indent=1)
    return G, PLY, ELO


def fig_mechanism():
    """One full-width figure, three panels: (a) engine split, (b) move classes, (c) ply x Elo.
    Axes share bottom/height so tick labels and x-axis titles sit at the same level."""
    M, B = N["mechanism"], N["breakdowns"]["move_class"]
    G, PLY, ELO = heat_data()
    TICK, XLAB_Y = 6.4, -0.21
    fig = plt.figure(figsize=(7.0, 2.5))
    bot, h = 0.26, 0.6
    a1 = fig.add_axes([0.065, bot, 0.27, h]); a2 = fig.add_axes([0.485, bot, 0.165, h])
    a3 = fig.add_axes([0.735, bot, 0.185, h]); cax = fig.add_axes([0.93, bot, 0.012, h])
    # (a): two groups of paired bars, then two single bars, with a divider
    w = 0.34
    pos = {"played_engine": 0.0, "avoided_engine": 1.05}
    for p, x0 in pos.items():
        for k, (r, rl, col) in enumerate((("prior_sound", "prior's pick sound", LIGHT),
                                          ("prior_refuted", "prior's pick refuted", BLUE))):
            v = M[f"{p}__{r}"]
            a1.bar(x0 + (k - 0.5) * w, v["gain"], w * 0.95, yerr=err(v), color=col, capsize=1.5,
                   error_kw={"lw": 0.7, "ecolor": INK}, label=rl if p == "played_engine" else None)
    a1.axvline(1.68, color=GRAY, lw=0.6, ls=":")
    for x, key, col in ((2.25, "all", GRAY), (3.2, "renormalized_deviation", GRAY)):
        v = M[key]
        a1.bar(x, v["gain"], 0.42, yerr=err(v), color=col, capsize=1.5, error_kw={"lw": 0.7, "ecolor": INK})
    a1.set_xticks([0, 1.05, 2.25, 3.2])
    a1.set_xticklabels(["played\nengine's", "played\nother", "all\nmoves", "engine's\nremoved"], fontsize=TICK)
    a1.tick_params(axis="x", length=0); a1.tick_params(axis="y", labelsize=TICK)
    a1.axhline(0, color="k", lw=0.6); a1.set_ylim(-12, 60); a1.set_xlim(-0.45, 3.62)
    a1.set_ylabel("engine marginal (%)", fontsize=7)
    a1.set_xlabel("subset of moves (2800+)", fontsize=7)
    a1.set_title("(a) where the engine helps", loc="left", fontsize=7.5)
    a1.legend(frameon=False, loc="upper right", fontsize=6)
    clean(a1)
    # (b)
    yy = np.arange(len(CLS))[::-1]
    for i, (t, name) in enumerate(CLS):
        v = B[t]["2800+"]
        a2.errorbar(v["gain"], yy[i], xerr=err(v), fmt="o", color=BLUE, ms=3, capsize=1.8, lw=0.9)
    allg = N["main"]["blitz"]["2800+"]["gain"]
    a2.axvline(allg, color=GRAY, lw=0.7, ls="--")
    a2.text(allg + 0.3, len(CLS) - 0.65, "all moves", color=GRAY, fontsize=6, va="center"); a2.set_ylim(-0.6, len(CLS) - 0.4)
    a2.grid(axis="x", color="#E6E6E6", lw=0.5); a2.set_axisbelow(True)
    a2.set_yticks(yy); a2.set_yticklabels([n for t, n in CLS], fontsize=TICK)
    a2.set_xlim(0, None); a2.tick_params(axis="y", length=0)
    a2.tick_params(axis="x", labelsize=TICK)
    a2.set_xlabel("gain over Maia-3, NLL (%)", fontsize=7)
    a2.set_title("(b) by move class (2800+)", loc="left", fontsize=7.5)
    clean(a2)
    # (c)
    im = a3.pcolormesh(np.arange(len(ELO) + 1) - 0.5, np.arange(len(PLY) + 1) - 0.5, G, cmap=__import__("matplotlib.colors", fromlist=["x"]).LinearSegmentedColormap.from_list("gain", ["#F7F2E7", "#8FA0BE", "#1F3A68"]),
                       vmin=0, vmax=np.nanmax(G), edgecolors="white", linewidth=0.6)
    a3.set_xlim(-0.5, len(ELO) - 0.5); a3.set_ylim(len(PLY) - 0.5, -0.5)
    for sp in a3.spines.values(): sp.set_visible(False)
    a3.tick_params(length=0)
    a3.set_xticks(range(len(ELO))); a3.set_xticklabels([e[2] for e in ELO], fontsize=TICK - 0.6)
    a3.set_yticks(range(len(PLY))); a3.set_yticklabels([p[2] for p in PLY], fontsize=TICK)
    a3.set_xlabel("mover Elo band", fontsize=7); a3.set_ylabel("ply", fontsize=7, labelpad=1)
    a3.set_title("(c) gain by ply and rating", loc="left", fontsize=7.5)
    cb = fig.colorbar(im, cax=cax); cb.set_label("gain over Maia-3 (%)", fontsize=6.5); cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6)
    for a in (a1, a2, a3):  # same x-axis title level in all three panels
        a.xaxis.set_label_coords(0.5, XLAB_Y)
    fig.savefig(f"{OUT}/cam_mechanism.png", dpi=DPI); plt.close(fig)
    print("wrote cam_mechanism.png")


if __name__ == "__main__":
    fig_mechanism()
