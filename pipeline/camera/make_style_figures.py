"""Personalization figures for the camera-ready, from the camera bundle (corrected data).

  cam_identity_vs_elo   identity gain (personal vs generic vector, same rows) by Elo band, blitz:
                        post-hoc club vectors (1000-2500) and the jointly trained 2500+ vectors.
                        Values and CIs straight from numbers.json (style.club_identity_blitz,
                        style.identity_blitz).
  cam_style_space       PCA of the style vectors (seed 0), colored by player rating: club post-hoc
                        vectors and 2500+ vectors. R^2 in the titles = ridge probe, mean of 3 seeds
                        (analysis/style_probe.json, camera/probe_style.py).
  cam_famous            famous-player case studies: no-engine variant, base stage and Matilda vs
                        Maia-3 on each player's held-out rows (numbers.json style.famous), with
                        the 2500+ style space and the players' vectors marked.

Player selection for the style space is probe_style.py's (trained = >= 100 clean support
decisions), so the scatter shows exactly the vectors the R^2 is computed on.

  .venv/bin/python camera/make_style_figures.py      (from pipeline/)
"""
from __future__ import annotations

import json

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch

C = "data/camera"
OUT = "../paper/aaai/figures"
BLUE, GREEN, GRAY, LIGHT, INK = "#1F3A68", "#A8322D", "#8C8279", "#C99A2E", "#1A1A1A"
DPI = 300
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8})
NUM = json.load(open(f"{C}/numbers.json"))
ST = NUM["style"]
PROBE = json.load(open(f"{C}/analysis/style_probe.json"))
SUP = {int(k): v for k, v in json.load(open(f"{C}/analysis/style_support_counts.json")).items()}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/cam_{name}.png", dpi=DPI)
    plt.close(fig)
    print(f"wrote {OUT}/cam_{name}.png", flush=True)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def pca2(X):
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    X = X - X.mean(0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    var = S ** 2 / (S ** 2).sum()
    return X @ Vt[:2].T, var[:2], Vt[:2]


# --------------------------------------------------------------------------- vectors (seed 0)
def token_vectors():
    sp = json.load(open("data/positions/style_players_tc.json"))["players"]
    rating = {e["id"]: e["rating"] for e in sp.values() if e.get("split") == "train" and "rating" in e}
    name_of = {e["id"]: n for n, e in sp.items()}
    new = json.load(open("data/positions/hi2800_manifest.json"))["pid_new"]
    r = pd.read_parquet(f"{C}/benchmark/rows.parquet", columns=["player", "elo_self"])
    mean_elo = r.groupby("player")["elo_self"].mean()
    for n, pid in new.items():
        name_of.setdefault(pid, n)
        if pid not in rating and n in mean_elo.index:
            rating[pid] = float(mean_elo[n])
    spe = torch.load(f"{C}/ckpt/style_s0.pt", map_location="cpu")["spe.weight"].numpy()
    pids = np.array([p for p in sorted(rating) if 0 < p < len(spe) and SUP.get(p, 0) >= 100])
    return spe[pids], np.array([rating[p] for p in pids]), [name_of.get(p) for p in pids]


def club_vectors():
    ck = torch.load(f"{C}/ckpt/posthoc_full_s0.pt", map_location="cpu")
    spe_new, n_old = ck["spe_new"].numpy(), ck["n_old"]
    lm = json.load(open("data/positions/lostyle_manifest.json"))["players"]
    rows, elos = [], []
    for e in lm.values():
        if e.get("split") != "heldout" and e["id"] >= n_old and e["id"] - n_old < len(spe_new):
            rows.append(e["id"] - n_old); elos.append(e["elo"])
    X, y = spe_new[np.array(rows)], np.array(elos, np.float64)
    nz = np.abs(X).sum(1) > 0
    return X[nz], y[nz]


# --------------------------------------------------------------------------- 1. identity vs Elo
def fig_identity():
    club, elite = ST["club_identity_blitz"], ST["identity_blitz"]
    CB = ["1000-1250", "1250-1500", "1500-1750", "1750-2000", "2000-2250", "2250-2500"]
    EB = ["2500-2600", "2600-2700", "2700-2800", "2800-2900", "2900-3000"]
    mid = lambda b: int(b[:4]) + (125 if b < "2500" else 50)
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    ax.axhline(0, color="#1A1A1A", lw=0.6, zorder=1)
    ax.axvline(2500, color=GRAY, lw=0.6, ls=":", zorder=1)
    ax.grid(axis="y", color="#E6E6E6", lw=0.5); ax.set_axisbelow(True)
    for bands, src, color, mk in ((CB, club, BLUE, "o"), (EB, elite, GREEN, "s")):
        x = np.array([mid(b) for b in bands]); y = np.array([src[b]["gain"] for b in bands])
        lo = np.array([src[b]["ci"][0] for b in bands]); hi = np.array([src[b]["ci"][1] for b in bands])
        ax.plot(x, y, "-", color=color, lw=1.0, alpha=0.6, zorder=2)
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt=mk, color=color, ms=3.6, capsize=1.6, lw=0.9, zorder=3)
    ax.text(0.03, 0.97, "club players:\nfitted after training", transform=ax.transAxes, ha="left", va="top",
            fontsize=6.5, color=BLUE)
    ax.text(0.97, 0.97, "2500+:\ntrained jointly", transform=ax.transAxes, ha="right", va="top",
            fontsize=6.5, color=GREEN)
    ax.set_xticks([1000, 1500, 2000, 2500, 3000])
    ax.tick_params(labelsize=7)
    ax.set_xlabel("player Elo band (blitz)", fontsize=7.5)
    ax.set_ylabel("identity gain (%)", fontsize=7.5)
    ax.set_ylim(-0.36, 0.62)
    clean(ax)
    save(fig, "identity_vs_elo")


# --------------------------------------------------------------------------- 2. style space
def fig_style_space(Xt, yt):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("elo", ["#C5CCDA", "#6B7EA2", "#1F3A68"])
    Xc, yc = club_vectors()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75))
    for ax, X, y, reg, title in ((axes[0], Xc, yc, "club", "club players (1000–2500)"),
                                 (axes[1], Xt, yt, "token", "2500+ players")):
        Z, var, _ = pca2(X)
        o = np.argsort(y)
        sc = ax.scatter(Z[o, 0], Z[o, 1], c=y[o], cmap=cmap, s=3, alpha=0.85, lw=0,
                        vmin=np.percentile(y, 2), vmax=np.percentile(y, 98), rasterized=True)
        r2 = PROBE[reg]["mean"]["r2"]
        ax.set_title(title, fontsize=8.5, color=INK, pad=4)
        ax.text(0.02, 0.98, f"{len(y):,} players\nrating $R^2$ = {r2:.2f}", transform=ax.transAxes,
                ha="left", va="top", fontsize=7, color=INK,
                path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(f"PC1 ({100 * var[0]:.1f}% of variance)", fontsize=7.5)
        ax.set_ylabel(f"PC2 ({100 * var[1]:.1f}% of variance)", fontsize=7.5)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): ax.spines[sp].set_color(GRAY)
        cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, aspect=28)
        cb.set_label("player Elo", fontsize=7); cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=6.5, length=2)
        cb.ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
    save(fig, "style_space")


# --------------------------------------------------------------------------- 3. famous players
OFFS = {"Dubov": (-6, 5, "right"), "Zhigalko": (6, 5, "left"),
        "Firouzja": (-6, -5, "right"), "Gabuzyan": (6, 0, "left")}


def fig_famous(Xt, yt, names):
    fam = {k: v for k, v in ST["famous"].items() if v.get("n", 0) > 0}
    order = sorted(fam, key=lambda k: -fam[k]["elo"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8), width_ratios=[1.25, 1])
    w = 0.26
    for i, (key, lab, color) in enumerate((("noengine", "$-$engine", GRAY),
                                           ("base", "base stage", LIGHT), ("matilda", "Matilda", BLUE))):
        a1.bar(np.arange(len(order)) + (i - 1) * w, [fam[k][key] for k in order], w, color=color, label=lab)
    a1.set_xticks(np.arange(len(order)))
    a1.set_xticklabels([f"{fam[k]['name'].split()[-1]}\n(n={fam[k]['n']:,})" for k in order], fontsize=7)
    a1.axhline(0, color="k", lw=0.6)
    a1.set_ylabel("gain vs Maia-3 (%)", fontsize=7.5)
    a1.legend(frameon=False, fontsize=6.5, loc="upper right")
    clean(a1)
    Z, var, _ = pca2(Xt)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("elo", ["#C5CCDA", "#6B7EA2", "#1F3A68"])
    a2.scatter(Z[:, 0], Z[:, 1], c=yt, cmap=cmap, s=2, alpha=0.45, lw=0, rasterized=True)
    shown = []
    for k in order:
        if k in names:
            j = names.index(k)
            a2.scatter(Z[j, 0], Z[j, 1], marker="o", s=30, facecolor=BLUE, edgecolor="white", lw=0.8, zorder=3)
            dx, dy, ha = OFFS.get(fam[k]["name"].split()[-1], (6, 0, "left"))
            a2.annotate(fam[k]["name"].split()[-1], (Z[j, 0], Z[j, 1]), textcoords="offset points",
                        xytext=(dx, dy), ha=ha, va="center", fontsize=7, color=INK, zorder=4,
                        path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
            shown.append(k)
    a2.set_xlabel(f"PC1 ({100 * var[0]:.1f}% of variance)", fontsize=7.5)
    a2.set_ylabel(f"PC2 ({100 * var[1]:.1f}% of variance)", fontsize=7.5)
    a2.set_xticks([]); a2.set_yticks([]); a2.set_aspect("equal", adjustable="datalim")
    for sp in ("left", "bottom"): a2.spines[sp].set_color(GRAY)
    a1.tick_params(axis="y", labelsize=7)
    clean(a2)
    save(fig, "famous")
    missing = [fam[k]["name"] for k in order if k not in shown]
    print("famous players without a trained vector (< 100 support decisions):", missing)


if __name__ == "__main__":
    fig_identity()
    Xt, yt, names = token_vectors()
    fig_style_space(Xt, yt)
    fig_famous(Xt, yt, names)
