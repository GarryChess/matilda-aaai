"""Go re-ranker figures from data/rerank/eval/metrics.json. Mirrors the chess
figure conventions (BLUE/ORANGE/GRAY/GREEN palette, despined axes, axhline(0),
fill_between/yerr CIs, dpi=200, png+svg). Writes into go_pipeline/figures/.

  python figures/make_figures.py
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GRAY, GREEN = "#2B5D95", "#2E8B57", "#8A94A1", "#2E8B57"  # diagram-aligned
CACHE = sys.argv[1] if len(sys.argv) > 1 else "data/rerank"   # optional cache dir arg
M = json.load(open(f"{CACHE}/eval/metrics.json"))
BANDS = [b for b in ("claim", "mid", "pro") if b in M.get("bands", {})] or list(M.get("bands", {}))
BAND_LABEL = {"claim": "claim (7d+)", "mid": "mid (5-6d)", "pro": "pro"}
FIGDIR = "figures" if CACHE.rstrip("/") == "data/rerank" else f"figures/{os.path.basename(CACHE.rstrip('/')).split('_', 1)[-1]}"
os.makedirs(FIGDIR, exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{FIGDIR}/{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"  wrote {name}.png/.svg", flush=True)


def yerr(pct, ci):
    return [[pct - ci[0]], [ci[1] - pct]]


def fig_bands_nll():
    bands = [b for b in BANDS if b in M["bands"]]
    x = np.arange(len(bands)); w = 0.35
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for off, head, col, lab in [(-w/2, "eng", BLUE, "Go-Matilda base (engine)"),
                                (w/2, "personal", ORANGE, "Go-Matilda + personalization")]:
        ys = [M["bands"][b][f"{head}_vs_prior_pct"] for b in bands]
        es = np.array([yerr(M["bands"][b][f"{head}_vs_prior_pct"], M["bands"][b][f"{head}_vs_prior_ci"]) for b in bands]).squeeze(-1).T
        ax.bar(x + off, ys, w, color=col, label=lab, yerr=es, capsize=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([BAND_LABEL.get(b, b) for b in bands], fontsize=8.5)
    ax.set_ylabel("NLL reduction vs human prior (%)", fontsize=9)
    ax.set_title("Re-ranking the human prior with search evidence", fontsize=10)
    ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    save(fig, "bands_nll")


def fig_bands_top1():
    bands = [b for b in BANDS if b in M["bands"]]
    x = np.arange(len(bands)); w = 0.26
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for off, head, col, lab in [(-w, "prior", GRAY, "human prior"), (0, "eng", BLUE, "engine base"),
                                (w, "personal", ORANGE, "+ personalization")]:
        ys = [100 * M["bands"][b][f"top1_{head}"] for b in bands]
        ax.bar(x + off, ys, w, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(bands, fontsize=8.5)
    ax.set_ylabel("top-1 move accuracy (%)", fontsize=9)
    ax.set_title("Top-1 human-move prediction", fontsize=10)
    ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    save(fig, "bands_top1")


def fig_engine_split():
    if "engine_split" not in M:
        return
    bands = [b for b in BANDS if M["engine_split"].get(b)]
    x = np.arange(len(bands)); w = 0.32
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for off, key, col, lab in [(-w/2, "engine_move", BLUE, "played = search top-1"),
                               (w/2, "non_engine", ORANGE, "played ≠ search top-1")]:
        ys, es = [], []
        for b in bands:
            o = M["engine_split"][b].get(key, {"eng": np.nan, "eng_ci": [np.nan, np.nan]})
            ys.append(o["eng"]); es.append(yerr(o["eng"], o["eng_ci"]))
        es = np.array(es).squeeze(-1).T
        ax.bar(x + off, ys, w, color=col, label=lab, yerr=es, capsize=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(bands, fontsize=8.5)
    ax.set_ylabel("engine-base NLL reduction vs prior (%)", fontsize=9)
    ax.set_title("Where the search-evidence gain concentrates", fontsize=10)
    ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    save(fig, "engine_split")


def fig_rank_conditioning():
    pband = "claim" if "claim" in BANDS else (BANDS[0] if BANDS else None)
    if "rank_conditioning" not in M or not pband or not M["rank_conditioning"].get(pband):
        return
    bucks = ["1", "2", "3-5", "6-16", "17-24", "outside"]
    d = M["rank_conditioning"][pband]
    bb = [b for b in bucks if b in d]
    x = np.arange(len(bb))
    ys = [d[b]["eng"] for b in bb]
    es = np.array([yerr(d[b]["eng"], d[b]["eng_ci"]) for b in bb]).squeeze(-1).T
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(x, ys, 0.62, color=BLUE, yerr=es, capsize=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(bb, fontsize=8.5)
    ax.set_xlabel("rank of played move under the human prior", fontsize=9)
    ax.set_ylabel("NLL reduction vs prior (%)", fontsize=9)
    ax.set_title(f"Gain concentrates off the prior's top move ({BAND_LABEL.get(pband, pband)}); top ranks preserved", fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "rank_conditioning")


def fig_engine_marginal():
    if "engine_marginal" not in M:
        return
    bands = [b for b in BANDS if b in M["engine_marginal"]]
    x = np.arange(len(bands))
    ys = [M["engine_marginal"][b]["marginal"] for b in bands]
    es = np.array([yerr(M["engine_marginal"][b]["marginal"], M["engine_marginal"][b]["marginal_ci"]) for b in bands]).squeeze(-1).T
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.bar(x, ys, 0.5, color=GREEN, yerr=es, capsize=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(bands, fontsize=8.5)
    ax.set_ylabel("engine marginal (twin B − twin A, %)", fontsize=9)
    ax.set_title("Search-evidence marginal (seed-paired)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "engine_marginal")


def fig_ply_curves():
    if "ply_curves" not in M:
        return
    order = ["0-20", "20-40", "40-60", "60-100", "100+"]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    for band, col, mk in zip(BANDS, [BLUE, ORANGE, GRAY, GREEN], ["o-", "s--", "^-", "d--"]):
        d = M["ply_curves"].get(band, {})
        bb = [b for b in order if b in d]
        if not bb:
            continue
        x = np.arange(len(bb)); ys = [d[b]["eng"] for b in bb]
        lo = [d[b]["eng_ci"][0] for b in bb]; hi = [d[b]["eng_ci"][1] for b in bb]
        ax.plot(x, ys, mk, color=col, lw=1.8, ms=4.5, label=band)
        ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
        ax.set_xticks(x); ax.set_xticklabels(bb, fontsize=8.5)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("ply", fontsize=9); ax.set_ylabel("engine-base NLL reduction vs prior (%)", fontsize=9)
    ax.set_title("Search-evidence gain by game phase", fontsize=10)
    ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    save(fig, "ply_curves")


def main():
    for f in (fig_bands_nll, fig_bands_top1, fig_engine_split, fig_rank_conditioning,
              fig_engine_marginal, fig_ply_curves):
        try:
            f()
        except Exception as e:
            print(f"  [skip {f.__name__}: {e}]", flush=True)
    print(f"FIGURES DONE -> {FIGDIR}/", flush=True)


if __name__ == "__main__":
    main()
