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

BLUE, ORANGE, GRAY, GREEN = "#1F3A68", "#A8322D", "#8C8279", "#A8322D"  # diagram-aligned
CACHE = sys.argv[1] if len(sys.argv) > 1 else "data/rerank"   # optional cache dir arg
M = json.load(open(f"{CACHE}/eval/metrics.json"))
BANDS = [b for b in ("claim", "mid", "pro") if b in M.get("bands", {})] or list(M.get("bands", {}))
BAND_LABEL = {"claim": "claim (7d+)", "mid": "mid (5-6d)", "pro": "pro"}
FIGDIR = "figures" if CACHE.rstrip("/") == "data/rerank" else f"figures/{os.path.basename(CACHE.rstrip('/')).split('_', 1)[-1]}"
os.makedirs(FIGDIR, exist_ok=True)


INK = "#1A1A1A"
# match the chess appendix figures: one column (3.4 in), the same type sizes, no in-plot titles
plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5})
EKW = {"lw": 0.7, "ecolor": INK}


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{FIGDIR}/{name}.{ext}", dpi=300)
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
    ax.set_title("Re-ranking the human prior with candidate features", fontsize=10)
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
    keys = [("engine_move", BLUE, "played the\nsearch's top move"), ("non_engine", ORANGE, "played\nanother move")]
    if len(bands) == 1:  # one population: the two move groups are the categories, no legend needed
        o = M["engine_split"][bands[0]]
        fig, ax = plt.subplots(figsize=(2.4, 2.1))
        for xi, (key, col, lab) in enumerate(keys):
            d = o.get(key, {"eng": np.nan, "eng_ci": [np.nan, np.nan]})
            ax.bar(xi, d["eng"], 0.55, color=col, yerr=np.array(yerr(d["eng"], d["eng_ci"])), capsize=1.5, error_kw=EKW)
        ax.set_xticks([0, 1]); ax.set_xticklabels([k[2] for k in keys])
    else:
        x = np.arange(len(bands)); w = 0.32
        fig, ax = plt.subplots(figsize=(3.4, 2.2))
        for off, (key, col, lab) in zip((-w/2, w/2), keys):
            ys, es = [], []
            for b in bands:
                d = M["engine_split"][b].get(key, {"eng": np.nan, "eng_ci": [np.nan, np.nan]})
                ys.append(d["eng"]); es.append(yerr(d["eng"], d["eng_ci"]))
            es = np.array(es).squeeze(-1).T
            ax.bar(x + off, ys, w, color=col, label=lab.replace("\n", " "), yerr=es, capsize=1.5, error_kw=EKW)
        ax.set_xticks(x); ax.set_xticklabels([BAND_LABEL.get(b, b) for b in bands])
        ax.legend(frameon=False)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("gain vs prior (%)")
    ax.spines[["top", "right"]].set_visible(False)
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
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    ax.bar(x, ys, 0.62, color=BLUE, yerr=es, capsize=1.5, error_kw=EKW)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(bb)
    ax.set_xlabel("rank of the played move under the human prior")
    ax.set_ylabel("gain vs prior (%)")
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
    ax.set_title("Candidate-feature marginal (seed-paired)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "engine_marginal")


def fig_ply_curves():
    if "ply_curves" not in M:
        return
    order = ["0-20", "20-40", "40-60", "60-100", "100+"]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for band, col, mk in zip(BANDS, [BLUE, ORANGE, GRAY, GREEN], ["o-", "s--", "^-", "d--"]):
        d = M["ply_curves"].get(band, {})
        bb = [b for b in order if b in d]
        if not bb:
            continue
        x = np.arange(len(bb)); ys = [d[b]["eng"] for b in bb]
        lo = [d[b]["eng_ci"][0] for b in bb]; hi = [d[b]["eng_ci"][1] for b in bb]
        ax.plot(x, ys, mk, color=col, lw=1.2, ms=3, label=BAND_LABEL.get(band, band))
        ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
        ax.set_xticks(x); ax.set_xticklabels(bb)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("ply"); ax.set_ylabel("gain vs prior (%)")
    if len(BANDS) > 1:
        ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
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
