"""Search-allocation probe figure, from analysis/search_alloc.json only (camera/search_alloc_fit.py):
NLL vs search cost on held-out players (split seed 0, model seed 0 curves).
Left: which of the prior's candidates to search (Stockfish), with the no-search-vs-full policy.
Right: how many Lc0 nodes. Paper palette, 300 dpi.

  .venv/bin/python camera/make_search_alloc_figure.py      (from pipeline/)
Writes ../paper/aaai/figures/cam_search_alloc.png.

Feeds: technical supplement, "Search-allocation probe" (numbers.json section search_alloc ->
\\NSearchAlloc... macros; figure cam_search_alloc). Reproduction: release/reproduce/search_alloc.md.
"""
import json

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, GREEN, GRAY, LIGHT, INK = "#1F3A68", "#A8322D", "#8C8279", "#C99A2E", "#1A1A1A"
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
A = json.load(open("data/camera/analysis/search_alloc.json"))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.7), width_ratios=[1.25, 1])
LBL = {"ladder": {"none": (-3, -9, "right"), "1": (0, 6, "center"), "2": (0, 6, "center"), "4": (0, 6, "center"),
                  "8": (0, 6, "center"), "16": (0, 6, "center")},
       "lc0": {"n100": (2, -11, "left"), "n800": (0, -11, "center"), "n3200": (0, 6, "right")}}
for ax, st, xl in ((a1, "ladder", "search cost (1 = all 16 candidates)"),
                   (a2, "lc0", "search cost (1 = 800 nodes)")):
    cv = A[st]["curves"]
    ch = np.array(cv["chord"]); ax.plot(ch[:, 0], ch[:, 1], ":", color=GRAY, lw=1.1)
    fx = np.array(cv["fixed"]); ax.plot(fx[:, 0], fx[:, 1], "o", color=GRAY, ms=4, zorder=4)
    for (c, n), lab in zip(fx, A[st]["options"]):
        txt = "none" if lab == "none" else (f"top {lab}" if st == "ladder" else f"{int(lab[1:]):,} nodes")
        dx, dy, ha = LBL[st].get(lab, (4, -9, "left") if st == "lc0" else (0, 6, "center"))
        if st == "lc0" and lab == "none": dx, dy, ha = 6, 2, "left"
        ax.annotate(txt, (c, n), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=6.5, color=INK)
    c = np.array(cv["gbm"]); ax.plot(c[:, 0], c[:, 1], color=BLUE, lw=1.6)
    if "post_search" in cv:
        c = np.array(cv["post_search"]); ax.plot(c[:, 0], c[:, 1], "--", color=GREEN, lw=1.2)
    ax.set_xlabel(xl); ax.set_ylabel("NLL")
    ax.spines[["top", "right"]].set_visible(False)
a1.set_xlim(-0.13, 1.1)
lo, hi = a2.get_ylim(); a2.set_ylim(lo - 0.002, hi)
a1.set_title("(a) which candidates to search (Stockfish)", loc="left")
a2.set_title("(b) how many nodes (Lc0)", loc="left")
H = [plt.Line2D([], [], color=GRAY, marker="o", ls="", ms=4, label="fixed setting, every position"),
     plt.Line2D([], [], color=GRAY, ls=":", label="random mix of two fixed settings"),
     plt.Line2D([], [], color=BLUE, lw=1.6, label="learned policy, chosen before searching"),
     plt.Line2D([], [], color=GREEN, ls="--", label="ceiling: policy that also sees the search result")]
fig.legend(handles=H, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=2)
fig.savefig("../paper/aaai/figures/cam_search_alloc.png", dpi=300)
print("wrote ../paper/aaai/figures/cam_search_alloc.png")
