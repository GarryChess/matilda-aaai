"""The cross-run Go figure: one bar per population, search marginal with 95%
player-bootstrap CI whiskers, spanning the KGS amateur bands and both
professional eras. Reads the three runs' metrics.json; the pre-AI bar renders
only once data/rerank_pro_pre has been evaluated.

  python figures/make_combined.py           # original (history-free prior) caches
  python figures/make_combined.py --hist    # history-aware prior caches (*_hist); or GO_HIST=1
                                            # (local copy -> figures/hist/go_marginal.*)

Writes figures/go_marginal.png/svg and copies the png into
../paper/shared/figures/ (consumed by the paper body's fig:gomarginal).
"""
from __future__ import annotations
import json, os, shutil, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, GRAY = "#2B5D95", "#8A94A1"
H = "_hist" if ("--hist" in sys.argv or os.environ.get("GO_HIST") == "1") else ""
LOCAL = "figures/hist" if H else "figures"
os.makedirs(LOCAL, exist_ok=True)

GROUPS = [  # (metrics path, band key, tick label, color)
    (f"data/rerank{H}/eval/metrics.json", "mid", "5–6 dan", GRAY),
    (f"data/rerank{H}/eval/metrics.json", "claim", "7 dan+", GRAY),
    (f"data/rerank_pro_pre{H}/eval/metrics.json", "pro", "2014–15\n(pre-AlphaGo)", BLUE),
    (f"data/rerank_pro{H}/eval/metrics.json", "pro", "2025", BLUE),
]
XPOS = [0, 1, 2.4, 3.4]

xs, ys, lo, hi, cols, labels = [], [], [], [], [], []
for (path, band, label, color), x in zip(GROUPS, XPOS):
    if not os.path.exists(path):
        print(f"  (skip {label!r}: {path} not built yet)")
        continue
    m = json.load(open(path))["engine_marginal"][band]
    xs.append(x); ys.append(m["marginal"])
    lo.append(m["marginal"] - m["marginal_ci"][0]); hi.append(m["marginal_ci"][1] - m["marginal"])
    cols.append(color); labels.append(label)

plt.rcParams.update({"font.size": 7.5})
fig, ax = plt.subplots(figsize=(3.3, 1.95))
ax.axhline(0, color="#1A1A1A", lw=0.6, zorder=1)
for x, y, l, h, c in zip(xs, ys, lo, hi, cols):
    ax.errorbar(x, y, yerr=[[l], [h]], fmt="o", color=c, ms=4.5, capsize=2, lw=1.1, zorder=3)
ax.grid(axis="y", color="#E6E6E6", lw=0.5); ax.set_axisbelow(True)
ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=7)
ax.tick_params(axis="x", length=0); ax.tick_params(axis="y", labelsize=7)
ax.set_xlim(-0.5, 3.9)
ymin = min(y - l for y, l in zip(ys, lo)); ymax = max(y + h for y, h in zip(ys, hi))
ax.set_ylim(min(-0.3, ymin - 0.15), ymax + 0.25)
for x0, x1, name in ((0, 1, "KGS amateurs"), (2.4, 3.4, "professionals")):
    ax.text((x0 + x1) / 2, -0.30, name, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.5)
ax.set_ylabel("search marginal (%)", fontsize=7.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=0.3)
for ext in ("png", "svg"):
    fig.savefig(f"{LOCAL}/go_marginal.{ext}", dpi=300)
print(f"  wrote {LOCAL}/go_marginal.png/.svg")

dst = "../paper/shared/figures/go_marginal.png"
shutil.copyfile(f"{LOCAL}/go_marginal.png", dst)
print(f"  copied -> {dst}")

# Appendix figures: the pro run's qualitative breakdowns, renamed into the
# shared figure namespace (go_* to avoid colliding with the chess figures).
for src, name in [(f"figures/pro{H}/rank_conditioning.png", "go_rank_conditioning.png"),
                  (f"figures/pro{H}/ply_curves.png", "go_ply_curves.png"),
                  (f"figures/pro{H}/engine_split.png", "go_engine_split.png")]:
    if os.path.exists(src):
        shutil.copyfile(src, f"../paper/shared/figures/{name}")
        print(f"  copied {src} -> ../paper/shared/figures/{name}")
