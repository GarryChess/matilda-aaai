"""Search-grid frontier figure (supplement "How much search"), from numbers.json only.

All 24 search settings plus no search: mean NLL of the final model (3 seeds) against mean measured
seconds per position (log x; "no search" drawn at the left edge), the lower convex envelope (the
best fixed allocation at each budget) as a pale band. One blue line per number of candidates
searched (prior's top 1/2/4/8, or all 16) through depths 6/10/14/21; green dotted lines join
same-depth settings and drop to the time axis; time limits over all 16 as open squares. Every plotted value is read from numbers.json `search_grid`.

  .venv/bin/python camera/make_search_grid_figure.py      (from pipeline/)
  -> ../paper/aaai/figures/cam_search_grid.png (300 dpi)
"""
import json

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, GREEN, GRAY, INK = "#1F3A68", "#A8322D", "#8C8279", "#1A1A1A"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
N = json.load(open("data/camera/numbers.json"))["search_grid"]
F, SEC = N["final"], N["sec"]
DEPTHS = (6, 10, 14, 21)
KS = (1, 2, 4, 8, 16)
KCOL = {1: "#C5CCDA", 2: "#97A5C0", 4: "#6B7EA2", 8: "#425983", 16: BLUE}
TIMES = ("t50ms", "t200ms", "t500ms", "t2000ms")
LEFT = 0.008  # x position used for "no search" on the log axis


def pt(k):
    return (SEC.get(k, {}).get("mean", 0.0) or LEFT), F[k]["nll"]


def main():
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    # best frontier: a wide pale band under everything
    fr = sorted([k for k in F if isinstance(F[k], dict) and F[k].get("on_frontier")], key=lambda k: pt(k)[0])
    ax.plot([pt(k)[0] for k in fr], [pt(k)[1] for k in fr], "-", color=GRAY, lw=5, alpha=0.25,
            solid_capstyle="round", zorder=0)
    # one line per number of candidates searched, through depths 6/10/14/21
    for k in KS:
        xs, ys = zip(*[pt(f"d{d}k{k}") for d in DEPTHS])
        ax.plot(xs, ys, "-o", color=KCOL[k], ms=3.4 if k < 16 else 4.2, lw=1.1 if k < 16 else 1.6,
                zorder=3 if k == 16 else 2)
        ax.annotate("all 16" if k == 16 else f"top {k}", (xs[-1], ys[-1]), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=7, color=KCOL[k] if k > 2 else "#6B7EA2")
    # time limits over all 16 candidates
    for t in TIMES:
        x, y = pt(t)
        ax.scatter(x, y, s=22, marker="s", facecolor="white", edgecolor=INK, lw=0.9, zorder=4)
        above = t == "t2000ms"  # sits on top of the depth-14 point
        ax.annotate(f"{int(t[1:-2]) / 1000:g} s", (x, y), xytext=(-3, 5 if above else -5), textcoords="offset points",
                    ha="right", va="bottom" if above else "top", fontsize=6.5, color=INK)
    x, y = pt("none")
    ax.scatter(x, y, s=20, color=GRAY, zorder=4)
    ax.annotate("no search", (x, y), xytext=(0, 5), textcoords="offset points", ha="left", va="bottom",
                fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_ylim(None, ax.get_ylim()[1] + 0.004)
    y0 = ax.get_ylim()[0] - 0.007
    for d in DEPTHS:  # same-depth points across top-k, then a drop to the time axis
        pts = [pt(f"d{d}k{k}") for k in KS]
        ax.plot([p[0] for p in pts] + [pts[-1][0]], [p[1] for p in pts] + [y0], ":", color=GREEN, lw=0.9, zorder=1)
        ax.annotate(f"d{d}", (pts[-1][0], y0), xytext=(2, 2), textcoords="offset points", ha="left", va="bottom",
                    fontsize=7, color=GREEN)
    ax.set_ylim(y0, None)
    ax.set_xlim(None, 60)
    ax.set_xlabel("measured search time per position (s, one thread)")
    ax.set_ylabel("NLL (held-out moves)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for out in ("../paper/aaai/figures/cam_search_grid.png", "../paper/shared/figures/cam_search_grid.png"):
        fig.savefig(out, dpi=300)
    print("wrote cam_search_grid.png")


if __name__ == "__main__":
    main()
