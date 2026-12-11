"""Search-grid frontier figure (supplement "How much search"), from numbers.json only.

All 24 search settings plus no search: mean NLL of the final model (3 seeds) against mean measured
seconds per position (log x; "no search" drawn at the left edge), the lower convex envelope (the
best fixed allocation at each budget) as a line. Colours: depth settings searching all 16
candidates BLUE, top-k settings LIGHT (marker size grows with k), time-limited settings GREEN,
no search GRAY. Every plotted value is read from numbers.json `search_grid`.

  .venv/bin/python camera/make_search_grid_figure.py      (from pipeline/)
  -> ../paper/aaai/figures/cam_search_grid.png (300 dpi)
"""
import json

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, GREEN, GRAY, LIGHT, INK = "#2B5D95", "#2E8B57", "#8A94A1", "#7FA5CB", "#1A1A1A"
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 7.5})
N = json.load(open("data/camera/numbers.json"))["search_grid"]
F, SEC = N["final"], N["sec"]
LEFT = 0.006  # x position used for "no search" on the log axis


def pt(k):
    return (SEC.get(k, {}).get("mean", 0.0) or LEFT), F[k]["nll"]


def main():
    keys = [k for k in F if isinstance(F[k], dict) and "nll" in F[k]]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for k in keys:
        x, y = pt(k)
        if k == "none":
            ax.scatter(x, y, s=34, color=GRAY, zorder=3); ax.annotate("no search", (x, y), xytext=(4, -10), textcoords="offset points", fontsize=7.5)
        elif k.startswith("t"):
            ax.scatter(x, y, s=34, marker="s", color=GREEN, zorder=3)
            ax.annotate(f"{int(k[1:-2]) / 1000:g} s", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7, color=GREEN)
        else:
            d, kk = k[1:].split("k")
            if kk == "16":
                ax.scatter(x, y, s=40, color=BLUE, zorder=3)
                ax.annotate(f"d{d}", (x, y), xytext=(4, -10), textcoords="offset points", fontsize=7, color=BLUE)
            else:
                ax.scatter(x, y, s=8 + 5 * int(kk), color=LIGHT, edgecolor="white", lw=0.4, zorder=2)
    fr = sorted([k for k in keys if F[k]["on_frontier"]], key=lambda k: pt(k)[0])
    ax.plot([pt(k)[0] for k in fr], [pt(k)[1] for k in fr], "-", color=BLUE, lw=1.2, alpha=0.7, zorder=1)
    ax.set_xscale("log")
    ax.set_xlabel("measured search time per position (s, one thread, log scale)")
    ax.set_ylabel("NLL (held-out moves)")
    for lab, c, m in (("depth 6/10/14/21, all 16 candidates", BLUE, "o"), ("same depths, prior's top 1/2/4/8 only", LIGHT, "o"),
                      ("time limit, all 16 candidates", GREEN, "s"), ("best frontier", BLUE, "-")):
        ax.plot([], [], m, color=c, label=lab)
    ax.legend(frameon=False, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("../paper/aaai/figures/cam_search_grid.png", dpi=300)
    print("wrote ../paper/aaai/figures/cam_search_grid.png")


if __name__ == "__main__":
    main()
