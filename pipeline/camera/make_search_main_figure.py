"""Main-text search-budget figure (Sec. "How Much Search?"), from numbers.json only.

(a) Held-out search grid: NLL of the final model (solid, 3 seeds) against measured seconds per
    position (one thread, log x), one line per number of candidates searched (prior's top 1/2/4/8,
    or all 16) through depths 6/10/14/21; time-limited search over all 16 as green squares; the
    depth-aware retrained model over all 16 candidates as a dashed line.
(b) All benchmark decisions: NLL gain relative to depth 14 at each depth for the final model and
    the depth-aware retrained model (each against its own depth-14 NLL); depth 28 is from the
    deep-tier sample (open markers, player-bootstrap 95% CI).

  .venv/bin/python camera/make_search_main_figure.py      (from pipeline/)
  -> ../paper/aaai/figures/cam_search_main.png (300 dpi)
"""
import json

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, GREEN, GRAY, LIGHT, INK = "#1F3A68", "#A8322D", "#8C8279", "#C99A2E", "#1A1A1A"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 6.5})
NJ = json.load(open("data/camera/numbers.json"))
G, D = NJ["search_grid"], NJ["search_depth"]
SEC = G["sec"]
DEPTHS = (6, 10, 14, 21)
KS = (1, 2, 4, 8, 16)
KCOL = {1: "#C5CCDA", 2: "#97A5C0", 4: "#6B7EA2", 8: "#425983", 16: BLUE}
LEFT = 0.012


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 1.72), width_ratios=[1.35, 1])
    # (a) grid
    F, R = G["final"], G["depth"]
    for k in KS:
        keys = [f"d{d}k{k}" for d in DEPTHS]
        xs = [SEC[x]["mean"] for x in keys]; ys = [F[x]["nll"] for x in keys]
        a.plot(xs, ys, "-o", color=KCOL[k], ms=3.2 if k < 16 else 4, lw=1.1 if k < 16 else 1.5,
               label=("all 16 candidates" if k == 16 else f"prior's top {k}"), zorder=3 if k == 16 else 2)
        a.annotate("all 16" if k == 16 else f"top {k}", (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                   va="center", fontsize=6.5, color=KCOL[k] if k > 2 else "#6B7EA2")
    keys = [f"d{d}k16" for d in DEPTHS]
    a.plot([SEC[x]["mean"] for x in keys], [R[x]["nll"] for x in keys], "--", color=INK, lw=0.9,
           label="depth-aware retrained, all 16", zorder=4)
    a.scatter([LEFT], [F["none"]["nll"]], s=16, color=GRAY, zorder=4)
    a.annotate("no search", (LEFT, F["none"]["nll"]), xytext=(-2, 5), textcoords="offset points",
               fontsize=6.5, color=INK, ha="left", va="bottom")
    a.set_xscale("log")
    a.set_xlabel("search time per position (s, one thread)")
    a.set_ylabel("NLL")
    a.set_ylim(None, a.get_ylim()[1] + 0.008)
    y0 = a.get_ylim()[0] - 0.009
    for d in DEPTHS:  # same-depth points across top-k, then a drop to the time axis
        pts = [(SEC[f"d{d}k{k}"]["mean"], F[f"d{d}k{k}"]["nll"]) for k in KS]
        a.plot([x for x, _ in pts] + [pts[-1][0]], [y for _, y in pts] + [y0], ":", color=GREEN, lw=0.9, zorder=1)
        a.annotate(f"d{d}", (pts[-1][0], y0), xytext=(2, 2), textcoords="offset points", ha="left", va="bottom",
                   fontsize=6.5, color=GREEN)
    a.set_ylim(y0, None)
    # legend omitted: the caption explains the dashed (retrained) and dotted (same depth) lines
    a.set_xlim(None, 90)
    # (b) full benchmark by depth
    full, deep = D["full"], D["deep"]
    xs = ["none", "d6", "d10", "d14", "d21"]
    pos = list(range(len(xs)))
    for key, lab, col, ls, mk, off in (("orig", "final model", BLUE, "-", "o", -0.08),
                                       ("depth", "depth-aware retrained", INK, "--", "^", 0.08)):
        nll = full[f"nll_{key}"]
        g = [100 * (nll["d14"] - nll[x]) / nll["d14"] for x in xs]
        b.plot([p + off for p in pos], g, ls, marker=mk, color=col, ms=3.5, lw=1.1, label=lab)
        v = deep[f"vs_d14_{key}"]["d28"]
        b.errorbar([len(xs) + off], [v["pct"]], yerr=[[v["pct"] - v["ci"][0]], [v["ci"][1] - v["pct"]]],
                   fmt=mk, mfc="white", mec=col, ecolor=col, ms=3.5, lw=0.9, capsize=1.5)
    b.axhline(0, color="k", lw=0.6)
    b.set_xticks(pos + [len(xs)])
    b.set_xticklabels(["none", "6", "10", "14", "21", "28*"])
    b.set_xlabel("search depth (all 16 candidates)")
    b.set_ylabel("gain vs. d14 (%)")
    b.legend(frameon=False, loc="lower right", handlelength=1.8)
    for ax, t in ((a, "(a)"), (b, "(b)")):
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(-0.13 if ax is a else -0.2, 1.02, t, transform=ax.transAxes, fontsize=8.5, fontweight="bold")
    fig.tight_layout(w_pad=1.5)
    fig.savefig("../paper/aaai/figures/cam_search_main.png", dpi=300)
    print("wrote ../paper/aaai/figures/cam_search_main.png")


if __name__ == "__main__":
    main()
