"""Search-allocation probe figure: NLL-vs-compute frontier of the learned
3-arm policy vs the fixed arms, the random-mixture chord, and the hindsight
oracle, from search_policy_demo.json. Compute axis in d14-search equivalents
per position; the d21 arm's cost uses the measured ratio (search_cost_receipt)
with a sensitivity band over ratio 3-10.

  python figures/make_search_policy_figure.py     (writes figures/search_policy_pareto.{png,svg})
"""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, RED, GRAY, GREEN = "#2B5D95", "#B07D2E", "#8A94A1", "#2E8B57"
j = json.load(open("data/movehead_cache/search_policy_demo.json"))
F = j["frontiers"]
main_tag = "r_measured" if "r_measured" in F else "r_lo"
fm = F[main_tag]

fig, ax = plt.subplots(figsize=(6.4, 3.9))
# sensitivity band across the cost-ratio range (policy curves at r=3 and r=10)
if "r_lo" in F and "r_hi" in F:
    for tag in ("r_lo", "r_hi"):
        p = F[tag]["policy"]
        ax.plot([q["cost"] for q in p], [q["nll"] for q in p], color=BLUE, lw=0.7, alpha=0.25)
    ax.fill(np.append([q["cost"] for q in F["r_lo"]["policy"]],
                      [q["cost"] for q in F["r_hi"]["policy"]][::-1]),
            np.append([q["nll"] for q in F["r_lo"]["policy"]],
                      [q["nll"] for q in F["r_hi"]["policy"]][::-1]),
            color=BLUE, alpha=0.08, lw=0)

pol, orc = fm["policy"], fm["oracle"]
cost_p = [q["cost"] for q in pol]; nll_p = [q["nll"] for q in pol]
ax.plot(cost_p, nll_p, "-", color=BLUE, lw=1.8,
        label=f"learned policy (ridge, pre-search features; r={fm['r']:.1f})")
ax.plot([q["cost"] for q in orc], [q["nll"] for q in orc], "--", color=GRAY, lw=1.1,
        label="hindsight oracle (noise-exploiting bound)")
fx = fm["fixed"]
ax.plot([f[0] for f in fx], [f[1] for f in fx], ":", color=RED, lw=1.2,
        label="fixed-depth mixtures (chord)")
for (c, n), lab in zip(fx, ("no search", "all d14/10s", "all d21/30s")):
    ax.plot([c], [n], "o", color=RED, ms=5)
    ax.annotate(lab, (c, n), textcoords="offset points", xytext=(6, 5), fontsize=8)

h = j["headline_at_half_d14_budget"]
INK = "#1A1A1A"
ax.annotate(f"{h['policy_vs_chord_pct']:.1f}% lower NLL than any fixed mix\n"
            f"[{h['policy_vs_chord_pct_ci95'][0]:.1f}, {h['policy_vs_chord_pct_ci95'][1]:.1f}] "
            f"at half the all-d14 compute",
            (h["cost"], h["policy_nll"]), textcoords="offset points", xytext=(14, -58),
            fontsize=8, color=INK,
            arrowprops=dict(arrowstyle="-", color=INK, lw=0.7, alpha=0.5))

ax.set_xlabel("search compute per position (d14-search equivalents)")
ax.set_ylabel("full-vocabulary NLL (held-out players)")
ax.set_title("Which positions deserve search is learnable before searching", fontsize=10)
ax.legend(fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
for ext in ("png", "svg"):
    plt.savefig(f"figures/search_policy_pareto.{ext}", dpi=200)
print("wrote search_policy_pareto (.png/.svg)")
