"""Breakdown figures from breakdowns.json + famous_players.json:
  ply_curves.{png,svg}     -- base + identity gain vs ply bucket (CI bands)
  rank_conditioning.{png,svg} -- gain by played move's Maia-3 rank
  move_classes.{png,svg}   -- forest plot over move classes
  engine_split.{png,svg}   -- engine-move vs non-engine rows (the mechanism)
  famous_players.{png,svg} -- tier progression per famous player

  python figures/make_breakdown_figures.py   (run from pipeline/)
"""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GRAY, GREEN = "#2B5D95", "#2E8B57", "#8A94A1", "#2E8B57"  # diagram-aligned; identity=green
import os
def _j(*paths):
    for x in paths:
        if os.path.exists(x): return json.load(open(x))
    raise FileNotFoundError(paths)
d = _j("data/movehead_cache/breakdowns_elite.json", "data/movehead_cache/breakdowns.json")["conditions"]


def get(c, metric="base", pop="all"):
    o = d[c][pop][metric]
    return (o["pct"], o["ci95"][0], o["ci95"][1]) if o else (np.nan,) * 3


# ---- 1. ply curves ----
PLY = ["ply_0-10", "ply_10-20", "ply_20-30", "ply_30-40", "ply_40-60", "ply_60-up"]
x = np.arange(len(PLY))
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for metric, color, label in (("base", BLUE, "Matilda vs Maia-3"), ("identity", ORANGE, "identity (personal vs generic)")):
    y, lo, hi = zip(*[get(c, metric) for c in PLY])
    y, lo, hi = map(np.array, (y, lo, hi))
    ax.plot(x, y, "o-", color=color, lw=1.8, ms=4.5, label=label)
    ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0)
ax.set_xticks(x); ax.set_xticklabels([c[4:] for c in PLY], fontsize=8.5)
ax.set_xlabel("ply bucket"); ax.set_ylabel("relative NLL gain (%)")
ax.set_title("Base wins in the mid-to-late game; identity lives in the opening", fontsize=10)
ax.axhline(0, color="k", lw=0.6); ax.legend(fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
for ext in ("png", "svg"):
    plt.savefig(f"figures/ply_curves.{ext}", dpi=200)
plt.close()

# ---- 2. rank conditioning ----
RANK = ["rank_1", "rank_2", "rank_3-5", "rank_6-16", "rank_outside"]
y, lo, hi = map(np.array, zip(*[get(c) for c in RANK]))
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.bar(np.arange(len(RANK)), y, 0.6, yerr=[y - lo, hi - y], color=BLUE, capsize=3)
ax.set_xticks(np.arange(len(RANK)))
ax.set_xticklabels(["1st", "2nd", "3rd-5th", "6th-16th", "outside\ntop-16"], fontsize=8.5)
ax.set_xlabel("played move's rank in Maia-3's prior")
ax.set_ylabel("Matilda's gain vs Maia-3 (%)")
ax.set_title("Re-ranking pays exactly where the prior was wrong", fontsize=10)
ax.axhline(0, color="k", lw=0.6); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
for ext in ("png", "svg"):
    plt.savefig(f"figures/rank_conditioning.{ext}", dpi=200)
plt.close()

# ---- 3. move classes forest ----
CLS = [("class_quiet_pawn", "quiet pawn move"), ("class_castle", "castling"),
       ("class_check", "checking move"), ("class_mate", "checkmate"),
       ("class_rook_open", "rook to open file"), ("class_rook_semiopen", "rook to semi-open file"),
       ("class_knight_threat", "knight threatens R/Q"), ("class_knight_fork", "knight fork"),
       ("class_knight_defend", "knight defends")]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
yy = np.arange(len(CLS))[::-1]
for i, (c, label) in enumerate(CLS):
    for metric, color, off, lbl in (("base", BLUE, 0.17, "Matilda vs Maia-3"),
                                    ("identity", ORANGE, -0.17, "identity (personal vs generic)")):
        v, lo_, hi_ = get(c, metric)
        ax.errorbar(v, yy[i] + off, xerr=[[v - lo_], [hi_ - v]], fmt="o", color=color, ms=4.5,
                    capsize=2.5, label=lbl if i == 0 else None)
ax.set_yticks(yy); ax.set_yticklabels([l for _, l in CLS], fontsize=8.5)
ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("relative NLL gain (%)")
ax.legend(loc="upper right", fontsize=8, frameon=False)
ax.set_title("Gains by move class (95% player-bootstrap CIs)", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
for ext in ("png", "svg"):
    plt.savefig(f"figures/move_classes.{ext}", dpi=200)
plt.close()

# ---- 4. engine split ----
fig, ax = plt.subplots(figsize=(5.6, 3.4))
conds = [("sf_scored_engine_move", "played move =\nStockfish #1"), ("sf_scored_non_engine", "played move $\\neq$\nStockfish #1")]
for i, (c, label) in enumerate(conds):
    for metric, color, off in (("base", BLUE, -0.18), ("identity", ORANGE, 0.18)):
        v, lo_, hi_ = get(c, metric)
        ax.bar(i + off, v, 0.32, yerr=[[v - lo_], [hi_ - v]], color=color, capsize=3,
               label=("Matilda" if i == 0 else None) if metric == "base" else ("identity" if i == 0 else None))
ax.set_xticks([0, 1]); ax.set_xticklabels([l for _, l in conds], fontsize=8.5)
ax.axhline(0, color="k", lw=0.6); ax.set_ylabel("relative NLL gain (%)")
ax.set_title("The mechanism: betting on engine-aligned play ($2800+$ rows)", fontsize=9.5)
ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
for ext in ("png", "svg"):
    plt.savefig(f"figures/engine_split.{ext}", dpi=200)
plt.close()

# ---- 5. famous players ----
fp = _j("data/movehead_cache/famous_players_elite.json", "data/movehead_cache/famous_players.json")["players"]
names = [e["real_name"] for e in fp.values()]
tiers = [("twinA", GRAY, "no-engine control"), ("base", "#7FA5CB", "Base (intermediate)"),
         ("elite", BLUE, "Matilda"), ("personal", GREEN, "Matilda+personal")]
x = np.arange(len(names)); w = 0.2
fig, ax = plt.subplots(figsize=(8.6, 3.8))
for j, (t, color, label) in enumerate(tiers):
    ax.bar(x + (j - 1.5) * w, [e[t]["vs_m3_pct"] for e in fp.values()], w, color=color, label=label)
ax.set_xticks(x); ax.set_xticklabels([n.split()[-1] for n in names], fontsize=8.5)
ax.axhline(0, color="k", lw=0.6); ax.set_ylabel("gain vs Maia-3 (%)")
ax.set_title("Famous-player case studies (held-out rows; n varies, see table)", fontsize=10)
ax.legend(fontsize=8, frameon=False, ncol=4); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
for ext in ("png", "svg"):
    plt.savefig(f"figures/famous_players.{ext}", dpi=200)
print("wrote ply_curves, rank_conditioning, move_classes, engine_split, famous_players")
