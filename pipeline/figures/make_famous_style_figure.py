"""Famous GMs inside the final (Matilda) style space: PCA of the
style_token_3k embedding table over all trained 2500+ players (background,
colored by mean Elo like fig:disent), with the six publicly-attributed GM
accounts of eval_famous.py highlighted and labeled by real name.

  python figures/make_famous_style_figure.py    (run from pipeline/)

Writes figures/famous_style_space.{png,svg}.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import torch
BLUES = LinearSegmentedColormap.from_list("blues_trunc", plt.cm.Blues(np.linspace(0.40, 1.0, 256)))

FAMOUS = {
    "DrNykterstein": "Carlsen",
    "alireza2003": "Firouzja",
    "Vladimirovich9000": "Dubov",
    "Zhigalko_Sergei": "Zhigalko",
    "Msb2": "Bluebaum",
    "GABUZYAN_CHESSMOOD": "Gabuzyan",
}

ck = torch.load("data/movehead_cache/checkpoints/base_elite/style_token_3k.pt", map_location="cpu")
spe = ck["state_dict"]["spe.weight"].numpy()

pid = {}
for src, get in (("style_players_tc.json", lambda m: {p: v["id"] for p, v in m["players"].items()}),
                 ("hi2800_manifest.json", lambda m: m.get("pid_new", {})),
                 ("hi3k_manifest.json", lambda m: m.get("pid_new", {}))):
    m = json.load(open(f"data/positions/{src}"))
    for p, i in get(m).items():
        pid.setdefault(p, i)

sp = json.load(open("data/positions/style_players_tc.json"))["players"]
ids, elos = [], []
for e in sp.values():
    if e["split"] == "train" and 0 < e["id"] < len(spe) and "rating" in e:
        ids.append(e["id"]); elos.append(e["rating"])
ids = np.array(ids); elos = np.array(elos)
X = spe[ids]
X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
nz = np.abs(X).sum(1) > 0
X, ids, elos = X[nz], ids[nz], elos[nz]

mu = X.mean(0)
Xc = X - mu
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
P = Xc @ Vt[:2].T
ev = (S[:2] ** 2) / (S ** 2).sum()

fig, ax = plt.subplots(figsize=(7.2, 5.2))
sc = ax.scatter(P[:, 0], P[:, 1], c=elos, cmap=BLUES, s=5, alpha=0.5, lw=0)
plt.colorbar(sc, ax=ax, label="player mean Elo", shrink=0.8)

_low = {k.lower(): v for k, v in pid.items()}
OFFS = {"Carlsen": (-60, 6), "Firouzja": (-66, -16), "Dubov": (8, 6),
        "Zhigalko": (9, -16), "Bluebaum": (9, 6), "Gabuzyan": (-70, 2)}
for user, label in FAMOUS.items():
    p = pid.get(user) or _low.get(user.lower())
    if p is None or not (0 < int(p) < len(spe)):
        print(f"  (skip {user}: no pid)")
        continue
    x = spe[int(p)]
    if np.abs(x).sum() == 0:
        print(f"  (skip {user}: untrained row)")
        continue
    x = x / (np.linalg.norm(x) + 1e-9)
    q = (x - mu) @ Vt[:2].T
    ax.scatter(q[0], q[1], marker="D", s=110, c="white",
               edgecolors="#1F2937", linewidths=1.4, zorder=6)
    ax.annotate(label, (q[0], q[1]), xytext=OFFS.get(label, (8, 8)),
                textcoords="offset points", fontsize=9.5, fontweight="semibold", zorder=7,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="0.55", lw=0.6, alpha=0.85))
ax.set_xlabel(f"PC1 ({100*ev[0]:.0f}% var)")
ax.set_ylabel(f"PC2 ({100*ev[1]:.0f}% var)")
ax.set_title("Famous grandmasters in the learned style space", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
for ext in ("png", "svg"):
    plt.savefig(f"figures/famous_style_space.{ext}", dpi=200)
print("wrote famous_style_space.{png,svg}")
