"""v2 Elo-disentanglement figure: two-panel PCA, each population in ITS OWN
basis, colored by player mean Elo -- the visual companion to the two-regime
probe (club post-hoc R2=0.118 vs 2500+ token R2=0.161 above Maia-3's rating
ceiling).

  python figures/make_disentanglement_figure.py     (run from the v2 dir)
"""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import torch

import os
BLUES = LinearSegmentedColormap.from_list("blues_trunc", plt.cm.Blues(np.linspace(0.40, 1.0, 256)))
def _load(*paths):
    for q in paths:
        if os.path.exists(q):
            return torch.load(q, map_location="cpu")
    raise FileNotFoundError(paths)
ck = _load("data/movehead_cache/checkpoints/base_elite/style_token_3k.pt",
           "data/movehead_cache/checkpoints/base_hi/style_token_hi.pt")
spe = ck["state_dict"]["spe.weight"].numpy()
ph = _load("data/movehead_cache/checkpoints/base_hi/posthoc_lostyle_3k.pt",
           "data/movehead_cache/checkpoints/base_hi/posthoc_lostyle.pt")
n_old = ph["n_old"]; spe_new = ph["spe_new"].numpy()
main = pd.read_parquet("data/movehead_cache/perplayer_main.parquet", columns=["pid", "elo"]).groupby("pid").elo.mean()
lo = {v["id"]: v["elo"] for v in json.load(open("data/positions/lostyle_manifest.json"))["players"].values()
      if v["split"] == "train"}


def pca2(Z):
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    Zc = Z - Z.mean(0)
    U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    return Zc @ Vt[:2].T, (S[:2] ** 2) / (S ** 2).sum() * 100


club = [(pid - n_old, e) for pid, e in lo.items() if pid >= n_old and pid - n_old < len(spe_new)]
gm = [(pid, e) for pid, e in main.items() if 1 <= pid < n_old]
panels = [("club tranche (1000--2500), post-hoc fit", np.vstack([spe_new[i] for i, _ in club]),
           np.array([e for _, e in club]), "$R^2$=0.12: Elo-clean"),
          ("2500+ pool, jointly-trained token", np.vstack([spe[p] for p, _ in gm]),
           np.array([e for _, e in gm]), "$R^2$=0.16: absorbs skill above Maia-3's 2600 bin")]

fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
for ax, (title, Z, e, note) in zip(axes, panels):
    P, expl = pca2(Z)
    o = np.argsort(e)
    sc = ax.scatter(P[o, 0], P[o, 1], c=e[o], cmap=BLUES, s=6, alpha=0.75, lw=0)
    plt.colorbar(sc, ax=ax, shrink=0.8).set_label("player mean Elo")
    ax.set_xlabel(f"PC1 ({expl[0]:.1f}% var)"); ax.set_ylabel(f"PC2 ({expl[1]:.1f}% var)")
    ax.set_title(f"{title}\n{note}", fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
for ext in ("png", "svg"):
    plt.savefig(f"figures/disentanglement_v2.{ext}", dpi=200)
print("wrote disentanglement_v2.{png,svg}")
