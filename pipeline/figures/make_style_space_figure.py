"""Cross-Elo style-space overlay from the CURRENT embeddings: the 2500+ token
table (style_token_hi) and the club-tranche post-hoc embeddings (posthoc_lostyle)
live in ONE frozen style space, so a single shared PCA covers 1000-3300 -- one
basis, one explained-variance pair, no per-chart PCA mismatch.

  python figures/make_style_space_figure.py     (run from the v2 dir)
"""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ck = torch.load("data/movehead_cache/checkpoints/base_hi/style_token_hi.pt", map_location="cpu")
spe = ck["state_dict"]["spe.weight"].numpy()          # rows 0..6998 (0 = generic)
ph = torch.load("data/movehead_cache/checkpoints/base_hi/posthoc_lostyle.pt", map_location="cpu")
n_old = ph["n_old"]
spe_new = ph["spe_new"].numpy()                        # rows n_old..max_pid

# player Elo per pid: 2500+ pool from the eval dump; club tranche from its manifest
main = pd.read_parquet("data/movehead_cache/perplayer_main.parquet", columns=["pid", "elo"])
elo_hi = main.groupby("pid").elo.mean()
lo = json.load(open("data/positions/lostyle_manifest.json"))["players"]
elo_lo = {v["id"]: v["elo"] for v in lo.values() if v["split"] == "train"}

vecs, elos = [], []
for pid, e in elo_hi.items():
    if 1 <= pid < n_old:
        vecs.append(spe[pid]); elos.append(e)
for pid, e in elo_lo.items():
    if pid >= n_old and pid - n_old < len(spe_new):
        vecs.append(spe_new[pid - n_old]); elos.append(e)
Z = np.vstack(vecs); elos = np.asarray(elos)
Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)

# one shared PCA over the combined set
Zc = Z - Z.mean(0)
U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
P = Zc @ Vt[:2].T
expl = (S[:2] ** 2) / (S ** 2).sum() * 100

fig, ax = plt.subplots(figsize=(7.2, 5.2))
order = np.argsort(elos)  # draw low Elo first so GM points stay visible
sc = ax.scatter(P[order, 0], P[order, 1], c=elos[order], cmap="viridis",
                s=6, alpha=0.55, lw=0)
cb = plt.colorbar(sc, ax=ax, shrink=0.85); cb.set_label("player mean Elo")
ax.set_xlabel(f"PC1 ({expl[0]:.1f}% var)"); ax.set_ylabel(f"PC2 ({expl[1]:.1f}% var)")
ax.set_title(f"One frozen style space, 1000--3300: shared PCA over "
             f"{len(elos):,} player embeddings", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
for ext in ("png", "svg"):
    plt.savefig(f"figures/style_space_overlay.{ext}", dpi=200)
print(f"wrote style_space_overlay: n={len(elos):,}, PC1 {expl[0]:.1f}%, PC2 {expl[1]:.1f}%; "
      f"|corr(PC1, elo)|={abs(np.corrcoef(P[:,0], elos)[0,1]):.3f} "
      f"|corr(PC2, elo)|={abs(np.corrcoef(P[:,1], elos)[0,1]):.3f}")
