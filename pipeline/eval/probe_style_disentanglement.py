"""V2-E8 (first check): is the trained style token Elo-disentangled?

Loads the trained embedding table (style_token_v1.pt) + player ratings from
style_players.json, fits a cross-validated ridge regression predicting a
player's mean rating from their (L2-normalized) embedding, and reports R^2
against a shuffled-rating control. Mirrors paper-2 E5 (v1 result: R^2=0.06).
Pure numpy (closed-form ridge, 5-fold CV) - no sklearn dependency.
"""
import json, numpy as np, torch

ck = torch.load("data/movehead_cache/checkpoints/legacy_14M/style_token_v1.pt", map_location="cpu")
emb = ck["state_dict"]["spe.weight"].numpy()          # (P+1, d); row 0 = generic
manifest = json.load(open("data/positions/style_players.json"))
ids, y = [], []
for p, v in manifest["players"].items():
    if v["split"] == "train" and v.get("rating") and 0 < v["id"] < len(emb):
        ids.append(v["id"]); y.append(v["rating"])
X = emb[np.array(ids)]
X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
y = np.asarray(y, np.float64)
print(f"players={len(y)}  dim={X.shape[1]}  rating mean={y.mean():.0f} sd={y.std():.0f}")


def cv_r2(X, y, lam=1.0, k=5, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, k)
    press, tss = 0.0, 0.0
    for f in folds:
        tr = np.setdiff1d(idx, f)
        Xt, yt = X[tr], y[tr]
        mu_x, mu_y = Xt.mean(0), yt.mean()
        A = Xt - mu_x
        w = np.linalg.solve(A.T @ A + lam * np.eye(X.shape[1]), A.T @ (yt - mu_y))
        pred = (X[f] - mu_x) @ w + mu_y
        press += ((y[f] - pred) ** 2).sum()
        tss += ((y[f] - y[f].mean()) ** 2).sum()
    return 1 - press / tss


r2 = max(cv_r2(X, y, lam) for lam in (0.1, 1.0, 10.0))
rng = np.random.RandomState(1)
r2_shuf = max(cv_r2(X, rng.permutation(y), lam) for lam in (0.1, 1.0, 10.0))
print(f"rating-from-embedding CV R^2 = {r2:.3f}   (shuffled control = {r2_shuf:.3f})")
print("PCA-vs-rating correlations:")
Xc = X - X.mean(0)
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
for i in range(3):
    pc = Xc @ Vt[i]
    r = np.corrcoef(pc, y)[0, 1]
    print(f"  PC{i+1} (var {S[i]**2/ (S**2).sum():.0%}): r = {r:+.2f}")
json.dump({"n_players": len(y), "r2": r2, "r2_shuffled": r2_shuf},
          open("data/movehead_cache/style_disentanglement.json", "w"), indent=1)
