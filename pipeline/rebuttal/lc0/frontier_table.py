"""Lc0 node-budget frontier, step 5: % NLL gain over Maia-3 per Elo band on the strict 2800+
style_query rows (n=38,884), mean +- sd over seeds, from the per-row eval dumps.
  frontier rows : runs/lc0f_{C,B}_s*/eval_lc0f_style_query_<sidecar>.npz   (MODE=eval, zero-shot)
  references    : runs/twin_{C,B}_s*/eval_twin_style_query2800_<sidecar>.npz (July features)
Each frontier row also gets its paired difference vs the arm's July-Lc0 reference on the same rows
(seed-averaged, player-bootstrap 95% CI, 2000 reps, seed 23).

  python rebuttal/lc0/frontier_table.py RUNS_DIR [RUN_PREFIX=lc0f] > frontier.json
(lc0f3k = the 3000+ sub-frontier: budgets re-run on the 1,569 strict 3000+ rows only; references and
paired differences are then restricted to those rows.)
"""
import glob, json, sys
import numpy as np

RUNS = sys.argv[1]
PRE = sys.argv[2] if len(sys.argv) > 2 else "lc0f"
BANDS = [(2800, 2900), (2900, 3000), (3000, 4000), (2800, 4000)]


def rows(f):
    """per-row (key, elo, pid, nll3, nllb) of the strict 2800+ annotated rows, sorted by key"""
    z = np.load(f)
    mk = (z["elo"] >= 2800) & (z["sfv"] == 1)
    key = np.char.add(np.char.add(z["shard_files"][z["shard"][mk]], ":"), z["row"][mk].astype(str))
    o = np.argsort(key)
    return key[o], z["elo"][mk][o], z["pid"][mk][o], z["nll3"][mk][o], z["nllb"][mk][o]


def paired(fs_new, fs_ref, lo=2800, reps=2000, seed=23):
    """seed-averaged gain(new) - gain(ref) on rows with elo >= lo, with a player-bootstrap CI"""
    A = [rows(f) for f in fs_new]; B = [rows(f) for f in fs_ref]
    k0 = np.intersect1d(A[0][0], B[0][0])  # sub-frontier: the reference restricted to its rows
    sub = lambda X: tuple(x[np.searchsorted(X[0], k0)] for x in X)
    A = [sub(a) for a in A]; B = [sub(b) for b in B]
    assert all((a[0] == k0).all() for a in A + B), "row sets differ"
    m = A[0][1] >= lo
    pid, n3 = A[0][2][m], A[0][3][m]
    nb_new = np.mean([a[4] for a in A], 0)[m]; nb_ref = np.mean([b[4] for b in B], 0)[m]
    g, inv = np.unique(pid, return_inverse=True)
    s3, sn, sr = (np.bincount(inv, x) for x in (n3, nb_new, nb_ref))
    d = lambda w: 100 * ((w @ sr) - (w @ sn)) / (w @ s3)
    rng = np.random.default_rng(seed)
    bs = [d(np.bincount(rng.integers(0, len(g), len(g)), minlength=len(g))) for _ in range(reps)]
    return [round(float(d(np.ones(len(g)))), 3), round(float(np.quantile(bs, .025)), 3), round(float(np.quantile(bs, .975)), 3)]


def gains(f, keys=None):
    _, elo, _, n3, nb = rows(f) if keys is None else tuple(x[np.isin(rows(f)[0], keys)] for x in rows(f))
    out = {"n": int(len(elo))}
    for lo, hi in BANDS:
        b = (elo >= lo) & (elo < hi)
        if b.sum():
            out[f"{lo}-{hi}"] = 100 * (n3[b].mean() - nb[b].mean()) / n3[b].mean()
    return out


res = {}
for arm in ("C", "B"):
    pats = {"july_" + sc: f"{RUNS}/twin_{arm}_s*/eval_twin_style_query2800_{sc}.npz"
            for sc in ("sf_sidecar_lc0", "sf_sidecar")}
    for f in glob.glob(f"{RUNS}/{PRE}_{arm}_s0/eval_lc0f_style_query_*.npz"):
        sc = f.split("eval_lc0f_style_query_")[1][:-4]
        pats[sc] = f"{RUNS}/{PRE}_{arm}_s*/eval_lc0f_style_query_{sc}.npz"
    keys = None
    if PRE != "lc0f":  # sub-frontier: every row restricted to the re-annotated subset
        fs = [p for n, p in pats.items() if not n.startswith("july")]
        keys = rows(sorted(glob.glob(fs[0]))[0])[0] if fs and glob.glob(fs[0]) else None
    for name, p in sorted(pats.items()):
        rs = [gains(f, keys) for f in sorted(glob.glob(p))]
        if not rs:
            continue
        res[f"twin_{arm}/{name}"] = {"seeds": len(rs), "n": rs[0]["n"], **{
            k: [round(float(np.mean([r[k] for r in rs])), 3), round(float(np.std([r[k] for r in rs], ddof=1)), 3)]
            for k in rs[0] if k != "n"}}
        if name.startswith("july"):
            continue
        for rname in ("july_sf_sidecar_lc0", "july_sf_sidecar"):
            ref = sorted(glob.glob(pats[rname]))
            if len(ref) == len(rs):
                for lo in (2800, 3000):
                    res[f"twin_{arm}/{name}"][f"d_vs_{rname[5:]}_{lo}+"] = paired(sorted(glob.glob(p)), ref, lo)
json.dump(res, sys.stdout, indent=1)
