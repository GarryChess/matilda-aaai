"""Interim reproduction check in NLL terms: twin C (3 seeds) on July 800-node Lc0 features vs the
CPU-blas re-run (fresh NN cache per 50-row chunk) and the GPU-cuda re-run, on the same rows.
  python rebuttal/lc0/interim800.py RUNS_DIR [RUN_PREFIX=lc0f8 SIDECAR ...]"""
import glob, sys
import numpy as np

R = sys.argv[1]
PRE = sys.argv[2] if len(sys.argv) > 2 else "lc0f8"
SCS = sys.argv[3:] or ["sf_sidecar_lc0_n800", "sf_sidecar_lc0_gpu800p"]


def load(f):
    z = np.load(f)
    k = np.char.add(np.char.add(z["shard_files"][z["shard"]], ":"), z["row"].astype(str))
    return {kk: v for kk, v in zip(k, zip(z["elo"], z["pid"], z["nll3"], z["nllb"], z["sfv"]))}


ref = [load(f) for f in sorted(glob.glob(f"{R}/twin_C_s*/eval_twin_style_query2800_sf_sidecar_lc0.npz"))]
for sc in SCS:
    new = [load(f) for f in sorted(glob.glob(f"{R}/{PRE}_C_s*/eval_lc0f_style_query_{sc}.npz"))]
    if len(new) != len(ref):
        print(sc, "missing seeds", len(new)); continue
    keys = sorted(k for k in ref[0] if k in new[0] and new[0][k][4] == 1)
    elo = np.array([ref[0][k][0] for k in keys]); pid = np.array([ref[0][k][1] for k in keys])
    n3 = np.array([ref[0][k][2] for k in keys])
    for lo, hi in ((2800, 4000), (2800, 2900), (2900, 3000), (3000, 4000)):
        m = (elo >= lo) & (elo < hi)
        g = lambda D: [100 * (n3[m].mean() - np.array([d[k][3] for k in keys])[m].mean()) / n3[m].mean() for d in D]
        a, b = g(ref), g(new)
        d = np.array(b) - np.array(a)
        print(f"{sc} {lo}-{hi} n={m.sum()}: july {np.mean(a):.3f}+-{np.std(a, ddof=1):.3f}  rerun {np.mean(b):.3f}+-{np.std(b, ddof=1):.3f}"
              f"  paired diff per seed {np.round(d, 3)}")
