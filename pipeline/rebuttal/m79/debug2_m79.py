"""Debug 2 (item 3 of the camera-ready audit): do the m79 checkpoints differ from the parent, and
what is their held-out gain? Run from the m79 root. Prints per-module weight differences and the
NLL of each checkpoint vs the 79M prior on 3 style_query shards (strict-clean rows).
  python rebuttal/m79/debug2_m79.py
"""
import glob, os, sys

import numpy as np, torch

os.environ.setdefault("OUT_DIR", "/tmp/m79dbg2"); os.makedirs(os.environ["OUT_DIR"], exist_ok=True)
sys.path.insert(0, "rebuttal"); sys.path.insert(0, "rebuttal/m79")
import train_m79 as W
R = W.R
RUNS = "../runs"
cks = {"parent": f"{RUNS}/m79_P/base_hi.pt", "P_ep1": f"{RUNS}/m79_P/base_hi_ep1.pt",
       "W0_ep1": f"{RUNS}/m79_W_s0/base_hi_ep1.pt", "N0_ep1": f"{RUNS}/m79_N_s0/base_hi_ep1.pt"}
sds = {k: torch.load(v, map_location="cpu") for k, v in cks.items() if os.path.exists(v)}
p = sds["parent"]
for k, sd in sds.items():
    d = {}
    for n, v in sd.items():
        if n in p and v.shape == p[n].shape and v.dtype.is_floating_point:
            d[n.split(".")[0]] = round(d.get(n.split(".")[0], 0) + float((v - p[n]).norm()), 4)
    print(k, "diff vs parent", d, flush=True)
fs = sorted(glob.glob("data/movehead_cache/style_query/*.npz"))[:3]
D = None
for f in fs:
    x = R.load_shard(f, R.SIDECAR)
    D = x if D is None else {k: np.concatenate([D[k], x[k]]) for k in D}
for k, sd in sds.items():
    for eng in (True, False):
        m = R.make_model()
        R.load_init(m, cks[k]) if k != "parent" or True else None
        m.eval(); T = R.to_gpu(D, eng); tot = tot3 = 0.0; n = len(T["tg"]); dsd = []
        with torch.no_grad():
            for i in range(0, n, 1024):
                ix = torch.arange(i, min(n, i + 1024))
                lp, ml, lm = R.fwd(m, T, ix)
                lp3 = torch.log_softmax(ml + torch.clamp(torch.log(lm), min=-1e9), -1)
                tg = T["tg"][ix][:, None]
                tot += float(-lp.gather(1, tg).sum()); tot3 += float(-lp3.gather(1, tg).sum())
                dsd.append(float((lp - lp3).abs().max(1).values.mean()))
        print(k, "engine" if eng else "noeng", "n", n, "gain%", round(100 * (tot3 - tot) / tot3, 3), "mean max|dlogp|", round(np.mean(dsd), 4), flush=True)
