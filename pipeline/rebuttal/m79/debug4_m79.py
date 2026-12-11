"""Debug 5 (item 3 of the camera-ready audit): from-scratch training, engine-free, on the
base_h8_tc-style pool (style_support + base_extra, no rapid upweight). Prints the held-out gain
over the prior on 3 style_query shards, the context-token norm and the spread of the
per-candidate deltas (0 = collapsed) every 500 steps. Run from the code root (23M) or the m79
root (79M).  STEPS=4000 python rebuttal/m79/debug4_m79.py
"""
import glob, os, sys

import numpy as np, torch

os.environ.setdefault("OUT_DIR", "/tmp/m79dbg4"); os.makedirs(os.environ["OUT_DIR"], exist_ok=True)
sys.path.insert(0, "rebuttal"); sys.path.insert(0, "rebuttal/m79")
import train_m79 as W
R = W.R
m = R.make_model()


def cat(fs):
    D = None
    for f in fs:
        x = R.load_shard(f, R.SIDECAR)
        if x is not None:
            D = x if D is None else {k: np.concatenate([D[k], x[k]]) for k in D}
    return D


Q = R.to_gpu(cat(sorted(glob.glob("data/movehead_cache/style_query/*.npz"))[:3]), False)
fs = sorted(glob.glob("data/movehead_cache/style_support/*.npz"))[::25] + sorted(glob.glob("data/movehead_cache/base_extra/*.npz"))[::25]
Tr = R.to_gpu(cat(fs), False)
print("train rows", len(Tr["tg"]), flush=True)


def held():
    m.eval(); a = b = 0.0; spr = []; ctn = []
    with torch.no_grad():
        for i in range(0, len(Q["tg"]), 2048):
            ix = torch.arange(i, min(len(Q["tg"]), i + 2048))
            lp, ml, lm = R.fwd(m, Q, ix)
            lp3 = torch.log_softmax(ml + torch.clamp(torch.log(lm), min=-1e9), -1)
            tg = Q["tg"][ix][:, None]; a += float(-lp3.gather(1, tg).sum()); b += float(-lp.gather(1, tg).sum())
            d = (lp - lp3).gather(1, Q["ci"][ix]); v = Q["val"][ix] > 0
            spr.append(float(torch.stack([d[r][v[r]].std() for r in range(0, len(ix), 16)]).mean()))
            hb = Q["hid"][ix].float(); hb = hb / (hb.norm(dim=1, keepdim=True) + 1e-6)
            ctn.append(float(m.ct(torch.cat([m.le(ml), m.ae(Q["imp"][ix].float()), m.he(hb), Q["tcf"][ix]], -1)).norm(dim=1).mean()))
    m.train(); return round(100 * (a - b) / a, 3), round(np.mean(spr), 4), round(np.mean(ctn), 1)


opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4)
rng = np.random.RandomState(0); m.train()
for step in range(1, int(os.environ.get("STEPS", "4000")) + 1):
    ix = torch.from_numpy(rng.choice(len(Tr["tg"]), 256, replace=False))
    lp, _, _ = R.fwd(m, Tr, ix)
    loss = (-lp.gather(1, Tr["tg"][ix][:, None]).squeeze(1)).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0:
        g, s, c = held()
        print("step", step, "held-out gain%", g, "cand delta spread", s, "ct norm", c, flush=True)
