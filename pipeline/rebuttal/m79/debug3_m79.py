"""Debug 4 (item 3 of the camera-ready audit): like-for-like mini run. Warm-start from the prior's
engine-free parent (PARENT), train with engine features on 40 hi2800_support shards, evaluate the
held-out gain over the prior on 3 style_query shards every 300 steps. Run once from the code root
(23M, PARENT=base_h8_tc, expand) and once from the m79 root (79M, PARENT=m79_P).
  PARENT=... SIDECAR=... python rebuttal/m79/debug3_m79.py
"""
import glob, os, sys

import numpy as np, torch

os.environ.setdefault("OUT_DIR", "/tmp/m79dbg3"); os.makedirs(os.environ["OUT_DIR"], exist_ok=True)
sys.path.insert(0, "rebuttal"); sys.path.insert(0, "rebuttal/m79")
import train_m79 as W
R = W.R
m = R.make_model()
R.load_init(m, os.environ["PARENT"])
print("tp engine cols norm after load", float(m.tp.weight[:, R.FD_BASE:R.FD_BASE + R.FD_SF].norm()), flush=True)


def cat(fs):
    D = None
    for f in fs:
        x = R.load_shard(f, R.SIDECAR)
        if x is not None:
            D = x if D is None else {k: np.concatenate([D[k], x[k]]) for k in D}
    return D


Q = R.to_gpu(cat(sorted(glob.glob("data/movehead_cache/style_query/*.npz"))[:3]), True)
Tr = R.to_gpu(cat(sorted(glob.glob("data/movehead_cache/hi2800_support/*.npz"))[::20][:40]), True)
print("train rows", len(Tr["tg"]), "query rows", len(Q["tg"]), "sf scored frac", float(Tr["tok"][..., 4].mean()), flush=True)


def held():
    m.eval(); a = b = 0.0
    with torch.no_grad():
        for i in range(0, len(Q["tg"]), 2048):
            ix = torch.arange(i, min(len(Q["tg"]), i + 2048))
            lp, ml, lm = R.fwd(m, Q, ix)
            lp3 = torch.log_softmax(ml + torch.clamp(torch.log(lm), min=-1e9), -1)
            tg = Q["tg"][ix][:, None]; a += float(-lp3.gather(1, tg).sum()); b += float(-lp.gather(1, tg).sum())
    m.train(); return round(100 * (a - b) / a, 3)


opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4)
rng = np.random.RandomState(0)
print("step 0 held-out gain%", held(), flush=True)
for step in range(1, 1501):
    ix = torch.from_numpy(rng.choice(len(Tr["tg"]), 256, replace=False))
    lp, _, _ = R.fwd(m, Tr, ix)
    loss = (-lp.gather(1, Tr["tg"][ix][:, None]).squeeze(1)).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 300 == 0:
        print("step", step, "held-out gain%", held(), "engine cols norm", round(float(m.tp.weight[:, R.FD_BASE:R.FD_BASE + R.FD_SF].norm()), 3), flush=True)
