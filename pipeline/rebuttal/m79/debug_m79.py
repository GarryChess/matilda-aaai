"""Debug (item 3 of the camera-ready audit): why the m79 runs do not learn. Run from the m79 root
(79M caches) or the code root (23M caches) with the same env as train_m79.py; trains a fresh
model for STEPS steps on a few style_support shards and prints loss, gradient norms per module,
and the spread of the per-candidate deltas.
  MODE=chain SEED=0 OUT_DIR=/tmp/x python rebuttal/m79/debug_m79.py
"""
import glob, os, sys

import numpy as np, torch

sys.path.insert(0, "rebuttal")
os.environ.setdefault("OUT_DIR", "/tmp/m79dbg")
os.makedirs(os.environ["OUT_DIR"], exist_ok=True)
sys.path.insert(0, "rebuttal/m79")
import train_m79 as W  # applies the m79 patches (hidden width)
R = W.R
m = R.make_model().to(R.dev)
print("hid", W.HID, "he0", tuple(m.he[0].weight.shape), "trainable", sum(p.numel() for p in m.parameters() if p.requires_grad))
fs = sorted(glob.glob("data/movehead_cache/style_support/*.npz"))[:4]
D = None
for f in fs:
    d = R.load_shard(f, R.SIDECAR)
    D = d if D is None else {k: np.concatenate([D[k], d[k]]) for k in D}
T = R.to_gpu(D, True)
print("rows", len(T["tg"]), "tok std per feature", T["tok"].float().std((0, 1)).numpy().round(3))
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4)
rng = np.random.RandomState(0)
for step in range(int(os.environ.get("STEPS", "400"))):
    ix = torch.from_numpy(rng.choice(len(T["tg"]), 256, replace=False))
    m.train()
    lp, ml, lm = R.fwd(m, T, ix)
    loss = (-lp.gather(1, T["tg"][ix][:, None]).squeeze(1)).mean()
    opt.zero_grad(); loss.backward()
    if step % 50 == 0:
        lp3 = torch.log_softmax(ml + torch.clamp(torch.log(lm), min=-1e9), -1)
        l3 = (-lp3.gather(1, T["tg"][ix][:, None])).mean()
        g = {n: round(float(p.grad.norm()), 5) for n, p in m.named_parameters() if p.grad is not None and n.split(".")[0] in ("le", "he", "ct", "tp", "dl", "me")}
        gg = {}
        for n, v in g.items():
            gg[n.split(".")[0]] = round(gg.get(n.split(".")[0], 0) + v, 5)
        with torch.no_grad():
            ct = m.ct(torch.cat([m.le(ml), m.ae(T["imp"][ix].float()), m.he(T["hid"][ix].float() / (T["hid"][ix].float().norm(dim=1, keepdim=True) + 1e-6)), T["tcf"][ix]], -1))
        print(step, "loss", round(float(loss), 4), "prior", round(float(l3), 4), "grads", gg, "ct norm", round(float(ct.norm(dim=1).mean()), 2), flush=True)
    opt.step()
