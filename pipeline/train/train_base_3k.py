"""base_3k: warm-start from base_hi, fine-tune on the hi3k tranche (mover >= 3000,
532 players, SF-annotated by wave-5) + ~10% replay of the general mix (every 10th
shard of style_support/base_extra/hi2800_support — deterministic) so 2500-3000
performance doesn't regress. Saves a SEPARATE checkpoint (base_hi untouched).

Usage: .venv/bin/python train/train_base_3k.py [epochs=3] [lr=1e-4]
Saves data/movehead_cache/checkpoints/base_elite/base_3k.pt (+ per-epoch eval on hi3k_query and a
2500-2800 forgetting guard from style_query).
"""
import glob, json, sys
import numpy as np
import torch
import torch.nn as nn
for _d in ("lib", "train", "eval"): sys.path.insert(0, _d)
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
LR = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-4
# sibling trainers parse sys.argv at import time; '1e-4' crashes their int()
sys.argv = sys.argv[:1]
from train_base_tc import TXTC, dev, BUF
from train_sf_smoke import FD_BASE, FD_SF, tensors_sf
from train_base_hi import load_all, to


def main():
    hi3k = sorted(glob.glob("data/movehead_cache/hi3k_support/*.npz"))
    replay = []
    for d in ("style_support", "base_extra", "hi2800_support"):
        replay += sorted(glob.glob(f"data/movehead_cache/{d}/*.npz"))[::10]  # every 10th shard
    train_files = hi3k + replay
    q_3k = sorted(glob.glob("data/movehead_cache/hi3k_query/*.npz"))
    q_guard = sorted(glob.glob("data/movehead_cache/style_query/*.npz"))[::5]  # forgetting guard
    print(f"dev={dev} hi3k={len(hi3k)} replay={len(replay)} q_3k={len(q_3k)} q_guard={len(q_guard)} lr={LR}", flush=True)

    m = TXTC(heads=8)
    m.tp = nn.Linear(FD_BASE + FD_SF + 32, m.tp.out_features)
    m = m.to(dev)
    sd = {k: v for k, v in torch.load("data/movehead_cache/checkpoints/base_hi/base_hi.pt", map_location=dev).items() if not k.startswith("sp")}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith("sp") for k in missing), (missing, unexpected)
    for n_, p_ in m.named_parameters():
        p_.requires_grad = not n_.startswith("sp")
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=LR, weight_decay=1e-4)
    print(f"params={sum(p.numel() for p in m.parameters() if p.requires_grad)/1e6:.2f}M (warm from base_hi)", flush=True)

    def eval_set(files, bands):
        nll3, nllb, t1b, elos = [], [], [], []
        with torch.no_grad():
            for qf in range(0, len(files), BUF):
                T = tensors_sf(load_all(files[qf:qf+BUF]), True)
                for i in range(0, len(T["tg"]), 1024):
                    b = to(T, slice(i, i+1024))
                    lp3 = torch.log_softmax(b["ml"] + torch.clamp(torch.log(b["lm"]), min=-1e9), -1)
                    lpb = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], pid=None, style=False)
                    nll3.append((-lp3.gather(1, b["tg"][:, None])).squeeze(1).cpu())
                    nllb.append((-lpb.gather(1, b["tg"][:, None])).squeeze(1).cpu())
                    t1b.append((lpb.argmax(1) == b["tg"]).cpu())
                elos.append(T["elo"]); del T
        n3 = torch.cat(nll3).numpy(); nb = torch.cat(nllb).numpy(); el = np.concatenate(elos)
        out = {}
        for lo, hi in bands:
            mk = (el >= lo) & (el < hi)
            if mk.sum() > 200:
                out[f"{lo}-{hi}"] = round(float(100*(n3[mk].mean()-nb[mk].mean())/n3[mk].mean()), 3)
        out["top1"] = round(float(torch.cat(t1b).numpy().mean()), 4)
        return out

    def evaluate():
        m.eval()
        return {"hi3k": eval_set(q_3k, [(2800, 3000), (3000, 3100), (3100, 4000), (3000, 4000)]),
                "guard": eval_set(q_guard, [(2500, 2600), (2600, 2800), (2500, 4000)])}

    print(f"[base_3k ep 0 = base_hi baseline] {json.dumps(evaluate())}", flush=True)
    rng = np.random.RandomState(0)
    for ep in range(EPOCHS):
        order = train_files.copy(); rng.shuffle(order); m.train()
        for bstart in range(0, len(order), BUF):
            B = tensors_sf(load_all(order[bstart:bstart+BUF]), True); n = len(B["tg"])
            idx = np.arange(n); rng.shuffle(idx)
            for i in range(0, len(idx), 256):
                b = to(B, idx[i:i+256])
                lp = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], pid=None, style=False)
                loss = (-lp.gather(1, b["tg"][:, None]).squeeze(1)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            del B
        print(f"[base_3k ep {ep+1}] {json.dumps(evaluate())}", flush=True)
        torch.save(m.state_dict(), "data/movehead_cache/checkpoints/base_elite/base_3k.pt")
    print("BASE_3K DONE", flush=True)


if __name__ == "__main__":
    main()
