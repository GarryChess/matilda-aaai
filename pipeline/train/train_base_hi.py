"""base_hi: the canonical paper base model, from scratch.

Data: style_support + base_extra + hi2800_support + loelo_train (low-Elo regularizer).
Features: Maia-3 context (logits/hidden/attention) + TC pair; candidate tokens carry
4 Maia dims + 5 SF dims (sf_valid gates rows without annotations: 2800+ rows from
waves 1-3 and 2500+ rapid rows from wave 4 have real SF; the rest zeros).
Rapid rows oversampled RAPID_X times per epoch (Maia-3 is weakest on rapid).

Eval per epoch: style_query + hi2800_query, full-vocab rel-NLL vs Maia-3 by band
(2500..3000+) and by time class.

Usage: .venv/bin/python train/train_base_hi.py [epochs] [rapid_x]
Saves data/movehead_cache/checkpoints/base_hi/base_hi.pt
"""
import glob, json, sys, numpy as np, torch

for _d in ("lib", "train", "eval"): sys.path.insert(0, _d)
from train_base_tc import TXTC, tc_lookup, dev, BUF
from train_sf_smoke import tensors_sf, sf_lookup, KEYS, FD_BASE, FD_SF
import torch.nn as nn


import os as _os


def _keep_mask(f):
    """Name-based per-shard KEEP mask (tools/build_exclusion_masks.py); None = keep all."""
    if _os.environ.get("INCLUDE_BOTS") == "1":
        return None
    mp = "data/movehead_cache/exclusion_masks/" + f.split("/")[-1].replace(".npz", ".npy")
    if not _os.path.exists(mp):
        return None
    m = np.load(mp)
    return None if m.all() else m


def load_all(fs):
    acc = {k: [] for k in KEYS + ("tc_base", "tc_inc", "sf_cp", "sf_rank", "sf_valid")}
    for f in fs:
        z = np.load(f)
        n = len(z["target"])
        tb, ti = tc_lookup(f)
        cp, rk, val = sf_lookup(f, n)
        keep = _keep_mask(f)
        for k in KEYS:
            a = z[k] if k in z else np.full(n, -1, np.int32)
            acc[k].append(a[keep] if keep is not None else a)
        tb2 = np.asarray(tb); ti2 = np.asarray(ti)
        if keep is not None and tb2.ndim:
            tb2, ti2 = tb2[keep], ti2[keep]
        acc["tc_base"].append(tb2); acc["tc_inc"].append(ti2)
        for nm, a in (("sf_cp", cp), ("sf_rank", rk), ("sf_valid", val)):
            acc[nm].append(a[keep] if keep is not None else a)
    return {k: np.concatenate(v) for k, v in acc.items()}


def to(b, ix):
    return {k: (v[ix].to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}


def main():
    EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    RAPID_X = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    train_files = []
    for d in ("style_support", "base_extra", "hi2800_support", "loelo_train"):
        train_files += sorted(glob.glob(f"data/movehead_cache/{d}/*.npz"))
    q_std = sorted(glob.glob("data/movehead_cache/style_query/*.npz"))
    q_hi = sorted(glob.glob("data/movehead_cache/hi2800_query/*.npz"))
    print(f"dev={dev} train shards={len(train_files)} q_std={len(q_std)} q_hi={len(q_hi)} rapid_x={RAPID_X}", flush=True)

    m = TXTC(heads=8)
    m.tp = nn.Linear(FD_BASE + FD_SF + 32, m.tp.out_features)  # scratch, SF dims native
    m = m.to(dev)
    for n_, p_ in m.named_parameters():
        p_.requires_grad = not n_.startswith("sp")
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4)
    print(f"params={sum(p.numel() for p in m.parameters() if p.requires_grad)/1e6:.2f}M", flush=True)

    def eval_set(files, bands):
        nll3, nllb, t1b, elos, tbs, tis = [], [], [], [], [], []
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
        r = {"std": eval_set(q_std, [(2500, 2600), (2600, 2800), (2500, 4000)])}
        if q_hi:
            r["hi"] = eval_set(q_hi, [(2800, 2900), (2900, 3000), (3000, 4000), (2800, 4000)])
        return r

    rng = np.random.RandomState(0)
    for ep in range(EPOCHS):
        order = train_files.copy(); rng.shuffle(order); m.train()
        seen = 0
        for bstart in range(0, len(order), BUF):
            D = load_all(order[bstart:bstart+BUF])
            B = tensors_sf(D, True); n = len(B["tg"])
            idx = np.arange(n)
            rapid = ((D["tc_base"] + 40*D["tc_inc"]) >= 480)
            if RAPID_X > 1 and rapid.any():
                idx = np.concatenate([idx] + [np.nonzero(rapid)[0]] * (RAPID_X - 1))
            rng.shuffle(idx); seen += len(idx)
            for i in range(0, len(idx), 256):
                b = to(B, idx[i:i+256])
                lp = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], pid=None, style=False)
                loss = (-lp.gather(1, b["tg"][:, None]).squeeze(1)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            del B, D
            if bstart % (BUF*10) == 0:
                print(f"  ep{ep} seen~{seen//1000}k", flush=True)
        print(f"[base_hi ep {ep+1}] {json.dumps(evaluate())}", flush=True)
    torch.save(m.state_dict(), "data/movehead_cache/checkpoints/base_hi/base_hi.pt")
    print("BASE_HI DONE", flush=True)


if __name__ == "__main__":
    main()
