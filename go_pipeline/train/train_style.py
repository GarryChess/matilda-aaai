"""Stage 2: personalization. Freeze the engine-aware base (base_B.pt) and train
ONLY the per-player style embedding table + its zero-init projection (spe/spp),
with embedding-dropout (a fraction of rows use the generic id 0 so the generic
embedding stays meaningful). Engine features stay ON. Produces the full
"Go-Matilda (with personalization)" model.

  python train/train_style.py --epochs 8
Saves data/rerank/checkpoints/matilda.pt (base_B weights + trained style).
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd, torch

sys.path.insert(0, "lib")
from rerank_model import TXGO, tensors, to, load_cache, dev

BUF = 40
EMB_DROP = 0.10
BANDS = {0: "claim", 1: "mid"}   # overwritten from the cache manifest in main()


def evaluate(m, eval_files):
    """Per-band generic-vs-personal identity gain (and both vs prior)."""
    m.eval()
    NP, NG, NPe, BD = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(eval_files), BUF):
            d = load_cache(eval_files[i:i + BUF]); T = tensors(d, use_engine=True)
            T["pid_t"] = torch.as_tensor(np.asarray(d["pid"], np.int64)).clamp_min(0)
            band = d["band"]
            for j in range(0, len(T["tg"]), 2048):
                b = to(T, slice(j, j + 2048))
                lp_prior = torch.log_softmax(b["blog"], -1)
                lg = m(b["blog"], b["own"], b["val6"], b["cib"], b["tok"], b["val"], b["tcf"],
                       pid=torch.zeros_like(b["pid_t"]), style=True)
                lpe = m(b["blog"], b["own"], b["val6"], b["cib"], b["tok"], b["val"], b["tcf"],
                        pid=b["pid_t"], style=True)
                NP.append((-lp_prior.gather(1, b["tg"][:, None])).squeeze(1).cpu())
                NG.append((-lg.gather(1, b["tg"][:, None])).squeeze(1).cpu())
                NPe.append((-lpe.gather(1, b["tg"][:, None])).squeeze(1).cpu())
            BD.append(band)
    np_, ng, npe = (torch.cat(x).numpy() for x in (NP, NG, NPe)); band = np.concatenate(BD)
    out = {}
    for bint, name in BANDS.items():
        mk = band == bint
        if mk.sum() == 0:
            continue
        out[name] = {"n": int(mk.sum()),
                     "generic_vs_prior_pct": float(100 * (np_[mk].mean() - ng[mk].mean()) / np_[mk].mean()),
                     "personal_vs_prior_pct": float(100 * (np_[mk].mean() - npe[mk].mean()) / np_[mk].mean()),
                     "identity_pct": float(100 * (ng[mk].mean() - npe[mk].mean()) / ng[mk].mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default="data/rerank")
    ap.add_argument("--base", default=None)
    args = ap.parse_args()
    CACHE = args.cache; CKPT = f"{CACHE}/checkpoints"
    base = args.base or f"{CKPT}/base_B.pt"

    man = json.load(open(f"{CACHE}/manifest.json"))
    n_players = man["n_players"]
    global BANDS
    BANDS = {b[0]: b[1] for b in man["bands"]}
    names = [b[1] for b in man["bands"]]
    train_files = sum([sorted(glob.glob(f"{CACHE}/{nm}_train/*.npz")) for nm in names], [])
    eval_files = sum([sorted(glob.glob(f"{CACHE}/{nm}_eval/*.npz")) for nm in names], [])

    torch.manual_seed(args.seed)
    m = TXGO(n_players=n_players).to(dev)
    m.load_state_dict(torch.load(base, map_location=dev))
    for n_, p_ in m.named_parameters():
        p_.requires_grad = n_.startswith("sp")            # train ONLY style
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    print(f"style: base={base} dev={dev} players={n_players} "
          f"trainable={sum(p.numel() for p in m.parameters() if p.requires_grad) / 1e3:.1f}k", flush=True)

    rng = np.random.RandomState(args.seed)
    rows = []
    print(f"[style ep 0] {json.dumps(evaluate(m, eval_files))}", flush=True)
    for ep in range(args.epochs):
        t0 = time.time(); m.train()
        order = train_files.copy(); rng.shuffle(order)
        for bs in range(0, len(order), BUF):
            d = load_cache(order[bs:bs + BUF]); B = tensors(d, use_engine=True)
            pid = np.asarray(d["pid"], np.int64).copy()
            drop = rng.random(len(pid)) < EMB_DROP
            pid[drop] = 0                                  # embedding dropout -> generic id
            B["pid_t"] = torch.as_tensor(pid).clamp_min(0)
            n = len(B["tg"]); idx = np.arange(n); rng.shuffle(idx)
            for i in range(0, n, 256):
                b = to(B, idx[i:i + 256])
                lp = m(b["blog"], b["own"], b["val6"], b["cib"], b["tok"], b["val"], b["tcf"],
                       pid=b["pid_t"], style=True)
                loss = (-lp.gather(1, b["tg"][:, None]).squeeze(1)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            del B
        res = evaluate(m, eval_files); res["epoch"] = ep + 1; res["sec"] = round(time.time() - t0, 1)
        print(f"[style ep {ep + 1}] {json.dumps(res)}", flush=True)
        for name in BANDS.values():
            if name in res:
                rows.append({"epoch": ep + 1, "band": name, **res[name]})
        torch.save(m.state_dict(), f"{CKPT}/matilda.pt")                   # canonical = last epoch
        os.makedirs(f"{CKPT}/epochs", exist_ok=True)                       # per-epoch, for post-hoc re-eval
        torch.save(m.state_dict(), f"{CKPT}/epochs/matilda_ep{ep + 1:02d}.pt")
    pd.DataFrame(rows).to_parquet(f"{CKPT}/train_metrics_style.parquet", index=False)
    print(f"STYLE DONE -> {CKPT}/matilda.pt", flush=True)


if __name__ == "__main__":
    main()
