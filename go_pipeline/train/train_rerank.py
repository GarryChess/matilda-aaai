"""Train a TXGO base re-ranker on the Go cache. Two seed-paired twins:
  --twin B  (use_engine=True)   -> the engine-aware base (the claim model)
  --twin A  (use_engine=False)  -> the no-engine twin (attribution control)
Identical init/seed/data/order/epochs; only the engine feature block differs, so
(B - A) per band is the search-evidence marginal. Style params are frozen here
(base training); personalization is a second stage (train_style.py).

  python train/train_rerank.py --twin B --epochs 8
Saves data/rerank/checkpoints/base_<twin>.pt and per-epoch metrics parquet.
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd, torch

sys.path.insert(0, "lib")
from rerank_model import TXGO, tensors, to, load_cache, dev

BUF = 40                     # shards held in memory at once
BANDS = {0: "claim", 1: "mid"}   # {band_int: name}; overwritten from the cache manifest in main()


def band_rel_nll(n_prior, n_model, band, top_prior, top_model, target_logp):
    """Per-band metrics dict: prior/model NLL, rel-NLL %, top-1, on eval rows."""
    out = {}
    for bint, name in BANDS.items():
        mk = band == bint
        if mk.sum() == 0:
            continue
        p, m = n_prior[mk].mean(), n_model[mk].mean()
        out[name] = {"n": int(mk.sum()), "prior_nll": float(p), "model_nll": float(m),
                     "rel_nll_pct": float(100 * (p - m) / p),
                     "top1_prior": float(top_prior[mk].mean()), "top1_model": float(top_model[mk].mean())}
    return out


def evaluate(m, eval_files, use_engine):
    m.eval()
    NP, NM, BD, TP, TM, TL = [], [], [], [], [], []
    with torch.no_grad():
        for i in range(0, len(eval_files), BUF):
            d = load_cache(eval_files[i:i + BUF])
            T = tensors(d, use_engine); band = d["band"]
            for j in range(0, len(T["tg"]), 2048):
                b = to(T, slice(j, j + 2048))
                lp_prior = torch.log_softmax(b["blog"], -1)
                lp = m(b["blog"], b["own"], b["val6"], b["cib"], b["tok"], b["val"], b["tcf"], pid=None, style=False)
                NP.append((-lp_prior.gather(1, b["tg"][:, None])).squeeze(1).cpu())
                NM.append((-lp.gather(1, b["tg"][:, None])).squeeze(1).cpu())
                TP.append((lp_prior.argmax(1) == b["tg"]).cpu())
                TM.append((lp.argmax(1) == b["tg"]).cpu())
            BD.append(band); TL.append(T["target_logp"])
    n_prior = torch.cat(NP).numpy(); n_model = torch.cat(NM).numpy()
    tp = torch.cat(TP).numpy().astype(float); tm = torch.cat(TM).numpy().astype(float)
    band = np.concatenate(BD); tl = np.concatenate(TL)
    res = band_rel_nll(n_prior, n_model, band, tp, tm, tl)
    # sanity: prior head NLL must reproduce the featurized target_logp
    res["_prior_selfcheck_maxabs"] = float(np.abs(n_prior - (-tl)).max())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--twin", choices=["A", "B"], default="B")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default="data/rerank")
    args = ap.parse_args()
    use_engine = args.twin == "B"
    CACHE = args.cache; CKPT = f"{CACHE}/checkpoints"
    os.makedirs(CKPT, exist_ok=True)

    man = json.load(open(f"{CACHE}/manifest.json"))
    n_players = man["n_players"]
    global BANDS
    BANDS = {b[0]: b[1] for b in man["bands"]}
    names = [b[1] for b in man["bands"]]
    train_files = sum([sorted(glob.glob(f"{CACHE}/{nm}_train/*.npz")) for nm in names], [])
    eval_files = sum([sorted(glob.glob(f"{CACHE}/{nm}_eval/*.npz")) for nm in names], [])
    print(f"twin {args.twin} use_engine={use_engine} dev={dev} "
          f"train_shards={len(train_files)} eval_shards={len(eval_files)} players={n_players}", flush=True)

    torch.manual_seed(args.seed)
    m = TXGO(n_players=n_players).to(dev)
    for n_, p_ in m.named_parameters():
        if n_.startswith("sp"):
            p_.requires_grad = False           # base training: freeze style
    opt = torch.optim.AdamW([p for n_, p in m.named_parameters() if not n_.startswith("sp")],
                            lr=args.lr, weight_decay=1e-4)
    print(f"trainable params={sum(p.numel() for p in m.parameters() if p.requires_grad) / 1e6:.3f}M", flush=True)

    rng = np.random.RandomState(args.seed)
    rows = []
    r0 = evaluate(m, eval_files, use_engine)
    print(f"[twin {args.twin} ep 0] {json.dumps(r0)}", flush=True)
    for ep in range(args.epochs):
        t0 = time.time(); m.train()
        order = train_files.copy(); rng.shuffle(order)
        for bs in range(0, len(order), BUF):
            B = tensors(load_cache(order[bs:bs + BUF]), use_engine)
            n = len(B["tg"]); idx = np.arange(n); rng.shuffle(idx)
            for i in range(0, n, 256):
                b = to(B, idx[i:i + 256])
                lp = m(b["blog"], b["own"], b["val6"], b["cib"], b["tok"], b["val"], b["tcf"], pid=None, style=False)
                loss = (-lp.gather(1, b["tg"][:, None]).squeeze(1)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            del B
        res = evaluate(m, eval_files, use_engine)
        res["epoch"] = ep + 1; res["sec"] = round(time.time() - t0, 1)
        print(f"[twin {args.twin} ep {ep + 1}] {json.dumps(res)}", flush=True)
        for name in BANDS.values():
            if name in res:
                rows.append({"twin": args.twin, "epoch": ep + 1, "band": name, **res[name]})
        torch.save(m.state_dict(), f"{CKPT}/base_{args.twin}.pt")          # canonical = last epoch
        os.makedirs(f"{CKPT}/epochs", exist_ok=True)                       # per-epoch, for post-hoc re-eval
        torch.save(m.state_dict(), f"{CKPT}/epochs/base_{args.twin}_ep{ep + 1:02d}.pt")
    pd.DataFrame(rows).to_parquet(f"{CKPT}/train_metrics_base_{args.twin}.parquet", index=False)
    print(f"BASE TWIN {args.twin} DONE -> {CKPT}/base_{args.twin}.pt", flush=True)


if __name__ == "__main__":
    main()
