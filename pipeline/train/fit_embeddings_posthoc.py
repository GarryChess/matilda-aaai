"""Fit per-player style embeddings POST-HOC on a frozen base_hi + frozen style
projection (spp and the generic embedding spe[0] come from style_token_hi and do
not train). Only new players' embedding rows learn — this tests whether the
GM-learned style space transfers to new players/populations, and is the
machinery for BOTH:

  (a) the low-Elo identity-vs-Elo curve:
      python train/fit_embeddings_posthoc.py --support lostyle_support \
        --query lostyle_query --manifest lostyle_manifest.json --tag lostyle
  (b) the new-player k-shot learning curve (fit on first k decisions per player,
      eval on the rest of the same split):
      python train/fit_embeddings_posthoc.py --support lostyle_heldout \
        --query lostyle_heldout --manifest lostyle_manifest.json --tag lostyle_k100 --k 100

Eval per epoch on query: generic (spe[0]) vs personal, NLL identity %, per Elo
band. Writes data/movehead_cache/posthoc_<tag>.pt and posthoc_<tag>.json.
"""
from __future__ import annotations
import argparse, glob, json
import numpy as np
import torch
import torch.nn as nn
import sys
for _d in ("lib", "train", "eval"): sys.path.insert(0, _d)
# train_sf_smoke/train_style_token_hi parse sys.argv AT IMPORT TIME; hide our
# flag-style args from them or int('--support') crashes the import
_argv = sys.argv
sys.argv = _argv[:1]
from train_base_tc import TXTC, dev, BUF
from train_sf_smoke import FD_BASE, FD_SF
from train_style_token_hi import tensors, load, to
sys.argv = _argv

BANDS = [(1000, 1250), (1250, 1500), (1500, 1750), (1750, 2000), (2000, 2250),
         (2250, 2500), (2500, 2600), (2600, 2700), (2700, 2800), (2800, 4000)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--support", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--k", type=int, default=0, help="fit on first k decisions/player (0 = all)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--init", choices=["zero", "prototype"], default="zero",
                    help="new-row init: zero (paper default; untrained row = generic) or "
                         "Maia4All-style rating-band prototypes -- centroids of the "
                         "support-fitted club embeddings in 250-Elo bands (--proto-ckpt); "
                         "heldout players never contribute to centroids, so k-shot stays clean")
    ap.add_argument("--proto-ckpt", default="data/movehead_cache/checkpoints/base_hi/posthoc_lostyle_3k.pt")
    args = ap.parse_args()

    mf = json.load(open(f"data/positions/{args.manifest}"))
    P = mf["max_pid"]
    import os
    STYLE_CKPT = os.environ.get("STYLE_CKPT", "data/movehead_cache/checkpoints/base_hi/style_token_hi.pt")
    BASE_CKPT = os.environ.get("BASE_CKPT", "data/movehead_cache/checkpoints/base_hi/base_hi.pt")
    ck = torch.load(STYLE_CKPT, map_location=dev)
    m = TXTC(heads=8, sdim=ck["sdim"], n_players=P)
    m.tp = nn.Linear(FD_BASE + FD_SF + 32, m.tp.out_features)
    m = m.to(dev)
    sd = {k: v for k, v in torch.load(BASE_CKPT, map_location=dev).items() if not k.startswith("sp")}
    m.load_state_dict(sd, strict=False)
    # The paper's post-hoc protocol (identity-vs-Elo / k-shot sections): the BASE
    # and the shared style projection spp are FROZEN from the 2500+ token; only
    # NEW players' embedding rows (spe[n_old:]) receive gradients -- so any gain
    # is transfer of the GM-learned style space, not base adaptation.
    # frozen style space: spp (+ trained rows incl generic spe[0]) from style_token_hi
    old = ck["state_dict"]; n_old = old["spe.weight"].shape[0]
    with torch.no_grad():
        m.spe.weight[:n_old] = old["spe.weight"].to(dev)
        m.spe.weight[n_old:] = 0.0
        m.spp.weight.copy_(old["spp.weight"].to(dev)); m.spp.bias.copy_(old["spp.bias"].to(dev))
        if args.init == "prototype":
            # Maia4All-style ability prototypes transplanted into our style space:
            # each new row starts at the centroid of the SUPPORT-fitted club
            # embeddings in the player's 250-Elo band (zero when the band has no
            # fitted rows or the player has no manifest rating).
            ph = torch.load(args.proto_ckpt, map_location="cpu")
            spe_new, np_old = ph["spe_new"].numpy(), ph["n_old"]
            assert np_old == n_old, (np_old, n_old)
            fitted = np.abs(spe_new).sum(1) > 0
            pl = mf["players"]
            row_elo = {e["id"] - n_old: e["elo"] for e in pl.values()
                       if e.get("split") != "heldout" and e["id"] >= n_old
                       and (e["id"] - n_old) < len(spe_new)}
            cents, n_assigned = {}, 0
            for lo in range(1000, 2500, 250):
                rows = [r for r, el in row_elo.items() if lo <= el < lo + 250 and fitted[r]]
                if rows:
                    cents[lo] = torch.tensor(spe_new[rows].mean(0))
            for e in pl.values():
                band = int((min(max(e["elo"], 1000), 2499) - 1000) // 250) * 250 + 1000
                if e["id"] >= n_old and band in cents:
                    m.spe.weight[e["id"]] = cents[band].to(dev)
                    n_assigned += 1
            print(f"prototype init: {len(cents)} band centroids, {n_assigned} rows assigned "
                  f"(from {int(fitted.sum())} support-fitted rows in {args.proto_ckpt})", flush=True)
    for n_, p_ in m.named_parameters():
        p_.requires_grad = n_ == "spe.weight"
    frozen_rows = torch.arange(n_old, device=dev)
    m.spe.weight.register_hook(lambda g: g.index_fill_(0, frozen_rows, 0.0))
    opt = torch.optim.AdamW([m.spe.weight], lr=args.lr, weight_decay=1e-4)

    sup = sorted(glob.glob(f"data/movehead_cache/{args.support}/*.npz"))
    qry = sorted(glob.glob(f"data/movehead_cache/{args.query}/*.npz"))
    print(f"dev={dev} P={P} frozen_rows={n_old} support={len(sup)} query={len(qry)} k={args.k}", flush=True)

    # k-shot bookkeeping: cap fit rows per player; the remainder of the SAME split
    # becomes the eval set when --query == --support
    taken: dict[int, int] = {}
    same_split = args.support == args.query

    def fit_mask(pids_np):
        if not args.k:
            return np.ones(len(pids_np), bool)
        keep = np.zeros(len(pids_np), bool)
        for i, p in enumerate(np.abs(pids_np)):
            c = taken.get(int(p), 0)
            if c < args.k:
                keep[i] = True; taken[int(p)] = c + 1
        return keep

    def evaluate():
        m.eval(); vg, vp, el = [], [], []
        with torch.no_grad():
            for qf in range(0, len(qry), BUF):
                d = load(qry[qf:qf+BUF])
                if same_split and args.k:
                    mask = ~fit_used_lookup(d)
                    d = {k: v[mask] for k, v in d.items()}
                d["player_id"] = np.abs(d["player_id"])  # heldout pids stored negative; tensors() clamps
                T = tensors(d)
                for i in range(0, len(T["tg"]), 1024):
                    b = to(T, slice(i, i+1024))
                    for name, acc in (("g", vg), ("p", vp)):
                        pid = torch.zeros_like(b["pid"]) if name == "g" else b["pid"]
                        lp = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], pid=pid)
                        acc.append((-lp.gather(1, b["tg"][:, None])).squeeze(1).cpu())
                el.append(T["elo"]); del T
        g = torch.cat(vg).numpy(); p = torch.cat(vp).numpy(); e = np.concatenate(el)
        out = {"identity_overall": float(100*(g.mean()-p.mean())/g.mean()), "n": len(g)}
        for lo, hi in BANDS:
            mk = (e >= lo) & (e < hi)
            if mk.sum() > 500:
                out[f"identity_{lo}-{hi}"] = round(float(100*(g[mk].mean()-p[mk].mean())/g[mk].mean()), 3)
        return out

    # for k-shot same-split mode we must remember which rows were used for fitting;
    # deterministic: shard order + first-k-per-player, so recompute with a fresh counter
    def fit_used_lookup(d):
        pids = np.abs(d["player_id"])
        keep = np.zeros(len(pids), bool)
        for i, p in enumerate(pids):
            c = used.get(int(p), 0)
            if c < args.k:
                keep[i] = True; used[int(p)] = c + 1
        return keep

    init_res = None
    if args.init == "prototype":
        # epoch-0 eval: the prototype alone, no per-player fitting -- the
        # Maia4All-style instant-personalization number
        used = {}
        init_res = evaluate()
        print(f"[posthoc {args.tag} ep 0 (prototype only)] {json.dumps(init_res)}", flush=True)

    rng = np.random.RandomState(0)
    for ep in range(args.epochs):
        taken.clear(); m.train()
        for bstart in range(0, len(sup), BUF):
            d = load(sup[bstart:bstart+BUF])
            mask = fit_mask(np.abs(d["player_id"]))
            if not mask.any():
                continue
            d = {k: v[mask] for k, v in d.items()}
            d["player_id"] = np.abs(d["player_id"])  # heldout pids stored negative
            T = tensors(d); n = len(T["tg"])
            idx = np.arange(n); rng.shuffle(idx)
            for i in range(0, n, 256):
                b = to(T, idx[i:i+256])
                lp = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], pid=b["pid"])
                loss = (-lp.gather(1, b["tg"][:, None]).squeeze(1)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            del T
        used: dict[int, int] = {}
        res = evaluate()
        print(f"[posthoc {args.tag} ep {ep+1}] {json.dumps(res)}", flush=True)
    res["_init"] = args.init
    if init_res is not None:
        res["init_only"] = init_res
    json.dump(res, open(f"data/movehead_cache/checkpoints/base_hi/posthoc_{args.tag}.json", "w"), indent=1)
    torch.save({"spe_new": m.spe.weight[n_old:].detach().cpu(), "n_old": n_old,
                "manifest": args.manifest, "k": args.k, "init": args.init},
               f"data/movehead_cache/checkpoints/base_hi/posthoc_{args.tag}.pt")
    print(f"POSTHOC {args.tag} DONE", flush=True)


if __name__ == "__main__":
    main()
