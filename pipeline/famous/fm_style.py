"""Famous-players appendix: a personal style vector per champion, fitted on the champion's EARLIER
games and scored on the LATER ones (chronological halves from famous/fm_positions.py), on frozen
Matilda + the frozen camera-ready style projection -- the post-hoc k-shot method of
rebuttal/train_rb.py MODE=posthoc with prototype initialization.

Per seed s (0-2): model = runs/e1w_W_s<s>/base_3k.pt + runs/cam_style_s<s>/style.pt (spe/spp); the 10
champions get new embedding rows, initialized at the prototype = mean of the trained 2500+ vectors
(rows with >= 100 clean support decisions, analysis/style_support_counts.json); only those rows train
(Adam, lr 1e-2, 4 epochs, batch 512, dropout on as in the post-hoc fits) on all of the champion's
early-half decisions (fast and classical together). Scoring (dropout off) on the late half: personal
row vs the generic row 0.

Outputs (private, cluster only): famous/log/fm_style/summary_rows.parquet keyed by (player, game_key,
ply) with nll_style / nll_generic (3-seed means) and per-seed played-move probabilities
(p_personal_s*, p_generic_s*); famous/log/fm_style/vectors_s<s>.pt (the 10 fitted vectors).

  ../env/venv/bin/python famous/fm_style.py          (from code/ on the cluster)
"""
from __future__ import annotations

import json, os, sys
from pathlib import Path

import numpy as np, pandas as pd, torch, torch.nn as nn

sys.path.insert(0, "rebuttal"); sys.path.insert(0, "train"); sys.path.insert(0, "lib")
os.environ.setdefault("OUT_DIR", "/tmp/fm_style_unused"); os.environ.setdefault("MODE", "eval")
os.environ.setdefault("SIDECAR", "fm_sidecar_v8"); os.environ.setdefault("MASK_DIR", "data/movehead_cache/fm_masks")
import train_rb as rb  # noqa: E402
from train_base_tc import TXTC  # noqa: E402

R = Path(os.environ["RUN_ROOT"])
OUT = R / "famous" / "log" / "fm_style"; OUT.mkdir(parents=True, exist_ok=True)
DIRS = ["fm_fast_0", "fm_classical_0"]
SUP = {int(k): v for k, v in json.load(open(R / "famous" / "style_support_counts.json")).items()}


def load_rows():
    """All offset-0 decisions with their half, as model tensors (CPU)."""
    L = rb.Loader(); parts = []
    for d in DIRS:
        fs = rb.files(d)
        meta = {i: pd.read_parquet(f"data/positions/{d}/{Path(f).stem.split('__')[-1]}.parquet",
                                   columns=["champion", "game_key", "ply", "half"]) for i, f in enumerate(fs)}
        for D in L.groups(fs, rb.SIDECAR):
            sh = D["shard"]  # groups are concatenated shard by shard, rows ascending within a shard
            m = pd.concat([meta[int(k)].iloc[D["row"][sh == k]] for k in pd.unique(sh)], ignore_index=True)
            assert len(m) == len(sh)
            parts.append((rb.to_gpu(D, True), m))
    T = {k: torch.cat([p[0][k] for p in parts]) for k in parts[0][0]}
    M = pd.concat([p[1] for p in parts], ignore_index=True)
    return T, M


def main():
    T, M = load_rows()
    champs = sorted(M.champion.unique()); cid = {c: i + 1 for i, c in enumerate(champs)}
    early = torch.tensor((M.half == "early").values); late = ~early
    ids_local = torch.tensor(M.champion.map(cid).values)
    res = {}
    for s in range(3):
        ck = torch.load(R / f"runs/cam_style_s{s}/style.pt", map_location="cpu")
        spe_old = ck["spe.weight"]; n_old = spe_old.shape[0]
        m = TXTC(heads=8, sdim=32, n_players=n_old - 1 + len(champs))
        m.tp = nn.Linear(rb.FD_BASE + rb.FD_SF + 32, m.tp.out_features)
        sd = {k: v for k, v in torch.load(R / f"runs/e1w_W_s{s}/base_3k.pt", map_location="cpu").items() if not k.startswith("sp")}
        m.load_state_dict(sd, strict=False)
        trained = [p for p in range(1, n_old) if SUP.get(p, 0) >= 100]
        proto = spe_old[trained].mean(0)
        with torch.no_grad():
            m.spe.weight[:n_old] = spe_old; m.spe.weight[n_old:] = proto
            m.spp.weight.copy_(ck["spp.weight"]); m.spp.bias.copy_(ck["spp.bias"])
        for n_, p_ in m.named_parameters():
            p_.requires_grad = n_ == "spe.weight"
        keep = m.spe.weight[:n_old].detach().clone()
        opt = torch.optim.Adam([m.spe.weight], lr=1e-2)
        pid = ids_local + n_old - 1
        ix_e = torch.nonzero(early).squeeze(1)
        g = torch.Generator().manual_seed(s)
        m.train()
        for ep in range(4):
            perm = ix_e[torch.randperm(len(ix_e), generator=g)]
            for b in range(0, len(perm), 512):
                ix = perm[b:b + 512]
                lp, _, _ = rb.fwd(m, T, ix, pid=pid[ix])
                loss = -lp.gather(1, T["tg"][ix][:, None]).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    m.spe.weight[:n_old] = keep
        m.eval()
        torch.save({c: m.spe.weight[n_old - 1 + cid[c]].detach().clone() for c in champs}, OUT / f"vectors_s{s}.pt")
        ix_l = torch.nonzero(late).squeeze(1)
        nll_p, nll_g = np.zeros(len(ix_l)), np.zeros(len(ix_l))
        with torch.no_grad():
            for b in range(0, len(ix_l), 2048):
                ix = ix_l[b:b + 2048]; tg = T["tg"][ix][:, None]
                lpp, _, _ = rb.fwd(m, T, ix, pid=pid[ix])
                lpg, _, _ = rb.fwd(m, T, ix, pid=torch.zeros_like(pid[ix]))
                nll_p[b:b + len(ix)] = (-lpp.gather(1, tg)).squeeze(1).numpy()
                nll_g[b:b + len(ix)] = (-lpg.gather(1, tg)).squeeze(1).numpy()
        res[s] = (nll_p, nll_g)
        print(f"seed {s}: late-half NLL personal {nll_p.mean():.4f} generic {nll_g.mean():.4f}", flush=True)
    Ml = M[late.numpy()].rename(columns={"champion": "player"}).reset_index(drop=True)
    Ml["nll_style"] = np.mean([res[s][0] for s in res], 0)
    Ml["nll_generic"] = np.mean([res[s][1] for s in res], 0)
    for s in res:
        Ml[f"p_personal_s{s}"] = np.exp(-res[s][0]); Ml[f"p_generic_s{s}"] = np.exp(-res[s][1])
    Ml.drop(columns=["half"]).to_parquet(OUT / "summary_rows.parquet", index=False)
    print("done", len(Ml), flush=True)


if __name__ == "__main__":
    main()
