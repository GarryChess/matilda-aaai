"""Famous-players appendix: the "Matilda + depth 21 + style" row -- the depth-aware model of the
search-depth track (rebuttal/searchalloc/depth_scale.py: the final model with a zero-initialized
one-hot over depth tiers on every scored candidate, fine-tuned on multi-depth annotation) given
Stockfish 17.1 depth-21 evidence and each champion's personal style vector, on the LATER half of the
champions' fast games.

Per seed s: depth-aware weights from DEPTH_CKPT (pattern with {s}, default
$RUN_ROOT/runs/sa56_scale_s{s}/depth_model.pt) plus the camera-ready style projection
(runs/cam_style_s{s}/style.pt). The personal vectors are fitted as in famous/fm_style.py (prototype =
mean trained 2500+ vector; Adam lr 1e-2, 4 epochs) on the EARLIER half of fast games with the depth-14
evidence those games carry (fm_sidecar_v8, depth-14 one-hot), then scored on the later half with
depth-21 evidence (fm_sidecar_d21, depth-21 one-hot). As in depth_scale.py, engine ranks are recomputed
from the evaluations for every tier. Rows: later-half fast decisions with a depth-21 search.

Outputs (private, cluster only): famous/log/fm_depth/summary_rows.parquet keyed by (player, game_key,
ply): nll_depth21_style (3-seed mean), nll_depth21_generic, nll_depth14_style, and per-seed played-move
probabilities (p_d21_style_s*, p_d14_style_s*).

  RUN_ROOT=... ../env/venv/bin/python famous/fm_depth.py      (from code/ on the cluster)
"""
from __future__ import annotations

import glob, json, os, sys
from pathlib import Path

import numpy as np, pandas as pd, torch, torch.nn as nn

sys.path.insert(0, "rebuttal"); sys.path.insert(0, "train"); sys.path.insert(0, "lib")
os.environ.setdefault("OUT_DIR", "/tmp/fm_depth_unused"); os.environ.setdefault("MODE", "eval")
os.environ.setdefault("SIDECAR", "fm_sidecar_v8"); os.environ.setdefault("MASK_DIR", "data/movehead_cache/fm_masks")
import train_rb as rb  # noqa: E402
from train_base_tc import TXTC  # noqa: E402

R = Path(os.environ["RUN_ROOT"])
OUT = R / "famous" / "log" / "fm_depth"; OUT.mkdir(parents=True, exist_ok=True)
TIERS = ["d6", "d10", "d14", "d21"]
MISS = -32001
D = "fm_fast_0"
SUP = {int(k): v for k, v in json.load(open(R / "famous" / "style_support_counts.json")).items()}
CKPT = os.environ.get("DEPTH_CKPT", str(R / "runs/sa56_scale_s{s}/depth_model.pt"))


def ranks_from_cp(cp):  # = depth_scale.ranks_from_cp
    c = np.where(cp > MISS, cp, -np.inf).astype(np.float64)
    order = np.argsort(-c, 1, kind="stable")
    rk = np.zeros(cp.shape, np.int8)
    np.put_along_axis(rk, order, np.arange(1, 17, dtype=np.int8)[None].repeat(len(cp), 0), 1)
    return np.where(cp > MISS, rk, 0).astype(np.int8)


def load_all():
    L = rb.Loader(); fs = rb.files(D); parts = []
    meta = {i: pd.read_parquet(f"data/positions/{D}/{Path(f).stem.split('__')[-1]}.parquet",
                               columns=["champion", "game_key", "ply", "half"]) for i, f in enumerate(fs)}
    for X in L.groups(fs, "fm_sidecar_v8"):
        sh = X["shard"]
        m = pd.concat([meta[int(k)].iloc[X["row"][sh == k]] for k in pd.unique(sh)], ignore_index=True)
        cp21 = np.full((len(m), 16), MISS, np.int32); v21 = np.zeros(len(m), np.int8)
        for k in pd.unique(sh):
            p = f"data/movehead_cache/fm_sidecar_d21/" + Path(fs[int(k)]).name
            if os.path.exists(p):
                z = np.load(p); sel = sh == k
                cp21[sel] = z["sf_cp"][X["row"][sel]]; v21[sel] = z["sf_valid"][X["row"][sel]]
        X["cp_d14"] = X["sf_cp"].astype(np.int32); X["cp_d21"] = cp21; X["v21"] = v21
        parts.append((X, m))
    X = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
    return X, pd.concat([p[1] for p in parts], ignore_index=True)


def tokens(X, ix, tier):
    d = {k: v[ix] for k, v in X.items()}
    d["sf_cp"] = d["cp_" + tier]; d["sf_rank"] = ranks_from_cp(d["sf_cp"])
    d["sf_valid"] = (d["v21"] if tier == "d21" else d["sf_valid"]).astype(np.int8)
    T = rb.to_gpu(d, True)
    oh = torch.zeros(len(ix), 16, len(TIERS)); oh[:, :, TIERS.index(tier)] = 1.0
    T["tok"] = torch.cat([T["tok"], oh * T["tok"][:, :, rb.FD_BASE].unsqueeze(-1)], -1)
    return T


def build(s, n_new):
    ck = torch.load(R / f"runs/cam_style_s{s}/style.pt", map_location="cpu")
    spe_old = ck["spe.weight"]; n_old = spe_old.shape[0]
    m = TXTC(heads=8, sdim=32, n_players=n_old - 1 + n_new)
    m.tp = nn.Linear(rb.FD_BASE + rb.FD_SF + len(TIERS) + 32, m.tp.out_features)
    sd = {k: v for k, v in torch.load(CKPT.format(s=s), map_location="cpu").items() if not k.startswith("sp")}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith("sp") for k in missing), (missing, unexpected)
    trained = [p for p in range(1, n_old) if SUP.get(p, 0) >= 100]
    with torch.no_grad():
        m.spe.weight[:n_old] = spe_old; m.spe.weight[n_old:] = spe_old[trained].mean(0)
        m.spp.weight.copy_(ck["spp.weight"]); m.spp.bias.copy_(ck["spp.bias"])
    return m, n_old


def main():
    X, M = load_all()
    champs = sorted(M.champion.unique()); cid = {c: i + 1 for i, c in enumerate(champs)}
    early = np.nonzero((M.half == "early").values)[0]
    late = np.nonzero(((M.half == "late") & (X["v21"] > 0)).values)[0]
    print(f"{len(early):,} early-half fit rows, {len(late):,} later-half rows with depth 21", flush=True)
    res = {}
    for s in range(3):
        m, n_old = build(s, len(champs))
        pid = torch.tensor(M.champion.map(cid).values) + n_old - 1
        for n_, p_ in m.named_parameters():
            p_.requires_grad = n_ == "spe.weight"
        keep = m.spe.weight[:n_old].detach().clone()
        opt = torch.optim.Adam([m.spe.weight], lr=1e-2)
        g = torch.Generator().manual_seed(s); m.train()
        for ep in range(4):
            perm = early[torch.randperm(len(early), generator=g).numpy()]
            for b in range(0, len(perm), 512):
                ix = perm[b:b + 512]; T = tokens(X, ix, "d14"); a = torch.arange(len(ix))
                lp, _, _ = rb.fwd(m, T, a, pid=pid[ix])
                loss = -lp.gather(1, T["tg"][:, None]).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    m.spe.weight[:n_old] = keep
        m.eval(); out = {k: [] for k in ("d21_style", "d21_generic", "d14_style")}
        with torch.no_grad():
            for b in range(0, len(late), 2048):
                ix = late[b:b + 2048]; a = torch.arange(len(ix))
                for key, tier, p_ in (("d21_style", "d21", pid[ix]), ("d21_generic", "d21", torch.zeros(len(ix), dtype=torch.long)),
                                      ("d14_style", "d14", pid[ix])):
                    T = tokens(X, ix, tier); lp, _, _ = rb.fwd(m, T, a, pid=p_)
                    out[key].append((-lp.gather(1, T["tg"][:, None])).squeeze(1).numpy())
        res[s] = {k: np.concatenate(v) for k, v in out.items()}
        print(f"seed {s}: later-half NLL d21+style {res[s]['d21_style'].mean():.4f} d14+style {res[s]['d14_style'].mean():.4f}", flush=True)
    Ml = M.iloc[late].rename(columns={"champion": "player"}).reset_index(drop=True).drop(columns=["half"])
    Ml["nll_depth21_style"] = np.mean([res[s]["d21_style"] for s in res], 0)
    Ml["nll_depth21_generic"] = np.mean([res[s]["d21_generic"] for s in res], 0)
    Ml["nll_depth14_style"] = np.mean([res[s]["d14_style"] for s in res], 0)
    for s in res:
        Ml[f"p_d21_style_s{s}"] = np.exp(-res[s]["d21_style"]); Ml[f"p_d14_style_s{s}"] = np.exp(-res[s]["d14_style"])
    Ml.to_parquet(OUT / "summary_rows.parquet", index=False)
    json.dump({"checkpoint_pattern": CKPT.replace(str(R), "$RUN_ROOT"), "rows": int(len(Ml))}, open(OUT / "meta.json", "w"))
    print("done", len(Ml), flush=True)


if __name__ == "__main__":
    main()
