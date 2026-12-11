"""THE GATE: does Stockfish help the set-transformer at 2800+?

Twin continuation runs, warm-started from base_h8_tc via zero-init column expansion,
trained ONLY on 2800+ rows (support + base_extra, SF-annotated), evaluated on query
2800+ rows per band. Twin A: SF token dims forced to zero. Twin B: real SF features.
Identical seeds/epochs/data => B - A = the SF marginal on the real architecture.

SF dims per candidate (appended to the 4 base dims, before the move embedding):
  sf_valid, cp_norm=clamp(cp/1000,-3,3)/3, cp_loss_norm=clamp((best-cp)/500,0,4)/4,
  rank_norm=sf_rank/16, is_sf_best.

Usage: .venv/bin/python train/train_sf_smoke.py A|B [epochs]
"""
import glob, json, sys, numpy as np, pandas as pd, torch, torch.nn as nn

for _d in ("lib", "train", "eval"): sys.path.insert(0, _d)
from train_base_tc import TXTC, tc_lookup, dev, BUF

TWIN = sys.argv[1] if len(sys.argv) > 1 else "B"
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 3
# optional engine tag: `B 3 lc0` reads sf_sidecar_lc0, saves sf_smoke_twinB_lc0.pt
ENGINE_TAG = sys.argv[3] if len(sys.argv) > 3 else ""
SIDECAR_DIR = f"sf_sidecar_{ENGINE_TAG}" if ENGINE_TAG else "sf_sidecar"
FD_BASE, FD_SF = 4, 5
KEYS = ("maia_logits","maia_hidden","maia_importance","legal_mask","cand_idx","cand_logit","cand_valid","target","elo_self","player_id")


def sf_lookup(npz_path, n):
    tag = npz_path.split("/")[-1].replace(".npz", "")
    p = f"data/movehead_cache/{SIDECAR_DIR}/{tag}.npz"
    try:
        z = np.load(p)
        return z["sf_cp"], z["sf_rank"], z["sf_valid"]
    except FileNotFoundError:
        return (np.full((n,16), -32001, np.int32), np.zeros((n,16), np.int8), np.zeros(n, np.int8))


def load_hi(fs, min_elo=2800):
    acc = {k: [] for k in KEYS + ("tc_base","tc_inc","sf_cp","sf_rank","sf_valid")}
    for f in fs:
        z = np.load(f)
        elo = z["elo_self"]; mask = elo >= min_elo
        try:
            from train_base_hi import _keep_mask
            km = _keep_mask(f)
            if km is not None:
                mask = mask & km
        except ImportError:
            pass
        if not mask.any():
            continue
        tb, ti = tc_lookup(f)
        cp, rk, val = sf_lookup(f, len(elo))
        for k in KEYS: acc[k].append(z[k][mask] if k in z else np.zeros(mask.sum(), np.int32))
        acc["tc_base"].append(np.asarray(tb)[mask]); acc["tc_inc"].append(np.asarray(ti)[mask])
        acc["sf_cp"].append(cp[mask]); acc["sf_rank"].append(rk[mask]); acc["sf_valid"].append(val[mask])
    return {k: np.concatenate(v) for k, v in acc.items()} if acc["target"] else None


def tensors_sf(d, use_sf):
    # Candidate-token features, exactly the paper's list (Method + audits appendix):
    #   base block (4): normalized Maia-3 logit, rank, gap-to-best, top-1 flag
    #   engine block (5): scored flag, clamped cp, cp-loss-vs-best, engine rank,
    #     engine-top-1 flag -- each multiplied by `scored` so rows without
    #     annotation (sf_valid=0) zero the block (the paper's graceful-degradation
    #     gating); use_sf=False zeroes it entirely (twin A of the gate experiment).
    N = len(d["target"])
    cl = torch.tensor(d["cand_logit"], dtype=torch.float32); val = torch.tensor(d["cand_valid"], dtype=torch.float32)
    ci = torch.tensor(d["cand_idx"]).long().clamp(min=0); clm = cl.masked_fill(val == 0, -1e9)
    m3r = torch.zeros_like(cl); m3r.scatter_(1, clm.argsort(1, descending=True), torch.arange(16).float().expand(N,16))
    m3g = (clm.max(1, keepdim=True).values - cl) * val
    base = [cl/8, m3r/16, m3g/8, (m3r == 0).float()*val]
    cp = torch.tensor(d["sf_cp"], dtype=torch.float32)
    scored = (cp > -32001).float() * torch.tensor(d["sf_valid"], dtype=torch.float32).unsqueeze(1)
    cpz = torch.where(scored.bool(), cp, torch.zeros_like(cp))
    best = (cpz + (1 - scored) * -1e9).max(1, keepdim=True).values
    sf = [scored,
          (torch.clamp(cpz/1000, -3, 3)/3) * scored,
          (torch.clamp((best - cpz)/500, 0, 4)/4) * scored,
          (torch.tensor(d["sf_rank"], dtype=torch.float32)/16) * scored,
          (torch.tensor(d["sf_rank"], dtype=torch.float32) == 1).float() * scored]
    if not use_sf:
        sf = [torch.zeros_like(s) for s in sf]
    tok = torch.stack(base + sf, -1)
    tcf = torch.stack([torch.log1p(torch.tensor(d["tc_base"], dtype=torch.float32))/7,
                       torch.log1p(torch.tensor(d["tc_inc"], dtype=torch.float32))/3], -1)
    return dict(ml=torch.tensor(d["maia_logits"], dtype=torch.float32),
                hid=torch.tensor(d["maia_hidden"], dtype=torch.float32),
                imp=torch.tensor(d["maia_importance"], dtype=torch.float32).reshape(N,-1),
                lm=torch.tensor(d["legal_mask"], dtype=torch.float32),
                ci=ci, tok=tok, val=val, tg=torch.tensor(d["target"]).long(), tcf=tcf,
                elo=d["elo_self"])


def to(b, ix):
    return {k: (v[ix].to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}


def main():
    m = TXTC(heads=8)
    # widen the candidate projection: FD 4 -> 9, new columns zero-init (checkpoint-exact start)
    old_tp = m.tp
    m.tp = nn.Linear(FD_BASE + FD_SF + 32, old_tp.out_features)
    sd = {k: v for k, v in torch.load("data/movehead_cache/checkpoints/base/base_h8_tc.pt", map_location="cpu").items() if not k.startswith("sp")}
    with torch.no_grad():
        w = torch.zeros_like(m.tp.weight)
        w[:, :FD_BASE] = sd["tp.weight"][:, :FD_BASE]
        w[:, FD_BASE+FD_SF:] = sd["tp.weight"][:, FD_BASE:]
        sd["tp.weight"] = w
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith("sp") for k in missing)
    m = m.to(dev)
    for n_, p_ in m.named_parameters():
        p_.requires_grad = not n_.startswith("sp")
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-4)

    train_files = sorted(glob.glob("data/movehead_cache/style_support/*.npz")) + \
                  sorted(glob.glob("data/movehead_cache/base_extra/*.npz"))
    qry_files = sorted(glob.glob("data/movehead_cache/style_query/*.npz"))
    use_sf = TWIN == "B"
    print(f"TWIN {TWIN} (use_sf={use_sf}) dev={dev}", flush=True)

    QT = load_hi(qry_files)
    Q = tensors_sf(QT, use_sf)
    print(f"query 2800+ rows: {len(Q['tg']):,}  sf_valid={QT['sf_valid'].mean():.2f}", flush=True)

    def evaluate():
        m.eval(); nll3, nllb = [], []
        with torch.no_grad():
            for i in range(0, len(Q["tg"]), 1024):
                b = to(Q, slice(i, i+1024))
                lp3 = torch.log_softmax(b["ml"] + torch.clamp(torch.log(b["lm"]), min=-1e9), -1)
                lpb = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], pid=None, style=False)
                nll3.append((-lp3.gather(1, b["tg"][:,None])).squeeze(1).cpu())
                nllb.append((-lpb.gather(1, b["tg"][:,None])).squeeze(1).cpu())
        n3 = torch.cat(nll3).numpy(); nb = torch.cat(nllb).numpy(); el = Q["elo"]
        out = {}
        for lo, hi in [(2800,2900),(2900,3000),(3000,4000),(2800,4000)]:
            mk = (el>=lo)&(el<hi)
            if mk.sum() > 200:
                out[f"{lo}-{hi}"] = round(float(100*(n3[mk].mean()-nb[mk].mean())/n3[mk].mean()), 3)
        return out

    print(f"[start] {json.dumps(evaluate())}", flush=True)
    rng = np.random.RandomState(0)
    for ep in range(EPOCHS):
        order = train_files.copy(); rng.shuffle(order); m.train()
        for bstart in range(0, len(order), BUF):
            D = load_hi(order[bstart:bstart+BUF])
            if D is None:
                continue
            B = tensors_sf(D, use_sf); n = len(B["tg"])
            idx = np.arange(n); rng.shuffle(idx)
            for i in range(0, n, 256):
                b = to(B, idx[i:i+256])
                lp = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], pid=None, style=False)
                loss = (-lp.gather(1, b["tg"][:,None]).squeeze(1)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            del B, D
        print(f"[twin {TWIN} ep {ep+1}] {json.dumps(evaluate())}", flush=True)
    torch.save(m.state_dict(), f"data/movehead_cache/checkpoints/base_hi/sf_smoke_twin{TWIN}{(chr(95) + ENGINE_TAG) if ENGINE_TAG else ''}.pt")
    print("TWIN DONE", flush=True)


if __name__ == "__main__":
    main()
