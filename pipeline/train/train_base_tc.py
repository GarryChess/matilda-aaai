"""Train the TC-conditioned v2 base (V2-E10): set-transformer with a numeric
time-control pair [log1p(base_s), log1p(inc_s)] in the context-encoder input, so
blitz/rapid are points in a continuous space (usable, untested, on other TCs).

Training pool = style_support npz (TC via aligned *_tc parquets) + base_extra npz
(TC embedded). Query/heldout rows are excluded by construction. Eval per epoch on
the style_query split: full-vocab rel-NLL vs Maia-3, overall + per time class.

Usage: .venv/bin/python train/train_base_tc.py [epochs]
Saves data/movehead_cache/checkpoints/base/base_h8_tc.pt
"""
import glob, json, sys, numpy as np, pandas as pd, torch, torch.nn as nn

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
BUF = 60
FD = 4
KEYS = ("maia_logits","maia_hidden","maia_importance","legal_mask","cand_idx","cand_logit","cand_valid","target","elo_self","player_id")


def tc_lookup(npz_path):
    """TC columns for an npz shard: embedded if present, else aligned *_tc parquet."""
    z = np.load(npz_path)
    if "tc_base" in z and z["tc_base"].any():  # all-zero TC = featurized from a non-TC parquet; use sidecar
        return z["tc_base"], z["tc_inc"]
    name = npz_path.split("/")[-2]            # style_support / style_query / ...
    stem = npz_path.split("__")[-1].replace(".npz", "")
    df = pd.read_parquet(f"data/positions/{name}_tc/{stem}.parquet", columns=["tc_base", "tc_inc"])
    assert len(df) == len(z["target"]), f"tc sidecar misaligned: {npz_path}"
    return df.tc_base.values, df.tc_inc.values


def load(fs):
    acc = {k: [] for k in KEYS + ("tc_base", "tc_inc")}
    for f in fs:
        z = np.load(f, allow_pickle=True)
        for k in KEYS:
            acc[k].append(z[k] if k in z else np.zeros(len(z["target"]), np.int32))
        tb, ti = tc_lookup(f)
        acc["tc_base"].append(tb); acc["tc_inc"].append(ti)
    return {k: np.concatenate(v) for k, v in acc.items()}


def tensors(d):
    N = len(d["target"])
    cl = torch.tensor(d["cand_logit"], dtype=torch.float32); val = torch.tensor(d["cand_valid"], dtype=torch.float32)
    ci = torch.tensor(d["cand_idx"]).long().clamp(min=0); clm = cl.masked_fill(val == 0, -1e9)
    m3r = torch.zeros_like(cl); m3r.scatter_(1, clm.argsort(1, descending=True), torch.arange(16).float().expand(N, 16))
    m3g = (clm.max(1, keepdim=True).values - cl) * val
    tok = torch.stack([cl/8, m3r/16, m3g/8, (m3r == 0).float()*val], -1)
    tcf = torch.stack([torch.log1p(torch.tensor(d["tc_base"], dtype=torch.float32))/7,
                       torch.log1p(torch.tensor(d["tc_inc"], dtype=torch.float32))/3], -1)
    return dict(ml=torch.tensor(d["maia_logits"], dtype=torch.float32),
                hid=torch.tensor(d["maia_hidden"], dtype=torch.float32),
                imp=torch.tensor(d["maia_importance"], dtype=torch.float32).reshape(N, -1),
                lm=torch.tensor(d["legal_mask"], dtype=torch.float32),
                ci=ci, tok=tok, val=val, tg=torch.tensor(d["target"]).long(),
                pid=torch.tensor(d["player_id"]).long().clamp(min=0), tcf=tcf,
                elo=d["elo_self"], tc_base=d["tc_base"], tc_inc=d["tc_inc"])


class TXTC(nn.Module):
    """The paper's set-transformer re-ranker (Method, "Set-transformer base with
    full-vocabulary re-ranking"; architecture figure). Mapping to the paper:
      - le/ae/he encoders + ct  -> the CONTEXT TOKEN z0 (Maia-3 logits, attention,
        hidden state, and the time-control pair (log1p(base), log1p(inc)))
      - me + tp                 -> CANDIDATE TOKENS z1..zk (per-move features +
        learned move-index embedding)
      - enc (no positional enc) -> permutation-invariant attention over {z0..zk}
      - dl (ZERO-INITIALIZED)   -> per-candidate residual delta_i; zero init gives
        the paper's untrained-model == Maia-3 property
      - scatter_add + softmax   -> "residual re-ranking": deltas are added back
        into the FULL 4352-d Maia-3 logits, normalized over all legal moves
        (full-vocabulary NLL; no candidate-set softmax anywhere)
      - spe/spp (zero-init proj)-> the 32-d player-style token added to z0
        (Dimension 2; trained with the base frozen)"""
    def __init__(s, L=2, H=128, heads=4, ff=256, drop=0.1, emb=32, le=128, sdim=32, n_players=1):
        super().__init__()
        s.le = nn.Sequential(nn.Linear(4352, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, le), nn.GELU())
        s.ae = nn.Sequential(nn.Linear(64, 64), nn.GELU()); s.he = nn.Sequential(nn.Linear(512, 128), nn.GELU(), nn.Dropout(drop))
        s.ct = nn.Linear(le + 64 + 128 + 2, H)          # +2: the TC pair
        s.me = nn.Embedding(4352, emb); nn.init.normal_(s.me.weight, std=.02)
        s.tp = nn.Linear(FD + emb, H)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(H, heads, ff, dropout=drop, batch_first=True, activation="gelu"), L, enable_nested_tensor=False)
        s.dl = nn.Linear(H, 1); nn.init.zeros_(s.dl.weight); nn.init.zeros_(s.dl.bias)
        s.spe = nn.Embedding(n_players + 1, sdim); nn.init.normal_(s.spe.weight, std=.02)
        s.spp = nn.Linear(sdim, H); nn.init.zeros_(s.spp.weight); nn.init.zeros_(s.spp.bias)
    def forward(s, mlb, hb, ib, lmb, cib, tokb, vb, tcf, pid=None, style=True):
        hb = hb/(hb.norm(dim=1, keepdim=True) + 1e-6)
        ct = s.ct(torch.cat([s.le(mlb), s.ae(ib), s.he(hb), tcf], -1))
        if style and pid is not None:
            ct = ct + s.spp(s.spe(pid))
        ct = ct.unsqueeze(1)
        cand = s.tp(torch.cat([tokb, s.me(cib)*vb.unsqueeze(-1)], -1))
        pad = torch.cat([torch.zeros(len(mlb), 1, device=mlb.device), (vb == 0).float()], 1).bool()
        o = s.enc(torch.cat([ct, cand], 1), src_key_padding_mask=pad)
        delta = s.dl(o[:, 1:]).squeeze(-1)*vb
        resid = torch.zeros_like(mlb); resid.scatter_add_(1, cib, delta)
        return torch.log_softmax(mlb + resid + torch.clamp(torch.log(lmb), min=-1e9), -1)


def to(b, ix, dev=dev):
    return {k: (v[ix].to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}


def main():
    EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 4
    train_files = sorted(glob.glob("data/movehead_cache/style_support/*.npz")) + \
                  sorted(glob.glob("data/movehead_cache/base_extra/*.npz"))
    qry_files = sorted(glob.glob("data/movehead_cache/style_query/*.npz"))
    print(f"dev={dev} train shards={len(train_files)} query shards={len(qry_files)}", flush=True)
    m = TXTC(heads=8).to(dev)
    opt = torch.optim.AdamW([p for n_, p in m.named_parameters() if not n_.startswith("sp")], lr=3e-4, weight_decay=1e-4)
    for n_, p_ in m.named_parameters():
        if n_.startswith("sp"): p_.requires_grad = False      # base training: no style
    print(f"params={sum(p.numel() for p in m.parameters() if p.requires_grad)/1e6:.2f}M", flush=True)

    def evaluate():
        m.eval(); nll3 = []; nllb = []; t13 = []; t1b = []; tcs = []; tis = []
        with torch.no_grad():
            for qf in range(0, len(qry_files), BUF):
                T = tensors(load(qry_files[qf:qf+BUF]))
                for i in range(0, len(T["tg"]), 1024):
                    b = to(T, slice(i, i+1024))
                    lp3 = torch.log_softmax(b["ml"] + torch.clamp(torch.log(b["lm"]), min=-1e9), -1)
                    lpb = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], pid=None, style=False)
                    nll3.append((-lp3.gather(1, b["tg"][:, None])).squeeze(1).cpu())
                    nllb.append((-lpb.gather(1, b["tg"][:, None])).squeeze(1).cpu())
                    t13.append((lp3.argmax(1) == b["tg"]).cpu())
                    t1b.append((lpb.argmax(1) == b["tg"]).cpu())
                tcs.append(T["tc_base"]); tis.append(T["tc_inc"]); del T
        n3 = torch.cat(nll3).numpy(); nb = torch.cat(nllb).numpy()
        a3 = torch.cat(t13).numpy(); ab = torch.cat(t1b).numpy()
        tb = np.concatenate(tcs); ti = np.concatenate(tis)
        r = lambda mk: float(100*(n3[mk].mean()-nb[mk].mean())/n3[mk].mean())
        blitz = (tb + 40*ti) < 480  # Lichess: est. duration = base + 40*inc; blitz < 480s
        return {"overall": r(np.ones(len(n3), bool)), "blitz": r(blitz), "rapid": r(~blitz),
                "ppl_maia3": float(np.exp(n3.mean())), "ppl_base": float(np.exp(nb.mean())),
                "top1_maia3": float(a3.mean()), "top1_base": float(ab.mean()),
                "top1_blitz_base": float(ab[blitz].mean()), "top1_rapid_base": float(ab[~blitz].mean())}

    rng = np.random.RandomState(0)
    for ep in range(EPOCHS):
        order = train_files.copy(); rng.shuffle(order); m.train()
        for bstart in range(0, len(order), BUF):
            B = tensors(load(order[bstart:bstart+BUF])); n = len(B["tg"])
            idx = np.arange(n); rng.shuffle(idx)
            for i in range(0, n, 256):
                b = to(B, idx[i:i+256])
                lp = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], pid=None, style=False)
                loss = (-lp.gather(1, b["tg"][:, None]).squeeze(1)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            del B
        print(f"[base_tc ep {ep+1}] {json.dumps(evaluate())}", flush=True)
    torch.save(m.state_dict(), "data/movehead_cache/checkpoints/base/base_h8_tc.pt")
    print("BASE_TC DONE", flush=True)


if __name__ == "__main__":
    main()
