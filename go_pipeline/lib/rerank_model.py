"""Go re-ranker (TXGO): the chess Matilda set-transformer ported to Go.

Faithful port of `pipeline/train/train_base_tc.py:TXTC` (see that file's docstring
for the paper<->code map). One context token z0 (built from the frozen human
prior's policy, ownership map, value-head summary, and a time-control pair, plus an
additive per-player style token) is prepended to k=24 candidate tokens (each a
per-candidate feature vector + learned move-index embedding). A positional-encoding-
free TransformerEncoder mixes them (permutation-invariant over candidates); a
ZERO-INITIALIZED head reads each candidate token to a scalar residual delta that is
scattered back into the full 362-move prior logits -> full-vocabulary log-softmax.
Zero-init delta + zero-init style projection give the paper's "untrained model ==
human prior" property (an untrained TXGO reproduces the prior's NLL exactly).

Vocab = 362 (361 board points + pass). Candidates k = 24 (the coverage-fixed k for
the claim band, REPRODUCE.md stage 2). The engine (search) feature block toggles as
one unit via `use_engine` -> the seed-paired twinA(no-engine)/twinB(engine) gate.
"""
from __future__ import annotations
import numpy as np, torch, torch.nn as nn

VOCAB = 362
K = 24
LOGEPS = -20.7      # log(1e-9); prob floor for "candidate is a real move"
FD_BASE = 4         # per-candidate prior features
FD_ENG = 7          # per-candidate engine (search) features
EMB = 32

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# assembled-cache arrays a shard carries (see build_rerank_cache.py)
CACHE_KEYS = ("policy", "ownership", "value", "target", "rank", "ply",
             "target_logp", "pid", "cand_vocab", "cand_logp", "eng", "scored", "tcf")


class TXGO(nn.Module):
    def __init__(s, L=2, H=128, heads=8, ff=256, drop=0.1, emb=EMB, sdim=32, n_players=1):
        super().__init__()
        # context-token encoders (Go analogs of chess le/ae/he + TC pair)
        s.le = nn.Sequential(nn.Linear(VOCAB, 256), nn.GELU(), nn.Dropout(drop),
                             nn.Linear(256, 128), nn.GELU())          # prior policy logits
        s.ae = nn.Sequential(nn.Linear(361, 64), nn.GELU())           # ownership (board-attn analog)
        s.he = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Dropout(drop))  # value summary (pooled-hidden analog)
        s.ct = nn.Linear(128 + 64 + 64 + 2, H)                        # +2: time-control pair
        s.me = nn.Embedding(VOCAB, emb); nn.init.normal_(s.me.weight, std=.02)
        s.tp = nn.Linear(FD_BASE + FD_ENG + emb, H)
        s.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(H, heads, ff, dropout=drop, batch_first=True,
                                       activation="gelu"), L, enable_nested_tensor=False)
        s.dl = nn.Linear(H, 1); nn.init.zeros_(s.dl.weight); nn.init.zeros_(s.dl.bias)
        s.spe = nn.Embedding(n_players + 1, sdim); nn.init.normal_(s.spe.weight, std=.02)
        s.spp = nn.Linear(sdim, H); nn.init.zeros_(s.spp.weight); nn.init.zeros_(s.spp.bias)

    def forward(s, blog, own, val6, cib, tokb, vb, tcf, pid=None, style=True):
        # blog: (N,362) base prior logits = log(policy); own:(N,361); val6:(N,6);
        # cib:(N,K) long candidate vocab idx; tokb:(N,K,FD_BASE+FD_ENG); vb:(N,K) valid;
        # tcf:(N,2); pid:(N,) player id.
        ct = s.ct(torch.cat([s.le(blog), s.ae(own), s.he(val6), tcf], -1))
        if style and pid is not None:
            ct = ct + s.spp(s.spe(pid))
        ct = ct.unsqueeze(1)
        cand = s.tp(torch.cat([tokb, s.me(cib) * vb.unsqueeze(-1)], -1))
        pad = torch.cat([torch.zeros(len(blog), 1, device=blog.device), (vb == 0).float()], 1).bool()
        o = s.enc(torch.cat([ct, cand], 1), src_key_padding_mask=pad)
        delta = s.dl(o[:, 1:]).squeeze(-1) * vb
        resid = torch.zeros_like(blog); resid.scatter_add_(1, cib, delta)
        return torch.log_softmax(blog + resid, -1)


def build_tok(d, use_engine):
    """Per-candidate feature tensor (N,K,FD_BASE+FD_ENG) from an assembled shard dict.
    Mirrors chess `tensors_sf`: 4 prior features + 7 engine features, each engine
    feature multiplied by `scored` so unannotated candidates zero the block
    (graceful degradation). use_engine=False zeros the whole engine block (twin A)."""
    N = len(d["target"])
    cl = torch.as_tensor(d["cand_logp"], dtype=torch.float32)         # (N,K) log-prob of candidate
    vb = (cl > LOGEPS).float()
    clm = cl.masked_fill(vb == 0, -1e9)
    m3r = torch.zeros_like(cl)
    m3r.scatter_(1, clm.argsort(1, descending=True), torch.arange(K, dtype=torch.float32).expand(N, K))
    m3g = (clm.max(1, keepdim=True).values - cl) * vb                 # log-prob gap to best candidate
    base = [cl / 10, m3r / K, m3g / 8, (m3r == 0).float() * vb]

    e = torch.as_tensor(d["eng"], dtype=torch.float32)               # (N,K,6): wr, lead, leadloss, order, vshare, top1
    scored = torch.as_tensor(d["scored"], dtype=torch.float32)       # (N,K)
    wr, lead, leadloss, order, vshare, top1 = (e[..., i] for i in range(6))
    eng = [scored,
           ((wr - 0.5) * 2) * scored,
           torch.tanh(lead / 10) * scored,
           -(torch.clamp(leadloss / 10, 0, 3) / 3) * scored,
           (order / K) * scored,
           top1 * scored,
           vshare * scored]
    if not use_engine:
        eng = [torch.zeros_like(x) for x in eng]
    return torch.stack(base + eng, -1), vb


def load_cache(files):
    """Concatenate a list of assembled .npz shards into one dict of arrays."""
    acc = {k: [] for k in CACHE_KEYS + ("game_id", "band")}
    for f in files:
        z = np.load(f, allow_pickle=True)
        for k in acc:
            acc[k].append(z[k])
    return {k: np.concatenate(v) for k, v in acc.items()}


def tensors(d, use_engine):
    """Assembled shard dict -> model-ready tensors (CPU). blog = base prior logits."""
    policy = torch.as_tensor(np.asarray(d["policy"], np.float32))
    blog = torch.log(policy.clamp_min(1e-12))
    tok, vb = build_tok(d, use_engine)
    out = dict(
        blog=blog,
        own=torch.as_tensor(np.asarray(d["ownership"], np.float32)),
        val6=torch.as_tensor(np.asarray(d["value"], np.float32)),
        cib=torch.as_tensor(np.asarray(d["cand_vocab"], np.int64)).clamp_min(0),
        tok=tok, val=vb,
        tcf=torch.as_tensor(np.asarray(d["tcf"], np.float32)),
        tg=torch.as_tensor(np.asarray(d["target"], np.int64)),
        pid=torch.as_tensor(np.asarray(d["pid"], np.int64)).clamp_min(0),
        rank=np.asarray(d["rank"]),
        target_logp=np.asarray(d["target_logp"], np.float32),
    )
    return out


def to(b, ix, device=dev):
    return {k: (v[ix].to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
