"""Empirical audit of the GM-band headline numbers (run before reporting):

A. Target-injection check: rate of target ∈ top-16 candidates per split/band.
   An injected candidate set would show ~100%; honest Maia-3 top-16 coverage is
   lower and should degrade where Maia-3 is out-of-domain (GM bands).
B. Full-vocab check: on a small CPU sample, verify the model's output
   distribution sums to 1 over the FULL legal vocab, and that rows whose target
   is OUTSIDE the candidates still receive nonzero model probability there
   (residual-on-full-distribution, not candidate softmax).
C. Split-disjointness: exact (player,fen,move) key overlap between eval splits
   and training splits must be ZERO rows (streamed, crc32-hashed keys).

  .venv/bin/python eval/audit_numbers.py
"""
from __future__ import annotations
import glob, json, zlib
import numpy as np
import pandas as pd

print("=== A. target-in-candidates rate (label-injection check)")
for split in ("style_query", "hi2800_query"):
    tin, tot, tneg = [], 0, 0
    elos = []
    for f in sorted(glob.glob(f"data/movehead_cache/{split}/*.npz")):
        z = np.load(f)
        tg, ci, cv, el = z["target"], z["cand_idx"], z["cand_valid"], z["elo_self"]
        ok = tg >= 0
        tneg += int((~ok).sum()); tot += len(tg)
        hit = ((ci == tg[:, None]) & (cv > 0)).any(1) & ok
        tin.append(hit); elos.append(el)
    hit = np.concatenate(tin); el = np.concatenate(elos)
    print(f"{split}: rows={tot:,} target=-1 rows={tneg:,} ({100*tneg/tot:.3f}%)")
    for lo, hi in [(2500, 2800), (2800, 3000), (3000, 4000)]:
        mk = (el >= lo) & (el < hi)
        if mk.sum():
            print(f"  {lo}-{hi}: target-in-cand {100*hit[mk].mean():.2f}% (n={mk.sum():,})")

print("=== B. full-vocab distribution check (CPU, 2048 rows)")
import sys, torch, torch.nn as nn
for _d in ("lib", "train", "eval"): sys.path.insert(0, _d)
import train_base_tc as B
B.dev = torch.device("cpu")
import train_sf_smoke as S
S.dev = torch.device("cpu")
from train_sf_smoke import FD_BASE, FD_SF
import train_style_token_hi as T
ck = torch.load("data/movehead_cache/checkpoints/base_hi/style_token_hi.pt", map_location="cpu")
m = B.TXTC(heads=8, sdim=ck["sdim"], n_players=ck["n_players"])
m.tp = nn.Linear(FD_BASE + FD_SF + 32, m.tp.out_features)
sd = {k: v for k, v in torch.load("data/movehead_cache/checkpoints/base_hi/base_hi.pt", map_location="cpu").items() if not k.startswith("sp")}
m.load_state_dict(sd, strict=False); m.load_state_dict(ck["state_dict"], strict=False); m.eval()
d = T.load(sorted(glob.glob("data/movehead_cache/hi2800_query/*.npz"))[:1])
Tt = T.tensors(d)
with torch.no_grad():
    b = {k: (v[:2048] if torch.is_tensor(v) else v[:2048]) for k, v in Tt.items()}
    lp = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], pid=b["pid"])
p = lp.exp()
mass = p.sum(1)
print(f"prob mass over FULL vocab: min={mass.min():.6f} max={mass.max():.6f} (must be ~1)")
n_legal = (b["lm"] > 0).sum(1)
print(f"legal moves/row: median {n_legal.median().item():.0f}; vocab dim {lp.shape[1]}")
tg = b["tg"]; ci = b["ci"]; cv = b["val"]
outside = ~(((ci == tg[:, None]) & (cv > 0)).any(1))
if outside.any():
    po = p.gather(1, tg[:, None]).squeeze(1)[outside]
    print(f"rows with target OUTSIDE candidates: {outside.sum().item()}/{len(tg)}; "
          f"model prob on those targets: min={po.min():.2e} mean={po.mean():.4f} (must be > 0)")
mask_illegal = (b["lm"] == 0)
print(f"prob mass on ILLEGAL moves: max={(p*mask_illegal).sum(1).max():.2e} (must be ~0)")

print("=== C. split disjointness (exact player+fen+move keys, crc32-hashed)")
def keyset(dirs):
    ks = set()
    for name in dirs:
        for f in sorted(glob.glob(f"data/positions/{name}/positions_*.parquet")):
            df = pd.read_parquet(f, columns=["player", "fen", "target_move"])
            for s in (df.player + "\x00" + df.fen + "\x00" + df.target_move):
                ks.add(zlib.crc32(s.encode()))
    return ks

evalk = keyset(["style_query_tc", "hi2800_query"])
print(f"eval keys: {len(evalk):,}")
for train in ("style_support_tc", "base_extra", "hi2800_support"):
    hits = 0; rows = 0
    for f in sorted(glob.glob(f"data/positions/{train}/positions_*.parquet")):
        df = pd.read_parquet(f, columns=["player", "fen", "target_move"])
        rows += len(df)
        for s in (df.player + "\x00" + df.fen + "\x00" + df.target_move):
            if zlib.crc32(s.encode()) in evalk:
                hits += 1
    print(f"{train}: {rows:,} rows, key-overlap with eval = {hits} (crc32 collisions expected ~{rows*len(evalk)/2**32:.0f})")
print("AUDIT DONE")
