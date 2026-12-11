"""Decompose the engine marginal (2800+ seed-paired +/-engine pair) into its
mechanism slices. Mirrors eval_engine_twins.py row loading/scoring exactly,
then partitions rows by
  (played move == Stockfish top-1?) x (prior's top choice refuted at >= T cp?)
where refuted means the prior's top candidate scores at least T centipawns
below the engine-best candidate. Per band and slice: the engine marginal
(with-engine gain minus no-engine gain, % NLL vs Maia-3) and its share of the
total NLL reduction; plus how often the mover avoided the prior's refuted top
choice. This is the quantitative form of the mechanism paragraph in the
qualitative-breakdowns appendix.

  .venv/bin/python eval/eval_engine_decomp.py

Writes data/movehead_cache/engine_decomp.json (consumed by
tools/make_paper_tables.py and tools/verify_paper_numbers.py).
"""
from __future__ import annotations
import glob, json, sys

import numpy as np
import torch
import torch.nn as nn

for _d in ("lib", "train", "eval"):
    sys.path.insert(0, _d)
_argv = sys.argv; sys.argv = _argv[:1]
import train_sf_smoke as tss
from train_sf_smoke import FD_BASE, FD_SF, load_hi, tensors_sf, to
from train_base_tc import TXTC, dev
sys.argv = _argv

CK = "data/movehead_cache/checkpoints/base_hi"
BANDS = [(2800, 2900), (2900, 3000), (3000, 4000), (2800, 4000)]
THRESHOLDS = (50, 100, 200)


def load_twin(path):
    m = TXTC(heads=8)
    m.tp = nn.Linear(FD_BASE + FD_SF + 32, m.tp.out_features)
    sd = {k: v for k, v in torch.load(path, map_location=dev).items() if not k.startswith("sp")}
    m.load_state_dict(sd, strict=False)
    return m.to(dev).eval()


def perrow_nll(m, Q):
    nll3, nllm = [], []
    with torch.no_grad():
        for i in range(0, len(Q["tg"]), 1024):
            b = to(Q, slice(i, i + 1024))
            lp3 = torch.log_softmax(b["ml"] + torch.clamp(torch.log(b["lm"]), min=-1e9), -1)
            lpm = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], pid=None, style=False)
            nll3.append((-lp3.gather(1, b["tg"][:, None])).squeeze(1).cpu())
            nllm.append((-lpm.gather(1, b["tg"][:, None])).squeeze(1).cpu())
    return torch.cat(nll3).numpy(), torch.cat(nllm).numpy()


qry = sorted(glob.glob("data/movehead_cache/style_query/*.npz"))
tss.SIDECAR_DIR = "sf_sidecar"
QT = load_hi(qry)
print(f"rows: {len(QT['target']):,}", flush=True)

n3, nA = perrow_nll(load_twin(f"{CK}/sf_smoke_twinA.pt"), tensors_sf(QT, use_sf=False))
print("no-engine variant scored", flush=True)
_, nB = perrow_nll(load_twin(f"{CK}/sf_smoke_twinB.pt"), tensors_sf(QT, use_sf=True))
print("engine variant scored", flush=True)

cl = QT["cand_logit"].astype(np.float32); val = QT["cand_valid"].astype(bool)
ci = QT["cand_idx"].astype(np.int64); tg = QT["target"].astype(np.int64)
cp = QT["sf_cp"].astype(np.float32); srk = QT["sf_rank"].astype(np.int64)
sfv = QT["sf_valid"].astype(bool); elo = QT["elo_self"]

clm = np.where(val, cl, -1e9)
p1 = clm.argmax(1)                                   # prior's top-choice slot
scored = (cp > -32001) & val & sfv[:, None]
best = np.where(scored, cp, -1e9).max(1)
rows = np.arange(len(tg))
p1_loss = best - cp[rows, p1]                        # cp loss of the prior's top choice

hit = (ci == tg[:, None]) & val
played_slot = hit.argmax(1); played_found = hit.any(1)
agree = np.zeros(len(tg), bool)
agree[played_found] = srk[rows[played_found], played_slot[played_found]] == 1
played_p1 = played_found & (played_slot == p1)

keep = sfv & played_found & scored[rows, p1]
print(f"analyzed: {keep.sum():,} / {len(tg):,}", flush=True)


def gain(mk, nm):
    return float(100 * (n3[mk].mean() - nm[mk].mean()) / n3[mk].mean())


out = {"_provenance": {"rows_loaded": int(len(tg)), "rows_analyzed": int(keep.sum()),
                       "thresholds_cp": list(THRESHOLDS),
                       "pair": "sf_smoke_twinA/B (identical data+seed, +/-engine features)"}}
for lo, hi in BANDS:
    bm = keep & (elo >= lo) & (elo < hi)
    if bm.sum() < 500:
        continue
    b = {"n": int(bm.sum()), "overall_marginal": round(gain(bm, nB) - gain(bm, nA), 3)}
    total_red = (nA[bm] - nB[bm]).sum()
    for T in THRESHOLDS:
        ref = p1_loss >= T
        res = {"frac_refuted": round(float(ref[bm].mean()), 3),
               "avoid_rate_when_refuted": round(float((~played_p1)[bm & ref].mean()), 3),
               "avoid_rate_when_not": round(float((~played_p1)[bm & ~ref].mean()), 3)}
        for name, mk in [("agree_refuted", bm & agree & ref), ("agree_clean", bm & agree & ~ref),
                         ("deviate_refuted", bm & ~agree & ref), ("deviate_clean", bm & ~agree & ~ref)]:
            if mk.sum() < 50:
                res[name] = {"n": int(mk.sum())}
                continue
            res[name] = {"n": int(mk.sum()),
                         "marginal_pct": round(gain(mk, nB) - gain(mk, nA), 3),
                         "share_of_total_reduction": round(float((nA[mk] - nB[mk]).sum() / total_red), 3)}
        b[f"cp>={T}"] = res
    out[f"{lo}-{hi}"] = b

json.dump(out, open("data/movehead_cache/engine_decomp.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "_provenance"}, indent=1))
print("ENGINE DECOMP DONE", flush=True)
