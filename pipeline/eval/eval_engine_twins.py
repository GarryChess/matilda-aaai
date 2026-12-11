"""Engine-family robustness (tab:engines): is the candidate-feature mechanism
Stockfish-specific, or does any strong engine's scores work?

Three twins share ALL training exposure (identical data, seeds, schedule),
differing only in the candidate engine block:
  A = sf_smoke_twinA.pt      no engine features (block zeroed)
  B = sf_smoke_twinB.pt      Stockfish features (depth 14/10s, multipv=16)
  C = sf_smoke_twinB_lc0.pt  Lc0 features (v0.31.2, 800 nodes, distilled net)
Per band the engine marginal is (gain vs Maia-3) minus twin A's gain -- the
same contamination-immune attribution as the paper's SF gate, per family.

Runs on style_query 2800+ human rows (BOT/TOS keep-masks via load_hi). Twin B
scores with sf_sidecar features, twin C with sf_sidecar_lc0; rows identical.

  .venv/bin/python eval/eval_engine_twins.py

Writes data/movehead_cache/engine_twins.json (consumed by
tools/make_paper_tables.py -> paper/shared/tables/engines.tex).
"""
from __future__ import annotations
import glob, hashlib, json, os, sys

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


def load_twin(path):
    m = TXTC(heads=8)
    m.tp = nn.Linear(FD_BASE + FD_SF + 32, m.tp.out_features)
    sd = {k: v for k, v in torch.load(path, map_location=dev).items() if not k.startswith("sp")}
    m.load_state_dict(sd, strict=False)
    return m.to(dev).eval()


def banded_gain(m, Q):
    nll3, nllm = [], []
    with torch.no_grad():
        for i in range(0, len(Q["tg"]), 1024):
            b = to(Q, slice(i, i + 1024))
            lp3 = torch.log_softmax(b["ml"] + torch.clamp(torch.log(b["lm"]), min=-1e9), -1)
            lpm = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], pid=None, style=False)
            nll3.append((-lp3.gather(1, b["tg"][:, None])).squeeze(1).cpu())
            nllm.append((-lpm.gather(1, b["tg"][:, None])).squeeze(1).cpu())
    n3, nm, el = torch.cat(nll3).numpy(), torch.cat(nllm).numpy(), Q["elo"]
    out = {}
    for lo, hi in BANDS:
        mk = (el >= lo) & (el < hi)
        if mk.sum() > 200:
            out[f"{lo}-{hi}"] = (float(100 * (n3[mk].mean() - nm[mk].mean()) / n3[mk].mean()), int(mk.sum()))
    return out


qry = sorted(glob.glob("data/movehead_cache/style_query/*.npz"))

print("=== twin A (no engine)", flush=True)
tss.SIDECAR_DIR = "sf_sidecar"
QT = load_hi(qry)
gA = banded_gain(load_twin(f"{CK}/sf_smoke_twinA.pt"), tensors_sf(QT, use_sf=False))

print("=== twin B (stockfish)", flush=True)
gB = banded_gain(load_twin(f"{CK}/sf_smoke_twinB.pt"), tensors_sf(QT, use_sf=True))
sf_cov = float(QT["sf_valid"].mean())

print("=== twin C (lc0)", flush=True)
tss.SIDECAR_DIR = "sf_sidecar_lc0"
QT_l = load_hi(qry)
assert len(QT_l["target"]) == len(QT["target"]), "row universes differ between sidecar loads"
gC = banded_gain(load_twin(f"{CK}/sf_smoke_twinB_lc0.pt"), tensors_sf(QT_l, use_sf=True))
lc0_cov = float(QT_l["sf_valid"].mean())

out = {}
for band in gA:
    a, n = gA[band]
    out[band] = {"n": n, "twinA_vs_m3": round(a, 3),
                 "sf_vs_m3": round(gB[band][0], 3), "lc0_vs_m3": round(gC[band][0], 3),
                 "sf_marginal": round(gB[band][0] - a, 3),
                 "lc0_marginal": round(gC[band][0] - a, 3)}

exc = json.load(open("data/movehead_cache/exclusions.json")) if os.environ.get("INCLUDE_BOTS") != "1" else None
out["_provenance"] = {
    "exclusions": {"n_pids": len(exc["bad_pids"]),
                   "sha1": hashlib.sha1(json.dumps(exc["bad_pids"]).encode()).hexdigest()[:12]} if exc else "INCLUDE_BOTS",
    "coverage": {"sf_valid_mean": round(sf_cov, 4), "lc0_valid_mean": round(lc0_cov, 4)},
    "lc0": "v0.31.2 blas, t1-256x10-distilled-swa-2432500, LIMIT_NODES=800 (wave6_lc0_human)",
    "sf": "stockfish depth 14/10s multipv=16 (waves 1+2)"}
json.dump(out, open("data/movehead_cache/engine_twins.json", "w"), indent=1)
print(json.dumps(out, indent=1))
print("ENGINE TWINS DONE", flush=True)
