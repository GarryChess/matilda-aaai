"""base_hi vs Maia-3 on loelo_eval (1000-2500, anonymous rows): the low-Elo
preservation check. No SF features exist below 2500 (sf_valid=0) and player_id
is -1, so this is Maia-3 vs the plain base head per 250-Elo band. CPU.

  .venv/bin/python eval/eval_loelo.py [--ckpt <path>] [--out <name>.json]
"""
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--ckpt", default="data/movehead_cache/checkpoints/base_hi/base_hi.pt")
_ap.add_argument("--out", default="loelo_eval_bands.json")
_a, _ = _ap.parse_known_args()
import sys as _sys
_sys.argv = _sys.argv[:1]   # sibling trainers parse argv at import time
import glob, json, sys
import numpy as np
import torch
import torch.nn as nn
for _d in ("lib", "train", "eval"): sys.path.insert(0, _d)
import train_base_tc as B
B.dev = torch.device("cpu")
import train_sf_smoke as S
S.dev = torch.device("cpu")
from train_base_tc import TXTC
from train_sf_smoke import FD_BASE, FD_SF
from train_style_token_hi import tensors, load

dev = torch.device("cpu")
ck = torch.load("data/movehead_cache/checkpoints/base_hi/style_token_hi.pt", map_location=dev)
m = TXTC(heads=8, sdim=ck["sdim"], n_players=ck["n_players"])
m.tp = nn.Linear(FD_BASE + FD_SF + 32, m.tp.out_features)
sd = {k: v for k, v in torch.load(_a.ckpt, map_location=dev).items() if not k.startswith("sp")}
m.load_state_dict(sd, strict=False); m.load_state_dict(ck["state_dict"], strict=False); m.eval()

qry = sorted(glob.glob("data/movehead_cache/loelo_eval/*.npz"))
nll3, nllb, t3, tb, elos = [], [], [], [], []
with torch.no_grad():
    for qf in range(0, len(qry), 2):
        T = tensors(load(qry[qf:qf+2]))
        for i in range(0, len(T["tg"]), 1024):
            b = {k: (v[i:i+1024] if torch.is_tensor(v) else v[i:i+1024]) for k, v in T.items()}
            lp3 = torch.log_softmax(b["ml"] + torch.clamp(torch.log(b["lm"]), min=-1e9), -1)
            lpb = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], pid=None, style=False)
            nll3.append((-lp3.gather(1, b["tg"][:, None])).squeeze(1))
            nllb.append((-lpb.gather(1, b["tg"][:, None])).squeeze(1))
            t3.append(lp3.argmax(1) == b["tg"]); tb.append(lpb.argmax(1) == b["tg"])
        elos.append(T["elo"]); del T

n3 = torch.cat(nll3).numpy(); nb = torch.cat(nllb).numpy()
a3 = torch.cat(t3).numpy(); ab = torch.cat(tb).numpy()
el = np.concatenate(elos)
out = {}
for lo, hi in [(1000,1250),(1250,1500),(1500,1750),(1750,2000),(2000,2250),(2250,2500),(1000,2500)]:
    mk = (el >= lo) & (el < hi)
    if mk.sum() < 500:
        continue
    out[f"{lo}-{hi}"] = {"n": int(mk.sum()),
        "maia3_nll": round(float(n3[mk].mean()), 4),
        "base_vs_m3_pct": round(float(100*(n3[mk].mean()-nb[mk].mean())/n3[mk].mean()), 3),
        "top1_m3": round(float(a3[mk].mean()), 4),
        "top1_base": round(float(ab[mk].mean()), 4)}
json.dump(out, open(f"data/movehead_cache/{_a.out}", "w"), indent=1)
print(json.dumps(out, indent=1))
print("LOELO EVAL DONE", flush=True)
