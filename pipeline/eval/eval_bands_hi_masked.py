"""band_eval_hi split by SEEN-KEY status: rows whose exact (player,fen,move) key
occurs in any training split vs rows never seen. The unseen slice is the
memorization-robust GM table. CPU by design (GPU busy); masks from the seen-key
audit (parquet order == npz order, asserted by row counts).

  .venv/bin/python eval/eval_bands_hi_masked.py
"""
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
import os
STYLE_CKPT = os.environ.get("STYLE_CKPT", "data/movehead_cache/checkpoints/base_hi/style_token_hi.pt")
BASE_CKPT = os.environ.get("BASE_CKPT", "data/movehead_cache/checkpoints/base_hi/base_hi.pt")
OUT_JSON = os.environ.get("OUT_JSON", "data/movehead_cache/band_eval_hi_seenkey.json")
ck = torch.load(STYLE_CKPT, map_location=dev)
m = TXTC(heads=8, sdim=ck["sdim"], n_players=ck["n_players"])
m.tp = nn.Linear(FD_BASE + FD_SF + 32, m.tp.out_features)
sd = {k: v for k, v in torch.load(BASE_CKPT, map_location=dev).items() if not k.startswith("sp")}
m.load_state_dict(sd, strict=False); m.load_state_dict(ck["state_dict"], strict=False); m.eval()

qry = sorted(glob.glob("data/movehead_cache/style_query/*.npz")) + \
      sorted(glob.glob("data/movehead_cache/hi2800_query/*.npz"))
_raw = np.concatenate([np.load("data/movehead_cache/seen_key_mask_style_query_tc.npy"),
                       np.load("data/movehead_cache/seen_key_mask_hi2800_query.npy")])
# seen-key masks live in the raw (pre-exclusion) parquet universe; the loader
# emits human-only rows -- bridge with the loader-exact exclusion masks.
_bp = "data/movehead_cache/exclusion_bridge_main.npy"
import os as _os
mask = _raw[np.load(_bp)] if _os.path.exists(_bp) and _os.environ.get("INCLUDE_BOTS") != "1" else _raw

nll = {k: [] for k in ("maia3", "base", "generic", "personal")}
top = {k: [] for k in nll}; elos = []
done = 0
with torch.no_grad():
    for qf in range(0, len(qry), 4):
        T = tensors(load(qry[qf:qf+4]))
        for i in range(0, len(T["tg"]), 1024):
            b = {k: (v[i:i+1024] if torch.is_tensor(v) else v[i:i+1024]) for k, v in T.items()}
            lp3 = torch.log_softmax(b["ml"] + torch.clamp(torch.log(b["lm"]), min=-1e9), -1)
            outs = {"maia3": lp3,
                    "base": m(b["ml"],b["hid"],b["imp"],b["lm"],b["ci"],b["tok"],b["val"],b["tcf"],pid=None,style=False),
                    "generic": m(b["ml"],b["hid"],b["imp"],b["lm"],b["ci"],b["tok"],b["val"],b["tcf"],pid=torch.zeros_like(b["pid"]),style=True),
                    "personal": m(b["ml"],b["hid"],b["imp"],b["lm"],b["ci"],b["tok"],b["val"],b["tcf"],pid=b["pid"],style=True)}
            for k, lp in outs.items():
                nll[k].append((-lp.gather(1, b["tg"][:, None])).squeeze(1))
                top[k].append(lp.argmax(1) == b["tg"])
        elos.append(T["elo"]); done += len(T["elo"]); del T
        if qf % 40 == 0:
            print(f"{done:,} rows", flush=True)

v = {k: torch.cat(x).numpy() for k, x in nll.items()}
a = {k: torch.cat(x).numpy() for k, x in top.items()}
el = np.concatenate(elos)
assert len(el) == len(mask), (len(el), len(mask))

def block(mk):
    n = int(mk.sum())
    if n < 500:
        return {"n": n}
    o = {"n": n, "maia3_nll": round(float(v["maia3"][mk].mean()), 4)}
    for k in ("base", "generic", "personal"):
        o[f"{k}_vs_m3_pct"] = round(float(100*(v["maia3"][mk].mean()-v[k][mk].mean())/v["maia3"][mk].mean()), 3)
    o["identity_pct"] = round(float(100*(v["generic"][mk].mean()-v["personal"][mk].mean())/v["generic"][mk].mean()), 3)
    o["top1_m3"] = round(float(a["maia3"][mk].mean()), 4)
    o["top1_personal"] = round(float(a["personal"][mk].mean()), 4)
    return o

out = {}
for lo, hi in [(2500,2800),(2800,2900),(2900,3000),(3000,4000),(2500,4000)]:
    bk = (el >= lo) & (el < hi)
    out[f"{lo}-{hi}_unseen"] = block(bk & ~mask)
    out[f"{lo}-{hi}_seen"] = block(bk & mask)
    out[f"{lo}-{hi}_all"] = block(bk)
json.dump(out, open(OUT_JSON, "w"), indent=1)
print(json.dumps(out, indent=1))
print("MASKED EVAL DONE", flush=True)
