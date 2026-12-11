"""Per-row eval dumps for player-stratified bootstrap CIs: pid, elo, and NLL per
model for every eval row, written as parquet. compute_cis.py resamples PLAYERS
from these (rliable stratified bootstrap), so any table number gets a CI without
re-running models.

  .venv/bin/python eval/eval_perplayer.py --set main     # style+hi2800 query: maia3/base/generic/personal
  .venv/bin/python eval/eval_perplayer.py --set lostyle  # lostyle_query: + posthoc embeddings
  .venv/bin/python eval/eval_perplayer.py --set hi3k     # hi3k_query: maia3/base_hi/base_3k

Writes data/movehead_cache/perplayer_<set>.parquet
"""
from __future__ import annotations
import argparse, glob, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import sys
for _d in ("lib", "train", "eval"): sys.path.insert(0, _d)
_argv = sys.argv
sys.argv = _argv[:1]
from train_base_tc import TXTC, dev, BUF
from train_sf_smoke import FD_BASE, FD_SF
from train_style_token_hi import tensors, load, to
sys.argv = _argv


def build(n_players, sdim=32):
    m = TXTC(heads=8, sdim=sdim, n_players=n_players)
    m.tp = nn.Linear(FD_BASE + FD_SF + 32, m.tp.out_features)
    return m.to(dev)


def load_base(m, ckpt):
    sd = {k: v for k, v in torch.load(ckpt, map_location=dev).items() if not k.startswith("sp")}
    m.load_state_dict(sd, strict=False)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["main", "lostyle", "hi3k"], dest="which")
    args = ap.parse_args()

    import os
    STYLE_CKPT = os.environ.get("STYLE_CKPT", "data/movehead_cache/checkpoints/base_hi/style_token_hi.pt")
    BASE_CKPT = os.environ.get("BASE_CKPT", "data/movehead_cache/checkpoints/base_hi/base_hi.pt")
    PH_CKPT = os.environ.get("PH_CKPT", "data/movehead_cache/checkpoints/base_hi/posthoc_lostyle.pt")
    MODEL_TAG = os.environ.get("MODEL_TAG", "")  # suffix for the output parquet
    ck = torch.load(STYLE_CKPT, map_location=dev)
    if args.which == "main":
        qry = sorted(glob.glob("data/movehead_cache/style_query/*.npz")) + \
              sorted(glob.glob("data/movehead_cache/hi2800_query/*.npz"))
        m = load_base(build(ck["n_players"], ck["sdim"]), BASE_CKPT)
        m.load_state_dict(ck["state_dict"], strict=False)
        heads = {"base": dict(pid=None, style=False), "generic": "zero", "personal": "pid"}
        models = {"": m}
    elif args.which == "lostyle":
        qry = sorted(glob.glob("data/movehead_cache/lostyle_query/*.npz"))
        mf = json.load(open("data/positions/lostyle_manifest.json"))
        ph = torch.load(PH_CKPT, map_location=dev)
        m = load_base(build(mf["max_pid"], ck["sdim"]), BASE_CKPT)
        n_old = ph["n_old"]; old = ck["state_dict"]
        with torch.no_grad():
            m.spe.weight[:n_old] = old["spe.weight"].to(dev)
            m.spe.weight[n_old:] = ph["spe_new"].to(dev)
            m.spp.weight.copy_(old["spp.weight"].to(dev)); m.spp.bias.copy_(old["spp.bias"].to(dev))
        heads = {"generic": "zero", "personal": "pid"}
        models = {"": m}
    else:  # hi3k
        qry = sorted(glob.glob("data/movehead_cache/hi3k_query/*.npz"))
        heads = {"base": dict(pid=None, style=False)}
        models = {"_hi": load_base(build(1), "data/movehead_cache/checkpoints/base_hi/base_hi.pt"),
                  "_3k": load_base(build(1), "data/movehead_cache/checkpoints/base_elite/base_3k.pt")}

    for m in models.values():
        m.eval()
    cols = {"pid": [], "elo": [], "nll_m3": []}
    for tag in models:
        for h in heads:
            cols[f"nll_{h}{tag}"] = []
    with torch.no_grad():
        for qf in range(0, len(qry), BUF):
            d = load(qry[qf:qf+BUF])
            d["player_id"] = np.abs(d["player_id"])
            T = tensors(d)
            for i in range(0, len(T["tg"]), 1024):
                sl = slice(i, i+1024)
                b = to(T, sl)
                lp3 = torch.log_softmax(b["ml"] + torch.clamp(torch.log(b["lm"]), min=-1e9), -1)
                cols["nll_m3"].append((-lp3.gather(1, b["tg"][:, None])).squeeze(1).cpu().numpy())
                cols["pid"].append(b["pid"].cpu().numpy())
                cols["elo"].append(np.asarray(T["elo"])[sl])  # elo is numpy: to() does NOT slice it
                for tag, m in models.items():
                    for h, mode in heads.items():
                        kw = mode if isinstance(mode, dict) else (
                            dict(pid=torch.zeros_like(b["pid"]), style=True) if mode == "zero"
                            else dict(pid=b["pid"], style=True))
                        lp = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], **kw)
                        cols[f"nll_{h}{tag}"].append((-lp.gather(1, b["tg"][:, None])).squeeze(1).cpu().numpy())
            del T

    df = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})
    df["pid"] = df.pid.astype(np.int32); df["elo"] = df.elo.astype(np.int16)
    for c in df.columns:
        if c.startswith("nll"):
            df[c] = df[c].astype(np.float32)
    out = f"data/movehead_cache/perplayer_{args.which}{MODEL_TAG}.parquet"
    df.to_parquet(out, index=False)
    import hashlib as _hl, os as _os
    _ex_p = "data/movehead_cache/exclusions.json"
    _prov = {"exclusions": None}
    if _os.path.exists(_ex_p) and _os.environ.get("INCLUDE_BOTS") != "1":
        _ex = json.load(open(_ex_p))
        _prov["exclusions"] = {"n_pids": len(_ex["bad_pids"]),
            "sha1": _hl.sha1(json.dumps(_ex["bad_pids"]).encode()).hexdigest()[:12]}
    json.dump({"_provenance": _prov}, open(out.replace(".parquet", "_provenance.json"), "w"))
    print(f"wrote {out}: {len(df):,} rows, {df.pid.nunique():,} players, cols={list(df.columns)}", flush=True)


if __name__ == "__main__":
    main()
