"""Famous-player case study: per-player tier progression Maia-3 -> no-engine
twin -> Base -> Elite (Matilda) -> Elite+personal, on that player's temporally
HELD-OUT rows only (query splits). The personal tier uses PERSONAL_BASE
(default: base_3k) with STYLE_CKPT (default: style_token_3k, trained on the
frozen Elite) -- i.e., Matilda with the player's style vector, as the paper's
famous-player table caption states.
Accounts restricted to GM-titled, unflagged players
whose real-world attribution is widely public. Sample sizes are per-player and
rows are within-player correlated -- the table reports n and treats these as
case studies, not population estimates.

  .venv/bin/python eval/eval_famous.py

Writes data/movehead_cache/famous_players.json
"""
from __future__ import annotations
import glob, json
import numpy as np
import torch
import torch.nn as nn
import sys
for _d in ("lib", "train", "eval"):
    sys.path.insert(0, _d)
_argv = sys.argv; sys.argv = _argv[:1]
from train_base_tc import TXTC, dev
from train_sf_smoke import FD_BASE, FD_SF, tensors_sf
from train_base_hi import load_all, to, _keep_mask
sys.argv = _argv

FAMOUS = {  # username -> (real name, public-attribution note)
    "DrNykterstein": ("Magnus Carlsen", "titled GM account; universally reported"),
    "alireza2003": ("Alireza Firouzja", "titled GM account; widely reported"),
    "Vladimirovich9000": ("Daniil Dubov", "titled GM account; widely reported"),
    "Zhigalko_Sergei": ("Sergei Zhigalko", "titled GM account under his own name"),
    "Msb2": ("Matthias Bluebaum", "titled GM account; widely reported"),
    "GABUZYAN_CHESSMOOD": ("Hovhannes Gabuzyan", "titled GM account under his brand"),
}
MIN_ROWS = 100   # case studies; n reported per player, thin slices flagged

# ---- pids ----
pid = {}
for src, get in (("style_players_tc.json", lambda m: {p: v["id"] for p, v in m["players"].items()}),
                 ("hi2800_manifest.json", lambda m: m.get("pid_new", {})),
                 ("hi3k_manifest.json", lambda m: m.get("pid_new", {}))):
    m = json.load(open(f"data/positions/{src}"))
    for p, i in get(m).items():
        pid.setdefault(p, i)
_low = {k.lower(): k for k in pid}
targets = {}
for u in FAMOUS:
    k = _low.get(u.lower())
    if k and pid[k] > 0:
        targets[u] = pid[k]
print(f"targets: { {u: targets[u] for u in targets} }", flush=True)

# ---- models ----
def build(sf, sdim=32, n_players=1):
    m = TXTC(heads=8, sdim=sdim, n_players=n_players)
    m.tp = nn.Linear(FD_BASE + (FD_SF if sf else 0) + 32, m.tp.out_features)
    return m.to(dev)

def load_ck(m, path):
    sd = {k: v for k, v in torch.load(path, map_location=dev).items() if not k.startswith("sp")}
    m.load_state_dict(sd, strict=False); m.eval(); return m

import os
STYLE_CKPT = os.environ.get("STYLE_CKPT", "data/movehead_cache/checkpoints/base_elite/style_token_3k.pt")
PERSONAL_BASE = os.environ.get("PERSONAL_BASE", "data/movehead_cache/checkpoints/base_elite/base_3k.pt")
OUT_JSON = os.environ.get("OUT_JSON", "data/movehead_cache/famous_players_elite.json")
tok = torch.load(STYLE_CKPT, map_location=dev)
M = {"twinA": load_ck(build(True), "data/movehead_cache/checkpoints/base_hi/sf_smoke_twinA.pt"),
     "base": load_ck(build(True), "data/movehead_cache/checkpoints/base_hi/base_hi.pt"),
     "elite": load_ck(build(True), "data/movehead_cache/checkpoints/base_elite/base_3k.pt")}
M["personal"] = load_ck(build(True, tok["sdim"], tok["n_players"]), PERSONAL_BASE)
M["personal"].load_state_dict(tok["state_dict"], strict=False); M["personal"].eval()

# ---- gather each player's held-out rows ----
rows_by_pid = {p: [] for p in targets.values()}
for d_ in ("style_query", "hi2800_query", "hi3k_query"):
    for f in sorted(glob.glob(f"data/movehead_cache/{d_}/*.npz")):
        z = np.load(f)
        ids = np.abs(z["player_id"])
        hit = np.isin(ids, list(targets.values()))
        if not hit.any():
            continue
        km = _keep_mask(f)
        if km is not None:
            hit &= km
        d = load_all([f])  # mask-filtered
        ids2 = np.abs(d["player_id"])
        for p in targets.values():
            mk = ids2 == p
            if mk.any():
                rows_by_pid[p].append({k: v[mk] for k, v in d.items()})

out = {"note": "temporally held-out rows only; tiers share identical rows per player; "
               "rows are within-player correlated (case studies, not population estimates)",
       "players": {}}
with torch.no_grad():
    for user, p in targets.items():
        parts = rows_by_pid[p]
        if not parts:
            continue
        d = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
        if len(d["target"]) < MIN_ROWS:
            print(f"skip {user}: only {len(d['target'])} rows", flush=True)
            continue
        res = {}
        for tier, m in M.items():
            T = tensors_sf(d, tier != "twinA")
            nll, top = [], []
            m3n, m3t = [], []
            for i in range(0, len(T["tg"]), 1024):
                b = to(T, slice(i, i + 1024))
                kw = {}
                if tier == "personal":
                    pids = torch.full_like(b["tg"], p).clamp(max=tok["n_players"])
                    kw = dict(pid=pids, style=True)
                else:
                    kw = dict(pid=None, style=False)
                lp = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], **kw)
                nll.append((-lp.gather(1, b["tg"][:, None])).squeeze(1).cpu())
                top.append((lp.argmax(1) == b["tg"]).cpu())
                if tier == "base":
                    lp3 = torch.log_softmax(b["ml"] + torch.clamp(torch.log(b["lm"]), min=-1e9), -1)
                    m3n.append((-lp3.gather(1, b["tg"][:, None])).squeeze(1).cpu())
                    m3t.append((lp3.argmax(1) == b["tg"]).cpu())
            res[tier] = {"nll": float(torch.cat(nll).mean()), "top1": float(torch.cat(top).float().mean())}
            if m3n:
                res["maia3"] = {"nll": float(torch.cat(m3n).mean()), "top1": float(torch.cat(m3t).float().mean())}
        m3 = res["maia3"]["nll"]
        entry = {"real_name": FAMOUS[user][0], "attribution": FAMOUS[user][1],
                 "n_rows": int(len(d["target"])), "elo_mean": int(d["elo_self"].mean()),
                 "maia3": {"nll": round(m3, 4), "top1": round(res["maia3"]["top1"], 4)}}
        for tier in ("twinA", "base", "elite", "personal"):
            entry[tier] = {"vs_m3_pct": round(100 * (m3 - res[tier]["nll"]) / m3, 2),
                           "top1": round(res[tier]["top1"], 4)}
        out["players"][user] = entry
        print(user, json.dumps(entry), flush=True)

json.dump(out, open(OUT_JSON, "w"), indent=1)
print("FAMOUS DONE", flush=True)
