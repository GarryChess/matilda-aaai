"""Search-allocation probe, stage 1 (the dump): per-row NLL of the canonical
Matilda (base_3k) under three engine-evidence conditions -- no search, depth
14/10s, depth 21/30s -- on the dual-depth receipt's VERIFIED-HUMAN,
EVAL-SIDE rows (query/heldout splits only: the base never trained on any of
these rows). Alongside the three NLLs, every row carries strictly PRE-SEARCH
features (position/prior/clock properties known before paying for a search);
stage 2 (search_policy_fit.py) fits the allocation policy from this parquet
alone.

Deterministic: sorted shard order, loader-exact exclusion masks, no RNG.
Writes data/movehead_cache/search_policy_rows.parquet (~60k rows, small).

  .venv/bin/python eval/search_policy_dump.py
"""
from __future__ import annotations
import glob, json, os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import sys
for _d in ("lib", "train", "eval"):
    sys.path.insert(0, _d)
_argv = sys.argv; sys.argv = _argv[:1]
from train_base_tc import TXTC, dev
from train_sf_smoke import FD_BASE, FD_SF, tensors_sf
from train_base_hi import to
sys.argv = _argv

MISS = -32001
EVAL_DIRS = {"style_query": "style_query_tc", "style_heldout": "style_heldout_tc",
             "hi2800_query": "hi2800_query", "hi2800_heldout": "hi2800_heldout"}
BASE_CKPT = os.environ.get("BASE_CKPT", "data/movehead_cache/checkpoints/base_elite/base_3k.pt")
OUT = os.environ.get("OUT_PARQUET", "data/movehead_cache/search_policy_rows.parquet")


def ranks_from_cp(cp):
    cp = np.asarray(cp, np.float32)
    rk = np.zeros(len(cp), np.int8)
    scored = np.where(cp > MISS)[0]
    order = scored[np.argsort(-cp[scored], kind="stable")]
    for j, i in enumerate(order):
        rk[i] = j + 1
    return rk


print("=== 1. collect dual rows (eval-side dirs, human masks)", flush=True)
per_shard = defaultdict(list)
for f in sorted(glob.glob("data/sf_out/wave*/task_*.parquet")):
    df = pd.read_parquet(f, columns=["src", "row", "cp", "cp_dual"])
    df = df[df.cp_dual.notna()]
    for src, row, cp, cpd in zip(df.src, df.row, df.cp, df.cp_dual):
        d_, stem = src.split("//")
        if d_ in EVAL_DIRS:
            per_shard[(d_, stem)].append((int(row), np.asarray(cp, np.int32), np.asarray(cpd, np.int32)))
n_raw = sum(len(v) for v in per_shard.values())
for key in list(per_shard):
    mp = os.environ.get("MASK_DIR", "data/movehead_cache/exclusion_masks") + "/{}__{}.npy".format(*key)
    if os.path.exists(mp):
        keep = np.load(mp)
        per_shard[key] = sorted((t for t in per_shard[key] if keep[t[0]]), key=lambda t: t[0])
n_human = sum(len(v) for v in per_shard.values())
print(f"    {n_human:,} human eval-side rows (of {n_raw:,} raw) across {len(per_shard)} shards", flush=True)

print("=== 2. score three evidence conditions with base_3k", flush=True)
m = TXTC(heads=8)
m.tp = nn.Linear(FD_BASE + FD_SF + 32, m.tp.out_features)
m = m.to(dev)
sd = {k: v for k, v in torch.load(BASE_CKPT, map_location=dev).items() if not k.startswith("sp")}
m.load_state_dict(sd, strict=False); m.eval()

KEYS = ("maia_logits", "maia_hidden", "maia_importance", "legal_mask",
        "cand_idx", "cand_logit", "cand_valid", "target", "elo_self",
        "tc_base", "tc_inc", "ply", "phase", "win_prob", "player_id")
recs = []
with torch.no_grad():
    for (d_, stem), rows in sorted(per_shard.items()):
        if not rows:
            continue
        npzs = glob.glob(f"data/movehead_cache/{d_}/*__{stem}.npz")
        if not npzs:
            continue
        z = np.load(npzs[0])
        ix = np.array([r for r, _, _ in rows])
        # ground-truth row metadata from the positions parquet (raw universe);
        # also the fallback for npz shards featurized before tc was stored
        pq = f"data/positions/{EVAL_DIRS[d_]}/{stem}.parquet"
        meta = pd.read_parquet(pq, columns=["tc_base", "tc_inc", "ply", "clk_self"]).iloc[ix] \
            if os.path.exists(pq) else None
        base = {k: z[k][ix] for k in KEYS if k in z.files}
        for k in ("tc_base", "tc_inc", "ply"):
            if k not in base:
                base[k] = meta[k].values.astype(np.int32) if meta is not None \
                    else np.full(len(ix), 300 if k == "tc_base" else 0, np.int32)
        for k, dv in (("phase", 0), ("win_prob", 0.0)):
            if k not in base:
                base[k] = np.full(len(ix), dv, np.float32 if k == "win_prob" else np.int8)
        # pre-search prior features from Maia-3's masked policy
        ml = torch.tensor(base["maia_logits"], dtype=torch.float32)
        lm = torch.tensor(base["legal_mask"].astype(bool))
        p = torch.softmax(ml.masked_fill(~lm, float("-inf")), -1)
        top2 = torch.topk(p, 2, dim=-1).values.numpy()
        ent = (-(torch.where(p > 0, p * torch.log(p), torch.zeros_like(p))).sum(-1)).numpy()
        n_legal = lm.sum(-1).numpy()
        clk = meta.clk_self.values.astype(np.int32) if meta is not None \
            else np.full(len(ix), -1, np.int32)
        nlls = {}
        for tag in ("none", "d14", "d21"):
            d = dict(base)
            if tag == "none":
                d["sf_cp"] = np.zeros((len(ix), base["cand_idx"].shape[1]), np.int32)
                d["sf_rank"] = np.zeros((len(ix), base["cand_idx"].shape[1]), np.int8)
                d["sf_valid"] = np.zeros(len(ix), np.int8)
            else:
                col = 1 if tag == "d14" else 2
                cp = np.stack([r[col] for r in rows])
                d["sf_cp"] = cp
                d["sf_rank"] = np.stack([ranks_from_cp(c) for c in cp])
                d["sf_valid"] = np.ones(len(ix), np.int8)
            T = tensors_sf(d, True)
            acc = []
            for i in range(0, len(T["tg"]), 1024):
                b = to(T, slice(i, i + 1024))
                lp = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], pid=None, style=False)
                acc.append((-lp.gather(1, b["tg"][:, None])).squeeze(1).cpu().numpy())
            nlls[tag] = np.concatenate(acc)
        recs.append(pd.DataFrame({
            "src_dir": d_, "shard": stem, "row": ix,
            "pid": np.abs(base["player_id"]), "elo": base["elo_self"],
            "ply": base["ply"], "phase": base.get("phase", np.zeros(len(ix), np.int8)),
            "win_prob": base.get("win_prob", np.zeros(len(ix), np.float32)),
            "tc_base": base["tc_base"], "tc_inc": base["tc_inc"], "clk_self": clk,
            "prior_entropy": ent, "prior_top1": top2[:, 0], "prior_margin": top2[:, 0] - top2[:, 1],
            "n_legal": n_legal,
            "nll_none": nlls["none"], "nll_d14": nlls["d14"], "nll_d21": nlls["d21"]}))
        if len(recs) % 200 == 0:
            print(f"    {sum(len(r) for r in recs):,} rows scored", flush=True)

df = pd.concat(recs, ignore_index=True)
df.to_parquet(OUT, index=False)
_ex = json.load(open("data/movehead_cache/exclusions.json"))
import hashlib as _hl
json.dump({"n_rows": int(len(df)), "n_players": int(df.pid.nunique()),
           "base_ckpt": BASE_CKPT, "dirs": sorted(EVAL_DIRS),
           "mean_nll": {k: round(float(df[f"nll_{k}"].mean()), 4) for k in ("none", "d14", "d21")},
           "_provenance": {"exclusions": {"n_pids": len(_ex["bad_pids"]),
                           "sha1": _hl.sha1(json.dumps(_ex["bad_pids"]).encode()).hexdigest()[:12]}}},
          open(OUT.replace(".parquet", "_meta.json"), "w"), indent=1)
print(f"wrote {OUT}: {len(df):,} rows, {df.pid.nunique():,} players", flush=True)
print("SEARCH POLICY DUMP DONE", flush=True)
