"""Search-allocation probe, one-pass row table: every hi2800_query evaluation row (the main
benchmark's 2800+ split, strict v2 masks; 274,476 decisions, 582 players) scored by the final model
(three seeds) under six levels of engine evidence, plus strictly pre-search features for the
allocation policy. hi2800_query is used because the engine features available here (sf_sidecar)
reproduce the main table's per-row NLL on every one of its rows; on style_query they cover only the
July-annotated 8% (the full re-annotation, sf_sidecar_v8, is on the cluster).

Evidence levels (the same checkpoint each time; train_rb.to_gpu builds the features):
  none   no candidate searched (engine block zeroed, scored flag 0)
  k      only the prior's top-k candidates keep their engine features, k = 1, 2, 4, 8, 16
         (k = 16 is the main table's model as annotated; engine ranks recomputed among the k)
Per row and seed: nll_<level>_s<seed>, and kl<k>_s<seed> = KL(p_k || p_none) over the full
move vocabulary -- the NLL gain the model itself expects from that search, i.e. the gain a
calibrated model would realize on average without seeing the human's move.

Pre-search features (known before any search): rating, ply, phase, base/increment, clock,
the prior's top-16 candidate probabilities (sorted), its full-vocabulary entropy, the top-1
margin, the number of legal moves and the number of valid candidates.

Output: data/camera/analysis/search_alloc_rows.parquet (one row per evaluation decision).
search_alloc_fit.py checks nll_16 against perrow/matilda_s* row for row before using the table.

  .venv/bin/python camera/search_alloc_pass.py      (from pipeline/)

Feeds: technical supplement, "Search-allocation probe" (numbers.json section search_alloc ->
\\NSearchAlloc... macros; figure cam_search_alloc). Reproduction: release/reproduce/search_alloc.md.
"""
from __future__ import annotations

import os, sys

os.environ.setdefault("OUT_DIR", "/tmp/search_alloc_pass_scratch")
os.environ.setdefault("MODE", "eval")
os.environ.setdefault("SIDECAR", "sf_sidecar")
sys.path.insert(0, "rebuttal"); sys.path.insert(0, "camera")
import numpy as np, pandas as pd, torch  # noqa: E402
try:  # cluster copy of rebuttal/train_rb.py with TOPK_ENGINE (does not touch the shared file)
    import train_rb_sa as tr  # noqa: E402
except ImportError:
    import train_rb as tr  # noqa: E402

# cluster runs: SPLITS=style_query SHARD_SLICE=i/n SIDECAR=sf_sidecar_v8 SA_CKPT=... SA_OUT=...
CK = os.environ.get("SA_CKPT", "data/rebuttal/cluster_pull_20261205/runs/e1w_W_s{}/base_3k.pt")
OUT = os.environ.get("SA_OUT", "data/camera/analysis/search_alloc_rows.parquet")
SPLITS = os.environ.get("SPLITS", "hi2800_query").split(",")
SL = os.environ.get("SHARD_SLICE", "0/1")
SI, SN = (int(x) for x in SL.split("/"))
if os.path.exists(OUT) and os.environ.get("SA_OUT"):
    sys.exit(0)  # finished before a preemption
KS = (1, 2, 4, 8, 16)
B = 4096

models = []
for s in range(3):
    m = tr.make_model(); tr.load_init(m, CK.format(s)); m = m.to(tr.dev).eval(); models.append(m)

L = tr.Loader()
parts = []
for split in SPLITS:
    fs = tr.files(split)[SI::SN]
    names = np.array([f.split("/")[-1] for f in fs])
    with torch.no_grad():
        for D in L.groups(fs, tr.SIDECAR):
            n = len(D["target"])
            rec = {"split": np.full(n, split), "shard": names[D["shard"]], "row": D["row"]}
            # pre-search features
            cl = D["cand_logit"].astype(np.float32); cv = D["cand_valid"].astype(np.float32)
            z = np.where(cv > 0, cl, -1e9); z = z - z.max(1, keepdims=True)
            pc = np.exp(z) * (cv > 0); pc = pc / pc.sum(1, keepdims=True)
            pc = -np.sort(-pc, 1)
            for j in range(16):
                rec[f"pc{j + 1}"] = pc[:, j].astype(np.float32)
            rec["n_cand"] = (cv > 0).sum(1).astype(np.int8)
            rec["elo"] = D["elo_self"].astype(np.float32)
            rec["tc_base"] = np.asarray(D["tc_base"], np.float32); rec["tc_inc"] = np.asarray(D["tc_inc"], np.float32)
            T0 = tr.to_gpu(D, False)
            ent, marg, nleg = [], [], []
            for i in range(0, n, B):
                ix = slice(i, i + B)
                ml = T0["ml"][ix].float(); lm = T0["lm"][ix].float()
                lp3 = torch.log_softmax(ml + torch.clamp(torch.log(lm), min=-1e9), -1)
                p3 = lp3.exp()
                ent.append((-(p3 * lp3.clamp(min=-1e4)).sum(1)).cpu().numpy())
                t2 = p3.topk(2, 1).values
                marg.append((t2[:, 0] - t2[:, 1]).cpu().numpy())
                nleg.append(lm.sum(1).cpu().numpy())
            rec["prior_entropy"] = np.concatenate(ent).astype(np.float32)
            rec["prior_margin"] = np.concatenate(marg).astype(np.float32)
            rec["n_legal"] = np.concatenate(nleg).astype(np.int16)
            tg = T0["tg"]
            for s, m in enumerate(models):
                tr.TOPK_ENGINE = 0
                lpn = []
                for i in range(0, n, B):
                    lpn.append(tr.fwd(m, T0, slice(i, i + B))[0])
                lpn = torch.cat(lpn)
                rec[f"nll_none_s{s}"] = (-lpn.gather(1, tg[:, None])).squeeze(1).cpu().numpy()
                for k in KS:
                    tr.TOPK_ENGINE = k
                    T = tr.to_gpu(D, True)
                    nl, kl = [], []
                    for i in range(0, n, B):
                        ix = slice(i, i + B)
                        lp = tr.fwd(m, T, ix)[0]
                        nl.append((-lp.gather(1, tg[ix][:, None])).squeeze(1).cpu().numpy())
                        p = lp.exp()
                        kl.append((p * (lp - lpn[ix]).clamp(min=-1e4)).sum(1).clamp(min=0).cpu().numpy())
                    rec[f"nll_{k}_s{s}"] = np.concatenate(nl); rec[f"kl{k}_s{s}"] = np.concatenate(kl)
                    del T
                tr.TOPK_ENGINE = 0
            del T0
            parts.append(pd.DataFrame(rec))
            print(f"{split}: {sum(len(p) for p in parts):,} rows", flush=True)

df = pd.concat(parts, ignore_index=True)
for c in ("split", "shard"):
    df[c] = df[c].astype("category")
df.to_parquet(OUT + ".tmp", index=False); os.replace(OUT + ".tmp", OUT)
print(f"wrote {OUT}: {len(df):,} rows", flush=True)
if os.environ.get("SA_OUT"):
    tr.log({"done": True})
