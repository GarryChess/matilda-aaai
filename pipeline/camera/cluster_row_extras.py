"""Cluster-side row columns that rows.parquet cannot build locally, keyed (split, shard, row):

  sf_valid_v8, sf_top1_v8, sf_cploss_v8,
  m3top_cploss_v8                         engine columns (m3top = Maia-3's own top candidate) from the v8 sidecars the final model was
                                          trained and scored with (hi3k against its _m3fix
                                          re-featurized candidates)
  opp, opp_status                         the opponent of rows matched to their full game (Allie
                                          matching: style_query 2800+, hi2800_query, a 2500-2800
                                          sample); status as in rebuttal/opp_filter.py

  python camera/cluster_row_extras.py OUT_PARQUET        (run from code/, cluster paths)
"""
import glob, os, sys

import numpy as np, pandas as pd

sys.path.insert(0, "rebuttal")
from opp_filter import opponents, status, USERS, OPP  # noqa: E402
import json  # noqa: E402

MC = "data/movehead_cache"
parts = []
for split, src in (("style_query", "style_query"), ("hi2800_query", "hi2800_query"), ("hi3k_query", "hi3k_query_m3fix")):
    for f in sorted(glob.glob(f"{MC}/{src}/*.npz")):
        b = os.path.basename(f)
        sp = f"{MC}/sf_sidecar_v8/{b}"
        if not os.path.exists(sp):
            continue
        z = np.load(f); s = np.load(sp)
        ci, tg, cv = z["cand_idx"], z["target"], z["cand_valid"]
        cp, rk, val = s["sf_cp"], s["sf_rank"], s["sf_valid"].astype(bool)
        scored = (cp > -32001) & (cv > 0) & val[:, None]
        hit = (ci == tg[:, None]) & (cv > 0)
        best = np.where(scored, cp, -10 ** 9).max(1)
        played_cp = np.where(hit & scored, cp, -10 ** 9).max(1)
        top = (rk == 1) & scored
        parts.append(pd.DataFrame({
            "split": split, "shard": b, "row": np.arange(len(tg), dtype=np.int32),
            "sf_valid_v8": val & scored.any(1),
            "sf_top1_v8": (top & hit).any(1),
            "sf_cploss_v8": np.where(played_cp > -10 ** 9, (best - played_cp).astype(np.float32), np.nan),
            # the prior's own top choice (candidate slot 0: slots are sorted by Maia-3 logit)
            "m3top_cploss_v8": np.where(scored[:, 0], (best - cp[:, 0]).astype(np.float32), np.nan)}))
eng = pd.concat(parts, ignore_index=True)

opp = opponents()
got = json.load(open(OPP)) if os.path.exists(OPP) else {}
users = {k.lower(): v for k, v in USERS.items()}
look = lambda n: None if n is None else (users.get(n.lower()) or got.get(n))
opp = pd.DataFrame({"split": opp["split"], "shard": opp["shard_file"], "row": opp["row"].astype(np.int32),
                    "opp": opp["opp"], "opp_status": [status(look(n)) if n else "unknown" for n in opp["opp"]]})
out = eng.merge(opp, on=["split", "shard", "row"], how="outer")
assert not out.duplicated(["split", "shard", "row"]).any()
out.to_parquet(sys.argv[1], index=False)
print(len(eng), "engine rows;", len(opp), "opponent rows;", out.opp_status.value_counts(dropna=False).to_dict(), flush=True)
