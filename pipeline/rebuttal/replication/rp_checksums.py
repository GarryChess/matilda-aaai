"""Replication (rp_) step 4b: per-shard SHA-256 of the Maia-3 featurization (maia_logits, cand_idx,
cand_logit, target) so anyone regenerating the rp_query cache can confirm it matches ours.

Inputs : data/movehead_cache/<split>/<split>__positions_NNNN.npz
Outputs: data/movehead_cache/<split>/_sha256.json   {shard: {array: sha256}}   (ships with the release)

  ../env/venv/bin/python rebuttal/replication/rp_checksums.py
"""
import glob, hashlib, json, os

import numpy as np

SPLIT = os.environ.get("RP_SPLIT", "rp_query")  # rp_query = all six months (paper); rp_early = early read
out = {}
for f in sorted(glob.glob(f"data/movehead_cache/{SPLIT}/{SPLIT}__positions_*.npz")):
    z = np.load(f)
    out[f.split("/")[-1]] = {k: hashlib.sha256(np.ascontiguousarray(z[k]).tobytes()).hexdigest()
                             for k in ("maia_logits", "cand_idx", "cand_logit", "target")}
json.dump(out, open(f"data/movehead_cache/{SPLIT}/_sha256.json", "w"), indent=1)
print(f"{len(out)} shards hashed")
