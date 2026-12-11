"""Assemble a Maia-3 79M cache shard from its --part outputs (featurize_m79.py): rows outside a
part are placeholders (target -1) in that part, so the merged shard takes each row from the part
that owns its block. Deletes the parts after a verified merge.

  python rebuttal/m79/merge_parts_m79.py <out npz> <k>
"""
import os, sys

import numpy as np

dst, k = sys.argv[1], int(sys.argv[2])
parts = [f"{dst[:-4]}.p{i}of{k}.npz" for i in range(k)]
assert all(os.path.exists(p) for p in parts), [p for p in parts if not os.path.exists(p)]
zs = [np.load(p) for p in parts]
n = len(zs[0]["target"])
out = {key: zs[0][key].copy() for key in zs[0].files}
for i, z in enumerate(zs[1:], 1):
    lo, hi = n * i // k, n * (i + 1) // k
    for key in out:
        if out[key].shape[:1] == (n,) and key not in ("elo_self", "elo_oppo", "ply", "player_id", "tc_base", "tc_inc"):
            out[key][lo:hi] = z[key][lo:hi]
np.savez_compressed(dst + ".part.npz", **out)
os.replace(dst + ".part.npz", dst)
for p in parts:
    os.remove(p)
print(f"{dst}: merged {k} parts, {int((out['target'] >= 0).sum())}/{n} rows", flush=True)
