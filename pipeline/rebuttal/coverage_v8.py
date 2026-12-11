"""Stockfish v8 annotation coverage of the strict-clean rows, per split.

For every shard with a v8 sidecar (data/movehead_cache/sf_sidecar_v8/<split>__positions_NNNN.npz,
key `sf_valid`) and a strict-filter mask (exclusion_masks_v2/<same stem>.npy, True = keep),
counts kept rows (`keep_v2_rows`) and kept rows the engine scored (`annotated_keep_v2_rows`).
sf_valid is per-row (any scored candidate) or per-candidate (reduced with any over the last axis).

Feeds: supplement audit/annotation paragraph (numbers.json `analysis.coverage`, macro
\\NAuditCoverageTotal in body.tex), read by camera/make_numbers.py.

  ../env/venv/bin/python rebuttal/coverage_v8.py > coverage_v8.json      (cluster, from code/)
"""
from __future__ import annotations

import collections, glob, json, os

import numpy as np

M = "data/movehead_cache"
ann, keep = collections.Counter(), collections.Counter()
for f in sorted(glob.glob(f"{M}/sf_sidecar_v8/*__positions_*.npz")):
    stem = os.path.basename(f)[:-4]
    mp = f"{M}/exclusion_masks_v2/{stem}.npy"
    if not os.path.exists(mp):
        continue
    split = stem.split("__")[0]
    v = np.load(f)["sf_valid"]
    v = v.astype(bool) if v.ndim == 1 else v.astype(bool).any(axis=-1)
    m = np.load(mp).astype(bool)
    assert len(v) == len(m), (stem, len(v), len(m))
    ann[split] += int((v & m).sum())
    keep[split] += int(m.sum())
print(json.dumps({"annotated_keep_v2_rows": dict(sorted(ann.items())), "keep_v2_rows": dict(sorted(keep.items())),
                  "total": int(sum(ann.values())),
                  "how": "sum over sf_sidecar_v8/*.npz of sf_valid & exclusion_masks_v2 keep (rebuttal/coverage_v8.py)"}, indent=1))
