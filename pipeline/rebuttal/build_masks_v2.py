"""Rebuttal E0b: strict per-shard KEEP masks. Excludes BOT, TOS, closed/disabled and
missing accounts (closed accounts hide title/TOS in the API, so they cannot be
verified). Same shard pairing as tools/build_exclusion_masks.py; writes to a NEW
directory so the July (BOT/TOS-only) masks remain the paper's provenance.

  .venv/bin/python rebuttal/build_masks_v2.py data/rebuttal/lichess_users_<date>.json

Writes data/movehead_cache/exclusion_masks_v2/<npz-stem>.npy and _meta.json (with a
sha1 of the excluded-name list, for provenance stamps).
"""
from __future__ import annotations
import glob, hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "tools")
users = json.load(open(sys.argv[1]))
july = json.load(open("data/movehead_cache/lichess_titles.json"))


def bad(n):
    u = users.get(n)
    if u is None:                      # not re-queried: fall back to July, closed counts as bad
        t = july.get(n, {"missing": True})
        return bool(t.get("missing") or t.get("title") == "BOT" or t.get("tos") or t.get("closed"))
    return bool(u.get("missing") or u.get("title") == "BOT" or u.get("tosViolation")
                or u.get("disabled") or u.get("closed"))


PAIRS = [
    ("style_support_tc", "style_support"), ("style_query_tc", "style_query"),
    ("style_heldout_tc", "style_heldout"), ("base_extra", "base_extra"),
    ("hi2800_support", "hi2800_support"), ("hi2800_query", "hi2800_query"),
    ("hi2800_heldout", "hi2800_heldout"),
    ("hi3k_support", "hi3k_support"), ("hi3k_query", "hi3k_query"),
    ("hi3k_heldout", "hi3k_heldout"),
    ("lostyle_support", "lostyle_support"), ("lostyle_query", "lostyle_query"),
    ("lostyle_heldout", "lostyle_heldout"),
]
out = Path("data/movehead_cache/exclusion_masks_v2")
out.mkdir(exist_ok=True)
bad_names, cache = set(), {}
total = dropped = 0
per_split = {}
for pdir, ndir in PAIRS:
    st = per_split.setdefault(ndir, [0, 0])
    for f in sorted(glob.glob(f"data/positions/{pdir}/positions_*.parquet")):
        stem = Path(f).stem
        npz = f"data/movehead_cache/{ndir}/{ndir}__{stem}.npz"
        if not Path(npz).exists():
            continue
        players = pd.read_parquet(f, columns=["player"]).player
        n_npz = len(np.load(npz, mmap_mode="r")["target"])
        assert len(players) == n_npz, f"row mismatch {f}: {len(players)} vs {n_npz}"
        for n in players.unique():
            if n not in cache:
                cache[n] = bad(n)
                if cache[n]:
                    bad_names.add(n)
        keep = (~players.map(cache)).values.astype(bool)
        np.save(out / f"{ndir}__{stem}.npy", keep)
        total += len(keep); dropped += int((~keep).sum())
        st[0] += len(keep); st[1] += int((~keep).sum())
    print(f"{ndir}: {st[0]:,} rows, {100*st[1]/max(st[0],1):.2f}% excluded", flush=True)
sha = hashlib.sha1("\n".join(sorted(bad_names)).encode()).hexdigest()[:12]
print(f"masks for {total:,} rows; {dropped:,} excluded ({100*dropped/total:.2f}%); "
      f"{len(bad_names):,} excluded names; sha1 {sha}")
json.dump({"description": "rebuttal v2 strict KEEP masks: BOT | TOS | closed/disabled | missing",
           "users_snapshot": sys.argv[1], "rows": total, "excluded": dropped,
           "n_bad_names": len(bad_names), "sha1": sha,
           "per_split": {k: {"rows": a, "excluded": b} for k, (a, b) in per_split.items()}},
          open(out / "_meta.json", "w"), indent=1)
json.dump(sorted(bad_names), open(out / "_excluded_names.json", "w"))
