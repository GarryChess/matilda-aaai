"""Materialize NAME-based exclusion masks per featurized shard. The npz shards
carry player_id, but (a) heldout ids are negative and collide with train ids
under abs(), and (b) base_extra rows carry player_id=-1 -- so pid-based
filtering both over- and under-excludes. Names are unambiguous, and every npz
shard has a row-identical parquet with the player column.

Writes data/movehead_cache/exclusion_masks/<npz-stem>.npy (bool KEEP mask per
shard). The loaders consume these; tools/verify_filters.py F5 tests them.

  .venv/bin/python tools/build_exclusion_masks.py
"""
from __future__ import annotations
import glob, json
from pathlib import Path

import numpy as np
import pandas as pd

PAIRS = [  # (parquet dir, npz dir) -- same mapping as run_all stage 3
    ("style_support_tc", "style_support"), ("style_query_tc", "style_query"),
    ("style_heldout_tc", "style_heldout"), ("base_extra", "base_extra"),
    ("hi2800_support", "hi2800_support"), ("hi2800_query", "hi2800_query"),
    ("hi2800_heldout", "hi2800_heldout"),
    ("hi3k_support", "hi3k_support"), ("hi3k_query", "hi3k_query"),
    ("hi3k_heldout", "hi3k_heldout"),
    ("lostyle_support", "lostyle_support"), ("lostyle_query", "lostyle_query"),
    ("lostyle_heldout", "lostyle_heldout"),
]

titles = json.load(open("data/movehead_cache/lichess_titles.json"))
bad = frozenset(n for n, t in titles.items() if t.get("title") == "BOT" or t.get("tos"))
out = Path("data/movehead_cache/exclusion_masks")
out.mkdir(exist_ok=True)

total = dropped = 0
for pdir, ndir in PAIRS:
    for f in sorted(glob.glob(f"data/positions/{pdir}/positions_*.parquet")):
        stem = Path(f).stem
        npz = f"data/movehead_cache/{ndir}/{ndir}__{stem}.npz"
        if not Path(npz).exists():
            continue
        players = pd.read_parquet(f, columns=["player"]).player
        n_npz = len(np.load(npz)["target"])
        assert len(players) == n_npz, f"row mismatch {f}: {len(players)} vs {n_npz}"
        keep = (~players.isin(bad)).values
        np.save(out / f"{ndir}__{stem}.npy", keep)
        total += len(keep); dropped += int((~keep).sum())
print(f"masks for {total:,} rows; {dropped:,} excluded ({100*dropped/total:.2f}%)")
# stamp for provenance checks
json.dump({"description": "per-shard KEEP masks (name-based BOT/TOS exclusion); canonical "
                          "filter consumed by the loaders (pid-based filtering was retired: "
                          "heldout-id collisions + pid-less base_extra rows)",
           "rows": total, "excluded": dropped, "n_bad_names": len(bad)},
          open(out / "_meta.json", "w"), indent=1)
