"""Select low-Elo style players from lostyle_raw (hash-sampled, mover 1000-2500)
and build splits for the identity-vs-Elo experiment, mirroring process_hi2800/hi3k:

- Keep players with >= --min-rows total decisions (default 300; low-Elo players
  have less depth than the 2500+ pool's 600 threshold).
- pid continuity chains style_players_tc.json -> hi2800_manifest.json ->
  hi3k_manifest.json -> new pids; style-heldout players stay heldout.
- 10% of NEW players held out entirely (stable: crc32(name) % 10 == 0).
- Dedupe (player, fen, target_move) vs all existing splits (boundary players can
  straddle the 2500 line); temporal 85/15 -> lostyle_support / lostyle_query.
- Manifest records per-player median Elo + band for the identity-vs-Elo figure.

  .venv/bin/python extract/select_lostyle_players.py
"""
from __future__ import annotations
import glob, json, zlib
from collections import defaultdict
from pathlib import Path

import pandas as pd

COLS = ["fen", "target_move", "elo_self", "elo_oppo", "ply", "board_history",
        "player", "time_class", "tc_base", "tc_inc", "clk_self"]
QUERY_FRAC = 0.15
MIN_ROWS = 300
BANDS = [1000, 1250, 1500, 1750, 2000, 2250, 2500]
DEDUPE_DIRS = ("style_support_tc", "style_query_tc", "style_heldout_tc",
               "hi2800_support", "hi2800_query", "hi2800_heldout",
               "hi3k_support", "hi3k_query", "hi3k_heldout")


def existing_keys(players_needed):
    keys = set()
    for name in DEDUPE_DIRS:
        for f in sorted(glob.glob(f"data/positions/{name}/positions_*.parquet")):
            df = pd.read_parquet(f, columns=["player", "fen", "target_move"])
            df = df[df.player.isin(players_needed)]
            keys.update(df.player + "\x00" + df.fen + "\x00" + df.target_move)
    return keys


def run():
    manifest = json.load(open("data/positions/style_players_tc.json"))
    pid = {p: v["id"] for p, v in manifest["players"].items()}
    heldout = {p for p, v in manifest["players"].items() if v["split"] == "heldout"}
    next_pid = manifest.get("max_pid", max(v for v in pid.values() if v > 0))
    for mf in ("hi2800_manifest.json", "hi3k_manifest.json"):
        m = json.load(open(f"data/positions/{mf}"))
        pid.update(m["pid_new"])
        next_pid = m["max_pid"]

    files = sorted(glob.glob("data/positions/lostyle_raw/*/part-*.parquet"))
    per_player = defaultdict(list)
    for f in files:  # chronological
        df = pd.read_parquet(f, columns=COLS)
        for p, g in df.groupby("player", sort=False):
            per_player[p].append(g)
    counts = {p: sum(len(g) for g in v) for p, v in per_player.items()}
    players = sorted(p for p, n in counts.items() if n >= MIN_ROWS)
    print(f"tranche: {sum(counts.values()):,} rows, {len(counts):,} players; "
          f"{len(players):,} with >= {MIN_ROWS}")

    dedupe = existing_keys(set(players))
    print(f"dedupe keys from existing splits: {len(dedupe):,}")

    sup, qry, hld = [], [], []
    meta = {}
    for p in players:
        d = pd.concat(per_player[p], ignore_index=True)
        key = d.player + "\x00" + d.fen + "\x00" + d.target_move
        d = d[~key.isin(dedupe)]
        if len(d) < MIN_ROWS:
            continue
        # salt the holdout hash: extraction already selected crc32(name) % 500 == 0,
        # so an unsalted % 10 test would hold out EVERY sampled player
        is_held = p in heldout or (p not in pid and zlib.crc32((p + "\x00holdout").encode()) % 10 == 0)
        if p not in pid:
            next_pid += 1
            pid[p] = next_pid
        med = float(d.elo_self.median())
        band = next((f"{lo}-{hi}" for lo, hi in zip(BANDS, BANDS[1:]) if lo <= med < hi), "other")
        meta[p] = {"id": pid[p], "elo": med, "band": band,
                   "split": "heldout" if is_held else "train", "rows": int(len(d))}
        d = d.copy(); d["player_id"] = -abs(pid[p]) if is_held else pid[p]
        if is_held:
            hld.append(d)
        else:
            k = int(len(d) * (1 - QUERY_FRAC))
            sup.append(d.iloc[:k]); qry.append(d.iloc[k:])

    def write(parts, name):
        if not parts:
            return 0
        out = Path(f"data/positions/{name}"); out.mkdir(parents=True, exist_ok=True)
        d = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=19).reset_index(drop=True)
        for i in range(0, len(d), 5000):
            d.iloc[i:i+5000].to_parquet(out / f"positions_{i//5000:04d}.parquet", index=False)
        print(f"{name}: {len(d):,} rows, {(len(d)+4999)//5000} shards", flush=True)
        return len(d)

    ns, nq, nh = write(sup, "lostyle_support"), write(qry, "lostyle_query"), write(hld, "lostyle_heldout")
    bands = pd.Series([m["band"] for m in meta.values() if m["split"] == "train"]).value_counts().sort_index()
    json.dump({"rows": {"support": ns, "query": nq, "heldout": nh},
               "n_players": len(meta), "max_pid": next_pid, "players": meta},
              open("data/positions/lostyle_manifest.json", "w"), indent=1)
    print(f"done: max_pid={next_pid}; train players per band:\n{bands}")


if __name__ == "__main__":
    run()
