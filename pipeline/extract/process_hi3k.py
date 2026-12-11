"""Process the hi3k tranche (mover >= 3000, cap 6000/player/month, 24 months) into
splits for base_3k, mirroring process_hi2800.py:

- Dedupe by exact (player, fen, target_move) against ALL existing splits
  (style_*_tc AND hi2800_*) so no eval row ever enters training.
- Player policy: pids chain style_players_tc.json -> hi2800_manifest.json -> new;
  style-heldout players stay heldout (rows -> hi3k_heldout, never train).
- Temporal 85/15 per player -> hi3k_support / hi3k_query (+ hi3k_heldout).

  .venv/bin/python extract/process_hi3k.py
"""
from __future__ import annotations
import glob, json
from collections import defaultdict
from pathlib import Path

import pandas as pd

COLS = ["fen", "target_move", "elo_self", "elo_oppo", "ply", "board_history",
        "player", "time_class", "tc_base", "tc_inc", "clk_self"]
QUERY_FRAC = 0.15
DEDUPE_DIRS = ("style_support_tc", "style_query_tc", "style_heldout_tc",
               "hi2800_support", "hi2800_query", "hi2800_heldout")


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
    hi = json.load(open("data/positions/hi2800_manifest.json"))
    pid.update(hi["pid_new"])
    next_pid = hi["max_pid"]

    files = sorted(glob.glob("data/positions/hi3k_raw/*/part-*.parquet"))
    per_player = defaultdict(list)
    for f in files:  # chronological
        df = pd.read_parquet(f, columns=COLS)
        for p, g in df.groupby("player", sort=False):
            per_player[p].append(g)
    players = sorted(per_player)
    print(f"tranche: {sum(sum(len(g) for g in v) for v in per_player.values()):,} rows, {len(players):,} players")

    dedupe = existing_keys(set(players))
    print(f"dedupe keys from existing splits: {len(dedupe):,}")

    sup, qry, hld = [], [], []
    support_counts = {}
    for p in players:
        d = pd.concat(per_player[p], ignore_index=True)
        key = d.player + "\x00" + d.fen + "\x00" + d.target_move
        d = d[~key.isin(dedupe)]
        if len(d) < 100:
            continue
        if p not in pid:
            next_pid += 1
            pid[p] = next_pid
        d = d.copy(); d["player_id"] = pid[p] if p not in heldout else -abs(pid[p])
        if p in heldout:
            hld.append(d)
        else:
            k = int(len(d) * (1 - QUERY_FRAC))
            sup.append(d.iloc[:k]); qry.append(d.iloc[k:])
            support_counts[p] = int(k)

    def write(parts, name):
        if not parts:
            return 0
        out = Path(f"data/positions/{name}"); out.mkdir(parents=True, exist_ok=True)
        d = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=17).reset_index(drop=True)
        for i in range(0, len(d), 5000):
            d.iloc[i:i+5000].to_parquet(out / f"positions_{i//5000:04d}.parquet", index=False)
        print(f"{name}: {len(d):,} rows, {(len(d)+4999)//5000} shards", flush=True)
        return len(d)

    ns, nq, nh = write(sup, "hi3k_support"), write(qry, "hi3k_query"), write(hld, "hi3k_heldout")
    json.dump({"rows": {"support": ns, "query": nq, "heldout": nh},
               "n_players": len(support_counts), "max_pid": next_pid,
               "support_counts": support_counts,
               "pid_new": {p: pid[p] for p in players if p in pid and pid[p] > hi["max_pid"]}},
              open("data/positions/hi3k_manifest.json", "w"), indent=1)
    print(f"done: max_pid={next_pid} (was {hi['max_pid']}); support-count quantiles:",
          pd.Series(list(support_counts.values())).quantile([.1, .5, .9, .99]).to_dict())


if __name__ == "__main__":
    run()
