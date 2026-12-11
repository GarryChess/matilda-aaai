"""Replication (rp_) step 2: build the prospective evaluation set from the June-November 2026
extraction, with the main benchmark's two selection regimes, then shard it for featurization.

Inputs : data/positions/rp_raw/<month>/part-*.parquet   (rp_extract.sbatch; both players >= 2500,
                                                         cap 3000 rows/player/month)
         training splits data/positions/{style_support_tc,base_extra,hi2800_support,hi3k_support}
         (player names and (player, fen, move) keys of every row any model trained on)
Outputs: data/positions/<split>/positions_NNNN.parquet  (5,000 rows each, chronological)
         data/positions/<split>_manifest.json             (selection counts, players, seen flags,
                                                          months, "partial" when fewer than six)
Env: RP_SPLIT=rp_query (default; all six months) | rp_early with RP_MONTHS=2026-07,2026-09.

Selection mirrors the benchmark the paper's main table uses (style_query + hi2800_query):
  style regime  = extract_style_players.py's cap of 250 rows/player/month, emulated by keeping a
                  player's first 250 rows of each month in file order; players with >= 300
                  decisions in the window (the main window's 600 per 12 months, i.e. 50 per month); per
                  player at most 125 rows per month with select_style_players_tc.py's ply-band quota
                  logic (the main window's 1,500 per 12 months).
  GM regime     = every row whose mover is >= 2800 (cap 3000/player/month at extraction); players
                  with >= 100 such rows (process_hi2800.py's floor).
Both regimes keep ALL selected rows (the main benchmark kept the latest 15% of each, then trained
on the rest; nothing trains here, and keeping every row changes both regimes' weights by the same
factor). Rows whose (player, fen, move) occurs in any training split are dropped (process_hi2800.py's
dedupe). `seen` = the player has rows in a training split; the unseen subset is the strictly
prospective test. Feeds numbers.json section `replication`.

  ../env/venv/bin/python rebuttal/replication/rp_select.py      (from code/ on the cluster)
"""
from __future__ import annotations

import glob, json, os
from collections import defaultdict
from pathlib import Path

import numpy as np, pandas as pd

RAW = "data/positions/rp_raw"
SPLIT = os.environ.get("RP_SPLIT", "rp_query")  # rp_query = all six months (paper); rp_early = early read
MONTHS = os.environ.get("RP_MONTHS", "2026-06,2026-07,2026-08,2026-09,2026-10,2026-11").split(",")
OUT = Path(f"data/positions/{SPLIT}")
TRAIN = ["style_support_tc", "base_extra", "hi2800_support", "hi3k_support"]
STYLE_MONTH_CAP = 250
# the main window asked 600 decisions and allowed 1,500 rows per player over 12 months: scale both
# with the number of months used (300 / 750 for six months)
STYLE_MIN, STYLE_CAP = 50 * len(MONTHS), 125 * len(MONTHS)
GM_ELO, GM_MIN = 2800, 100
COLS = ["fen", "target_move", "elo_self", "elo_oppo", "ply", "board_history", "player",
        "time_class", "tc_base", "tc_inc", "clk_self", "game_id"]


def key_hash(df):
    return pd.util.hash_pandas_object(df.player + "\x00" + df.fen + "\x00" + df.target_move, index=False).values


def ply_band(p):
    return np.where(p < 16, 0, np.where(p <= 60, 1, 2))


def main():
    months = sorted(MONTHS)
    assert all(Path(f"{RAW}/{m}/_DONE").exists() for m in months), months
    files = sorted(f for m in months for f in glob.glob(f"{RAW}/{m}/part-*.parquet"))
    # ---- training names and keys
    train_names, train_keys = set(), []
    for d in TRAIN:
        for f in sorted(glob.glob(f"data/positions/{d}/positions_*.parquet")):
            t = pd.read_parquet(f, columns=["player", "fen", "target_move"])
            train_names.update(t.player.unique())
            train_keys.append(key_hash(t))
    train_keys = np.unique(np.concatenate(train_keys))
    print(f"training: {len(train_names):,} players, {len(train_keys):,} keys", flush=True)
    # ---- pass 1: light columns, pick rows
    idx = []
    for fi, f in enumerate(files):
        t = pd.read_parquet(f, columns=["player", "elo_self", "ply"])
        t["fi"], t["ri"], t["month"] = fi, np.arange(len(t)), Path(f).parent.name
        idx.append(t)
    L = pd.concat(idx, ignore_index=True)  # chronological: month dirs, then parts, then row order
    print(f"raw rows {len(L):,} players {L.player.nunique():,}", flush=True)
    L["k_month"] = L.groupby(["player", "month"]).cumcount()
    style_pool = L[L.k_month < STYLE_MONTH_CAP]
    n_style = style_pool.player.value_counts()
    elig = set(n_style.index[n_style >= STYLE_MIN])
    sp = style_pool[style_pool.player.isin(elig)]
    taken = defaultdict(lambda: [0, 0, 0]); keep_style = np.zeros(len(L), bool)
    quota = STYLE_CAP // 3
    for i, p, b in zip(sp.index.values, sp.player.values, ply_band(sp.ply.values)):
        t = taken[p]
        if t[b] >= quota and (sum(t) >= STYLE_CAP or t[b] >= quota * 2):
            continue
        t[b] += 1; keep_style[i] = True
    gm = (L.elo_self >= GM_ELO).values
    sel = L[keep_style | gm].copy()
    sel["in_style"], sel["in_gm"] = keep_style[sel.index], gm[sel.index]
    # ---- pass 2: full rows, dedupe vs training, GM floor
    parts = []
    for fi, g in sel.groupby("fi", sort=True):
        t = pd.read_parquet(files[fi], columns=COLS).iloc[g.ri.values].reset_index(drop=True)
        for c in ("month", "in_style", "in_gm"):
            t[c] = g[c].values
        parts.append(t)
    R = pd.concat(parts, ignore_index=True)
    dup = np.isin(key_hash(R), train_keys)
    R = R[~dup].reset_index(drop=True)
    gm_n = R[R.in_gm].player.value_counts()
    gm_ok = set(gm_n.index[gm_n >= GM_MIN])
    R = R[R.in_style | (R.in_gm & R.player.isin(gm_ok))].reset_index(drop=True)
    R["seen"] = R.player.isin(train_names)
    pids = {p: i + 1 for i, p in enumerate(sorted(R.player.unique()))}
    R["player_id"] = R.player.map(pids).astype(np.int32)
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("positions_*.parquet"):
        old.unlink()
    for s in range(0, len(R), 5000):
        R.iloc[s:s + 5000].to_parquet(OUT / f"positions_{s // 5000:04d}.parquet", index=False)
    blitz = (R.tc_base + 40 * R.tc_inc) < 480
    man = {"split": SPLIT, "partial": len(months) < 6, "months": months, "raw_rows": int(len(L)), "dropped_training_key_dupes": int(dup.sum()),
           "rows": int(len(R)), "shards": (len(R) + 4999) // 5000, "players": len(pids),
           "players_seen": int(R.drop_duplicates("player").seen.sum()),
           "rows_blitz": int(blitz.sum()), "rows_style_regime": int(R.in_style.sum()), "rows_gm_regime": int(R.in_gm.sum()),
           "rows_by_band": {b: int(((R.elo_self >= lo) & (R.elo_self < hi)).sum())
                            for b, lo, hi in (("2500-2800", 2500, 2800), ("2800+", 2800, 9999), ("3000+", 3000, 9999))},
           "rules": {"style_month_cap": STYLE_MONTH_CAP, "style_min_decisions": STYLE_MIN, "style_cap": STYLE_CAP,
                     "gm_elo": GM_ELO, "gm_min_rows": GM_MIN},
           "pid": pids}
    json.dump(man, open(f"data/positions/{SPLIT}_manifest.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in man.items() if k != "pid"}, indent=1))


if __name__ == "__main__":
    main()
