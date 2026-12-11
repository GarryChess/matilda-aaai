"""Build the pro annotation set: per-player temporal train/eval split over the
parsed pro decisions, bounded for the (expensive) per-candidate annotation.

Mirrors the KGS select discipline: each player's LATEST games are held out for
eval (temporal, no train/eval leakage of that player's style); earlier games,
capped per player, form train. Player identity = the mover name (romanized, from
the SGF); if the kifubara metadata parquet is present it upgrades to the robust
player UUID. Emits select dirs the existing featurize/make_tasks read + a pid map.

  python extract/select_pro.py --raw data/positions_pro/raw --out data/positions_pro/select
Outputs data/positions_pro/select/{pro_train,pro_eval}/positions_0000.parquet + pro_manifest.json
"""
from __future__ import annotations
import argparse, json, math, os
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["game_id", "ply", "color", "move", "rank", "oppo_rank", "komi", "tm", "ot",
        "date", "mover", "mover_pid", "band", "profile"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/positions_pro/raw")
    ap.add_argument("--meta", default="data/positions_pro/meta.parquet",
                    help="optional; upgrades the player key from name to UUID if present")
    ap.add_argument("--out", default="data/positions_pro/select")
    ap.add_argument("--eval-games", type=int, default=1, help="latest N games per player -> eval (fixed, for breadth)")
    ap.add_argument("--train-games", type=int, default=3, help="earlier N games per player -> train")
    ap.add_argument("--min-games", type=int, default=2, help="players with fewer games are skipped")
    ap.add_argument("--max-train-dec", type=int, default=40000, help="TOTAL train decisions budget (annotation cost)")
    ap.add_argument("--max-eval-dec", type=int, default=15000, help="TOTAL eval decisions budget")
    args = ap.parse_args()

    dec = pd.concat([pd.read_parquet(f) for f in sorted(Path(args.raw).glob("positions_*.parquet"))], ignore_index=True)
    dec["game_id"] = dec["game_id"].astype(str)
    # player key: robust UUID from metadata if available, else the mover name
    dec["mover_pid"] = dec["mover"].astype(str)
    if os.path.exists(args.meta):
        meta = pd.read_parquet(args.meta)[["id", "black_id", "white_id"]].rename(columns={"id": "game_id"})
        meta["game_id"] = meta["game_id"].astype(str)
        dec = dec.merge(meta, on="game_id", how="left")
        uuid = np.where(dec.color == "b", dec.black_id, dec.white_id)
        dec["mover_pid"] = np.where(pd.notna(uuid), uuid, dec["mover_pid"])
    dec = dec[dec.mover_pid.notna()].copy()

    # per (player, game) temporally ordered; players ordered by activity (most
    # games first) so a total-decision budget keeps the most personalization-rich
    # players and still bounds the (expensive) annotation set.
    pg = dec[["mover_pid", "game_id", "date"]].drop_duplicates().sort_values(["mover_pid", "date", "game_id"])
    dec_per_key = dec.groupby(["mover_pid", "game_id"]).size().to_dict()
    by_player = {pid: list(g.game_id) for pid, g in pg.groupby("mover_pid")}
    order = sorted(by_player, key=lambda p: -len(by_player[p]))     # most active first

    # single per-player pass (most active first): each included player contributes
    # a FIXED small quota -- eval_games latest -> eval, train_games earlier -> train
    # -- so the budget spreads over MANY players (breadth for personalization + tight
    # player-clustered CIs), not a few hyper-active pros. Every eval player has a
    # trained embedding (eval subset of train). Stop when either budget is exhausted.
    eval_keys, train_keys = set(), set()
    ev_budget, tr_budget = args.max_eval_dec, args.max_train_dec
    for pid in order:
        if ev_budget <= 0 or tr_budget <= 0:
            break
        games = by_player[pid]
        if len(games) < args.min_games:
            continue
        ev_games = games[-args.eval_games:]
        tr_games = games[:-args.eval_games][-args.train_games:]
        if not tr_games:
            continue
        for gid in tr_games:
            train_keys.add((pid, gid)); tr_budget -= dec_per_key.get((pid, gid), 0)
        for gid in ev_games:
            eval_keys.add((pid, gid)); ev_budget -= dec_per_key.get((pid, gid), 0)

    dec["key"] = list(zip(dec.mover_pid, dec.game_id))
    tr_df = dec[dec.key.isin(train_keys)].copy(); tr_df["band"] = "pro"
    ev_df = dec[dec.key.isin(eval_keys)].copy(); ev_df["band"] = "pro"

    out = Path(args.out)
    for name, df in [("pro_train", tr_df), ("pro_eval", ev_df)]:
        d = out / name; d.mkdir(parents=True, exist_ok=True)
        df[COLS].to_parquet(d / "positions_0000.parquet", index=False)

    pids = sorted(tr_df.mover_pid.unique())        # train players get a style id (0 = generic/held-out)
    pid_map = {p: i + 1 for i, p in enumerate(pids)}
    json.dump({"n_train_dec": len(tr_df), "n_eval_dec": len(ev_df),
               "n_players_train": len(pids), "n_players_eval": int(ev_df.mover_pid.nunique()),
               "pid_map": pid_map},
              open(out / "pro_manifest.json", "w"))
    print(f"pro_train: {len(tr_df):,} decisions, {tr_df.mover_pid.nunique():,} players | "
          f"pro_eval: {len(ev_df):,} decisions, {ev_df.mover_pid.nunique():,} players "
          f"(all eval players in train: {set(ev_df.mover_pid) <= set(pids)})")


if __name__ == "__main__":
    main()
