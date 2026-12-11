"""Player-aware subsample of the annotatable bands, so a fixed annotation budget
covers all three jobs at once: base re-ranker training, tight per-band eval CIs,
and PERSONALIZATION (each style-eligible player keeps enough decisions to fit a
32-d embedding).

Why player-aware and not a flat cap: a random/first-N cap can thin a player
below the density personalization needs, and can concentrate the eval CI on a
few prolific accounts. Instead:
  train: cap each player at --per-player-train decisions, taken spread across as
         many of the player's games as possible (diversity for the re-ranker +
         density for that player's embedding). ALL players included (non-style
         players add position diversity; style-eligible ones are guaranteed
         their full cap).
  eval:  sample --eval-target per band, capped at --per-player-eval per account
         so no single player dominates the bootstrap CI.

Deterministic (seed-fixed game shuffles). Writes select_ann/{band}_{split}/ --
the exact set to featurize + annotate -- and subsample_manifest.json.

  python extract/subsample.py --bands claim mid --per-player-train 150 \
      --eval-target 40000 --per-player-eval 120
Run from go_pipeline/.
"""
from __future__ import annotations
import argparse, glob, json, zlib
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 0


def _game_shuffled(gids, salt):
    """deterministic order of a player's games (stable across runs/machines)."""
    return sorted(gids, key=lambda g: zlib.crc32(f"{salt}\x00{g}".encode()))


def take_train(df, cap):
    """<= cap rows per player, spread across the player's games game-by-game."""
    keep_idx = []
    for mover, g in df.groupby("mover", sort=False):
        if len(g) <= cap:
            keep_idx.extend(g.index.tolist()); continue
        order = _game_shuffled(g.game_id.unique(), mover)
        by_game = {gid: sub.index.tolist() for gid, sub in g.groupby("game_id", sort=False)}
        # round-robin across games until cap reached -> maximizes distinct games
        pointers = {gid: 0 for gid in order}
        taken = 0
        while taken < cap:
            progressed = False
            for gid in order:
                idxs = by_game[gid]
                p = pointers[gid]
                if p < len(idxs):
                    keep_idx.append(idxs[p]); pointers[gid] += 1; taken += 1; progressed = True
                    if taken >= cap:
                        break
            if not progressed:
                break
    return df.loc[keep_idx]


def take_eval(df, target, per_player_cap, rng):
    """<= per_player_cap rows per player, then sample down to `target` total."""
    capped = []
    for mover, g in df.groupby("mover", sort=False):
        if len(g) > per_player_cap:
            g = g.sample(per_player_cap, random_state=SEED)
        capped.append(g)
    out = pd.concat(capped)
    if len(out) > target:
        out = out.sample(target, random_state=SEED)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bands", nargs="+", default=["claim", "mid"])
    ap.add_argument("--per-player-train", type=int, default=150)
    ap.add_argument("--eval-target", type=int, default=40000)
    ap.add_argument("--per-player-eval", type=int, default=120)
    ap.add_argument("--select", default="data/positions/select")
    ap.add_argument("--out", default="data/positions/select_ann")
    ap.add_argument("--parts", type=int, default=1,
                    help="split the full target into N independent parts, each a "
                         "complete {train,eval} dataset. Featurize/annotate one part "
                         "at a time (e.g. --parts 2 -> two 500k halves of a 1M target).")
    args = ap.parse_args()

    rng = np.random.RandomState(SEED)
    manifest = {"params": vars(args), "bands": {}, "parts": args.parts}

    def part_of(sub):
        """deterministic per-row part assignment (stable hash of game_id+ply),
        so a decision always lands in the same part across re-runs."""
        return np.array([zlib.crc32(f"{g}\x00{p}".encode()) % args.parts
                         for g, p in zip(sub.game_id, sub.ply)])

    for band in args.bands:
        manifest["bands"][band] = {}
        for split in ("train", "eval"):
            fs = sorted(glob.glob(f"{args.select}/{band}_{split}/positions_*.parquet"))
            if not fs:
                continue
            df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
            sub = (take_train(df, args.per_player_train) if split == "train"
                   else take_eval(df, args.eval_target, args.per_player_eval, rng))
            parts = part_of(sub) if args.parts > 1 else np.zeros(len(sub), int)
            manifest["bands"][band][split] = {"total": int(len(sub)), "parts": {}}
            for k in range(args.parts):
                pk = sub[parts == k]
                suffix = f"_p{k}" if args.parts > 1 else ""
                od = Path(args.out) / f"{band}_{split}{suffix}"; od.mkdir(parents=True, exist_ok=True)
                for i in range(0, len(pk), 500_000):
                    pk.iloc[i:i + 500_000].to_parquet(od / f"positions_{i // 500_000:04d}.parquet", index=False)
                manifest["bands"][band][split]["parts"][k] = {
                    "decisions": int(len(pk)), "players": int(pk.mover.nunique()),
                    "games": int(pk.game_id.nunique())}
                print(f"{band}_{split}{suffix}: {len(pk):,} decisions, {pk.mover.nunique():,} players, "
                      f"{pk.game_id.nunique():,} games")
    tot = sum(p["decisions"] for v in manifest["bands"].values() for s in v
              for p in v[s]["parts"].values())
    manifest["total_decisions"] = tot
    json.dump(manifest, open(Path(args.out).parent / "subsample_manifest.json", "w"), indent=1)
    print(f"total target: {tot:,} decisions across {args.parts} part(s)")


if __name__ == "__main__":
    main()
