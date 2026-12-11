"""Tranche selection + temporal splits for the Go experiment. Mirrors the chess
pipeline's selection philosophy (seed-deterministic, per-player temporal splits,
held-out players, per-player caps) adapted to KGS rank bands.

Bands, by the mover's rank AT THAT GAME (a decision property, not an account
property -- a player who climbs 5d->7d contributes to different bands over time):
  claim        7d+   (rank >= 37)   -- the paper's mechanism should bite here
  mid          5d-6d (rank 35-36)   -- bridges the gradient
  preservation 1d-4d (rank 31-34)   -- "don't harm weaker dan play"
Kyu decisions (rank <= 30) are dropped from the focused experiment (thin in
even games; true kyu preservation is a handicap-game extension).

Splits (per mover account, chronological):
  - 10% of accounts held out entirely (stable hash: crc32(name) % 10 == 0)
  - of the rest, each account's first 85% of decisions -> train, last 15% -> eval
  - per-account cap CAP applies to train only (bounds prolific accounts)
  - style-eligible accounts: >= MIN_GAMES_STYLE distinct games (for embeddings)

Writes data/positions/select/{claim,mid,preservation}_{train,eval,heldout}/
and data/positions/go_manifest.json.

  python extract/select_players.py --positions data/positions/kgs2001 [data/positions/kgs2005 ...]
Run from go_pipeline/.
"""
from __future__ import annotations
import argparse, glob, json, zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = {"claim": (37, 99), "mid": (35, 36), "preservation": (31, 34)}
CAP = 4000              # per-account train-decision cap
MIN_GAMES_STYLE = 30    # distinct games for an account to get a style embedding
HELDOUT_MOD = 10        # crc32(name) % 10 == 0 -> held out
QUERY_FRAC = 0.15       # last 15% of an account's decisions -> eval


def band_of(rank):
    for name, (lo, hi) in BANDS.items():
        if lo <= rank <= hi:
            return name
    return None


def held_out(name: str) -> bool:
    return zlib.crc32(name.encode()) % HELDOUT_MOD == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", nargs="+", required=True)
    ap.add_argument("--exclusions", default="data/kgs_exclusions.json")
    ap.add_argument("--out", default="data/positions/select")
    args = ap.parse_args()

    bad = set()
    ep = Path(args.exclusions)
    if ep.exists():
        bad = {n.lower() for n in json.load(open(ep)).get("excluded_accounts", [])}

    frames = []
    for d in args.positions:
        for f in sorted(glob.glob(f"{d}/positions_*.parquet")):
            frames.append(pd.read_parquet(f))
    df = pd.concat(frames, ignore_index=True)
    n_raw = len(df)

    # mover account + band; drop bots, non-dan bands, unnamed
    df["mover"] = np.where(df.color == "w", df.pw, df.pb)
    df = df[df.mover.notna() & ~df.mover.str.lower().isin(bad)]
    df["band"] = df["rank"].map(band_of)
    df = df[df.band.notna()].reset_index(drop=True)
    # chronological key: (date, game_id, ply). date is 'YYYY-MM-DD' string, sorts lexically.
    df = df.sort_values(["mover", "date", "game_id", "ply"], kind="stable").reset_index(drop=True)

    out = Path(args.out)
    counts = defaultdict(lambda: defaultdict(int))
    players = defaultdict(lambda: {"train": set(), "heldout": set()})
    style_eligible = set()

    # accumulate rows per (band, split) then write
    bucket = defaultdict(list)
    for mover, g in df.groupby("mover", sort=False):
        ho = held_out(mover)
        n_games = g.game_id.nunique()
        if not ho and n_games >= MIN_GAMES_STYLE:
            style_eligible.add(mover)
        # per-account temporal split across ALL their decisions, then re-bucket by band
        n = len(g)
        cut = int(n * (1 - QUERY_FRAC))
        g = g.assign(_split=(["train"] * cut + ["eval"] * (n - cut)) if not ho else ["heldout"] * n)
        # cap train decisions per account (keep earliest)
        if not ho:
            tr_idx = g.index[g._split == "train"]
            if len(tr_idx) > CAP:
                drop = tr_idx[CAP:]
                g = g.drop(drop)
        for band, gb in g.groupby("band", sort=False):
            for split, gs in gb.groupby("_split", sort=False):
                bucket[(band, split)].append(gs)
                counts[band][split] += len(gs)
                players[band]["heldout" if split == "heldout" else "train"].add(mover)

    keepcols = ["game_id", "ply", "color", "move", "rank", "oppo_rank", "komi",
                "tm", "ot", "date", "mover", "band"]
    for (band, split), parts in bucket.items():
        d = pd.concat(parts, ignore_index=True)[keepcols]
        dd = out / f"{band}_{split}"; dd.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(d), 500_000):
            d.iloc[i:i + 500_000].to_parquet(dd / f"positions_{i // 500_000:04d}.parquet", index=False)

    manifest = {
        "date_range": [df.date.min(), df.date.max()],
        "bands": {b: dict(counts[b]) for b in BANDS},
        "players": {b: {"train": len(players[b]["train"]),
                        "heldout": len(players[b]["heldout"])} for b in BANDS},
        "style_eligible_accounts": len(style_eligible),
        "params": {"CAP": CAP, "MIN_GAMES_STYLE": MIN_GAMES_STYLE,
                   "HELDOUT_MOD": HELDOUT_MOD, "QUERY_FRAC": QUERY_FRAC},
        "n_raw_decisions": n_raw, "n_selected_decisions": int(sum(
            counts[b][s] for b in counts for s in counts[b])),
    }
    json.dump(manifest, open("data/positions/go_manifest.json", "w"), indent=1)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
