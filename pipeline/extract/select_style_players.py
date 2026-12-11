"""Select players + build position shards for the V2-E7 style-token retrain.

Two streaming passes over data/positions/style_raw/<month>.parquet (RAM-safe for
~100M raw rows):
  pass 1: per-player decision counts (reads only the player column)
  pass 2: months in chronological order; for selected players, take rows in
          encounter order up to --cap each (per-ply-band quota so openings
          don't crowd out endgames). Encounter order == temporal order, so the
          support/query split (first 85% / last 15%) is a temporal split.

Writes 5k-row parquet shards into three dirs (featurized npz inherit the split):
  data/positions/style_support/  data/positions/style_query/  data/positions/style_heldout/
plus data/positions/style_players.json: {player: {id, n, split}}.
id 0 is reserved = generic/unknown; held-out players get negative ids.

Usage: .venv/bin/python extract/select_style_players.py [--min-decisions 600]
       [--cap 1500] [--heldout-frac 0.10] [--query-frac 0.15]
"""
from __future__ import annotations
import argparse, glob, json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["fen", "target_move", "elo_self", "elo_oppo", "ply", "board_history", "player", "time_class"]


def ply_band(p):  # phase proxy at selection time (featurizer computes true phase later)
    return 0 if p < 16 else (1 if p <= 60 else 2)


def run(args):
    files = sorted(glob.glob("data/positions/style_raw/*/part-*.parquet"))  # month dir, then part: chronological
    assert files, "no style_raw months found - run extract_style_players.py first"

    # ---- pass 1: counts ----
    counts = Counter()
    for f in files:
        counts.update(pd.read_parquet(f, columns=["player"]).player.value_counts().to_dict())
    eligible = sorted(p for p, n in counts.items() if n >= args.min_decisions)
    print(f"players total={len(counts):,} eligible(>= {args.min_decisions})={len(eligible):,}")

    rng = np.random.RandomState(7)
    shuffled = eligible.copy(); rng.shuffle(shuffled)
    n_hold = max(30, int(len(shuffled) * args.heldout_frac))
    heldout = set(shuffled[:n_hold])
    train = sorted(set(shuffled[n_hold:]))
    pid = {p: i + 1 for i, p in enumerate(train)}
    pid.update({p: -(i + 1) for i, p in enumerate(sorted(heldout))})
    sel = set(pid)

    # ---- pass 2: chronological take with per-band quotas ----
    quota = args.cap // 3
    taken = defaultdict(lambda: [0, 0, 0])
    per_player_rows = defaultdict(list)  # player -> list of row dicts in temporal order
    for f in files:  # sorted == chronological
        df = pd.read_parquet(f, columns=COLS)
        df = df[df.player.isin(sel)]
        df["band"] = df.ply.map(ply_band)
        for row in df.itertuples(index=False):
            t = taken[row.player]
            b = row.band
            if t[b] >= quota:
                # backfill: allow overflow into unused quota once other bands are exhausted
                if sum(t) >= args.cap:
                    continue
                if t[b] >= quota * 2:  # don't let one band eat everything
                    continue
            t[b] += 1
            per_player_rows[row.player].append(row)
        del df
        print(f"scanned {Path(f).stem}: players_with_rows={len(per_player_rows):,}", flush=True)

    # ---- split + shard ----
    def rows_to_df(rows):
        d = pd.DataFrame(rows)
        d = d[COLS + ["band"]] if "band" in d.columns else d[COLS]
        return d

    sup, qry, hld = [], [], []
    rating = {}  # mean elo_self of taken rows (for the disentanglement probe)
    for p, rows in per_player_rows.items():
        d = rows_to_df(rows).drop(columns=["band"], errors="ignore")
        rating[p] = float(d.elo_self.mean())
        d["player_id"] = pid[p]
        if p in heldout:
            hld.append(d)
        else:
            k = int(len(d) * (1 - args.query_frac))
            sup.append(d.iloc[:k]); qry.append(d.iloc[k:])

    def write(parts, name):
        if not parts:
            return 0
        out = Path(f"data/positions/{name}"); out.mkdir(parents=True, exist_ok=True)
        d = pd.concat(parts, ignore_index=True)
        d = d.sample(frac=1.0, random_state=11).reset_index(drop=True)  # mix players within shards
        for i in range(0, len(d), 5000):
            d.iloc[i:i + 5000].to_parquet(out / f"positions_{i//5000:04d}.parquet", index=False)
        print(f"{name}: {len(d):,} rows, {(len(d)+4999)//5000} shards", flush=True)
        return len(d)

    ns = write(sup, "style_support"); nq = write(qry, "style_query"); nh = write(hld, "style_heldout")
    manifest = {
        "config": vars(args), "n_train_players": len(train), "n_heldout_players": len(heldout),
        "rows": {"support": ns, "query": nq, "heldout": nh},
        "players": {p: {"id": pid[p], "n": int(counts[p]), "rating": rating.get(p),
                        "split": "heldout" if p in heldout else "train"} for p in pid},
    }
    json.dump(manifest, open("data/positions/style_players.json", "w"), indent=1)
    print(f"wrote style_players.json  (train={len(train)} heldout={len(heldout)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-decisions", type=int, default=600, dest="min_decisions")
    ap.add_argument("--cap", type=int, default=1500)
    ap.add_argument("--heldout-frac", type=float, default=0.10, dest="heldout_frac")
    ap.add_argument("--query-frac", type=float, default=0.15, dest="query_frac")
    run(ap.parse_args())
