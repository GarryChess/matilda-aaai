"""TC-aware re-selection + base-training remainder emission.

Re-runs the exact selection of select_style_players.py (same seeds/caps ⇒ identical
rows and shard order) over the TC-augmented raw extraction (style_raw_tc), writing:

  data/positions/style_support_tc/  style_query_tc/  style_heldout_tc/
      -- identical rows to the non-tc dirs plus (tc_base, tc_inc); used as TC
         sidecar source for the already-featurized npz shards (verify with
         verify_tc_alignment before trusting).
  data/positions/base_extra/
      -- rows in NO eval set (ineligible players + over-cap rows of train players,
         movers only, heldout players excluded), capped per month; together with
         style_support this is the TC-base training pool.
  data/positions/style_players_tc.json  -- manifest (should match style_players.json ids)
"""
from __future__ import annotations
import argparse, glob, json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["fen", "target_move", "elo_self", "elo_oppo", "ply", "board_history",
        "player", "time_class", "tc_base", "tc_inc", "clk_self"]


def ply_band(p):
    return 0 if p < 16 else (1 if p <= 60 else 2)


def run(args):
    files = sorted(glob.glob(f"data/positions/{args.raw_name}/*/part-*.parquet"))
    assert files, "no TC raw months found"

    counts = Counter()
    for f in files:
        counts.update(pd.read_parquet(f, columns=["player"]).player.value_counts().to_dict())
    eligible = sorted(p for p, n in counts.items() if n >= args.min_decisions)
    print(f"players total={len(counts):,} eligible={len(eligible):,}")

    rng = np.random.RandomState(7)                      # SAME seed as original selection
    shuffled = eligible.copy(); rng.shuffle(shuffled)
    n_hold = max(30, int(len(shuffled) * args.heldout_frac))
    heldout = set(shuffled[:n_hold])
    train = sorted(set(shuffled[n_hold:]))
    pid = {p: i + 1 for i, p in enumerate(train)}
    pid.update({p: -(i + 1) for i, p in enumerate(sorted(heldout))})
    sel = set(pid)

    quota = args.cap // 3
    taken = defaultdict(lambda: [0, 0, 0])
    per_player_rows = defaultdict(list)
    extra_parts, extra_count = [], 0
    extra_dir = Path("data/positions/base_extra"); extra_dir.mkdir(parents=True, exist_ok=True)
    extra_shard = 0
    month_extra = Counter()

    def flush_extra(force=False):
        nonlocal extra_parts, extra_shard
        while extra_parts and (force or sum(len(x) for x in extra_parts) >= 5000):
            d = pd.concat(extra_parts, ignore_index=True)
            take, rest = d.iloc[:5000], d.iloc[5000:]
            if len(take) < 5000 and not force:
                extra_parts = [d]; return
            take.to_parquet(extra_dir / f"positions_{extra_shard:04d}.parquet", index=False)
            extra_shard += 1
            extra_parts = [rest] if len(rest) else []
            if force and not extra_parts:
                return

    for f in files:
        month = Path(f).parent.name
        df = pd.read_parquet(f, columns=COLS)
        in_sel = df.player.isin(sel)
        # --- remainder -> base_extra (never in any eval): non-selected movers ---
        rem = df[~in_sel]
        room = args.extra_per_month - month_extra[month]
        if room > 0 and len(rem):
            grab = rem.iloc[:room].copy()
            grab["player_id"] = -999  # anonymous base data
            extra_parts.append(grab); extra_count += len(grab); month_extra[month] += len(grab)
            flush_extra()
        # --- selected players: identical cap logic to the original selection ---
        dfs = df[in_sel].copy()
        dfs["band"] = dfs.ply.map(ply_band)
        overcap = []
        for row in dfs.itertuples(index=False):
            t = taken[row.player]; b = row.band
            if t[b] >= quota:
                if sum(t) >= args.cap or t[b] >= quota * 2:
                    if row.player not in heldout:   # over-cap rows of train players -> base_extra
                        overcap.append(row)
                    continue
            t[b] += 1
            per_player_rows[row.player].append(row)
        if overcap:
            room = args.extra_per_month - month_extra[month]
            if room > 0:
                d = pd.DataFrame(overcap)[COLS + ["band"]].drop(columns=["band"]).iloc[:room]
                d = d.copy(); d["player_id"] = d.player.map(pid)
                extra_parts.append(d); extra_count += len(d); month_extra[month] += len(d)
                flush_extra()
        del df
        print(f"scanned {month}/{Path(f).stem}: sel_rows={sum(len(v) for v in per_player_rows.values()):,} extra={extra_count:,}", flush=True)
    flush_extra(force=True)

    sup, qry, hld = [], [], []
    rating = {}
    for p, rows in per_player_rows.items():
        d = pd.DataFrame(rows)[COLS + ["band"]].drop(columns=["band"])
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
        d = d.sample(frac=1.0, random_state=11).reset_index(drop=True)   # SAME seed
        for i in range(0, len(d), 5000):
            d.iloc[i:i + 5000].to_parquet(out / f"positions_{i//5000:04d}.parquet", index=False)
        print(f"{name}: {len(d):,} rows, {(len(d)+4999)//5000} shards", flush=True)
        return len(d)

    ns = write(sup, "style_support_tc"); nq = write(qry, "style_query_tc"); nh = write(hld, "style_heldout_tc")
    manifest = {
        "config": vars(args), "n_train_players": len(train), "n_heldout_players": len(heldout),
        "rows": {"support": ns, "query": nq, "heldout": nh, "base_extra": extra_count},
        "players": {p: {"id": pid[p], "n": int(counts[p]), "rating": rating.get(p),
                        "split": "heldout" if p in heldout else "train"} for p in pid},
    }
    json.dump(manifest, open("data/positions/style_players_tc.json", "w"), indent=1)
    print(f"done: base_extra={extra_count:,} rows in {extra_shard} shards")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-name", default="style_raw_tc", dest="raw_name")
    ap.add_argument("--min-decisions", type=int, default=600, dest="min_decisions")
    ap.add_argument("--cap", type=int, default=1500)
    ap.add_argument("--heldout-frac", type=float, default=0.10, dest="heldout_frac")
    ap.add_argument("--query-frac", type=float, default=0.15, dest="query_frac")
    ap.add_argument("--extra-per-month", type=int, default=650_000, dest="extra_per_month")
    run(ap.parse_args())
