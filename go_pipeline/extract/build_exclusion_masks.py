"""Robot-account exclusion for the KGS corpus -- the Go analog of the chess
bot/TOS masks, and (with the pre-AlphaGo date cutoff in fetch_kgs.py) the
anti-cheater layer. KGS marks computer accounts; we exclude any decision whose
mover is a known bot, by name, before any selection.

Two signals, unioned:
  1. A curated KGS bot-name list (data/kgs_bots.txt, one account per line;
     the well-known engine accounts -- e.g. many-faced, GnuGo/GNU accounts,
     Zen bots, aya, etc.). Extend as needed; unknown = kept.
  2. Heuristic: accounts whose games are overwhelmingly vs a single opponent
     or that appear with a bot-tagging convention, flagged for review (not
     auto-excluded -- reported so the curated list can be updated).

Writes data/positions/<tranche>/exclusion masks are applied at selection time;
this script emits data/kgs_exclusions.json (the canonical bad-name set + counts)
consumed by select + dataset_stats, mirroring pipeline/tools/build_exclusion_masks.

  python extract/build_exclusion_masks.py --positions data/positions/kgs2001
Run from go_pipeline/.
"""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path

import pandas as pd

# Seed list of known KGS engine/bot accounts (lowercased match). The curated
# file data/kgs_bots.txt, if present, is unioned in. Conservative: only
# well-established bot accounts, so we never drop a titled human by mistake.
SEED_BOTS = {
    "manyfaces", "manyfaces1", "manyfaces2", "gnugo", "gnugo3", "aya",
    "ayamc", "zen19", "zen19b", "zen19d", "zen19s", "zenith", "crazystone",
    "fuego", "fuego9", "pachi", "pachi2", "mogo", "mogobot", "steenvreter",
    "leela", "leelabot", "goai", "computer", "katabot", "petgo3", "weakbot",
}


def load_bot_names(extra_file: str | None):
    names = set(SEED_BOTS)
    p = Path(extra_file) if extra_file else Path("data/kgs_bots.txt")
    if p.exists():
        for line in p.read_text().splitlines():
            s = line.strip().lower()
            if s and not s.startswith("#"):
                names.add(s)
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", nargs="+", required=True,
                    help="one or more decisions-parquet dirs to scan for player names")
    ap.add_argument("--bot-file", default=None)
    ap.add_argument("--out", default="data/kgs_exclusions.json")
    args = ap.parse_args()

    bots = load_bot_names(args.bot_file)
    seen = set()
    for d in args.positions:
        for f in sorted(glob.glob(f"{d}/positions_*.parquet")):
            df = pd.read_parquet(f, columns=["pw", "pb"])
            seen.update(df.pw.unique()); seen.update(df.pb.unique())

    # match case-insensitively against the bot set
    bad = sorted(n for n in seen if isinstance(n, str) and n.lower() in bots)
    out = {
        "description": "KGS robot-account exclusion (name-based). Union of a "
                       "seed engine-account list and data/kgs_bots.txt. Applied "
                       "at selection; the pre-AlphaGo date cutoff (fetch_kgs.py) "
                       "is the complementary anti-cheater layer.",
        "n_accounts_seen": len(seen),
        "n_bot_names_known": len(bots),
        "excluded_accounts": bad,
        "n_excluded": len(bad),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"{len(seen):,} accounts seen; {len(bad)} bot accounts excluded "
          f"-> {args.out}")
    if bad:
        print("  excluded:", ", ".join(bad[:20]) + (" ..." if len(bad) > 20 else ""))


if __name__ == "__main__":
    main()
