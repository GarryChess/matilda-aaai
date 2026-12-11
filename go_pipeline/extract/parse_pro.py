"""Professional SGF archives -> decisions parquet, one row per played move, for
the engine-era (post-2017) pro experiment. Same lossless per-game-move-list
layout as parse_sgf.py, but:

  - accepts professional ranks ('9p') as well as amateur ('4d'/'12k');
  - does NOT require ranks (pro DBs sometimes omit them) -- the game is kept as
    long as it is a real even 19x19 game by named players;
  - tags each decision with the mover NAME (personalization key) and a
    `profile` = proyear_<year> so the frozen human prior is conditioned on
    professional play of that era (KataGo humanSL `proyear_*` axis), not on an
    amateur dan rank;
  - filters to year >= --min-year (default 2017, the engine era) and drops
    handicap games.

  python extract/parse_pro.py --sgf-dir data/pro_sample/kifubara --out data/positions_pro/raw
Run from go_pipeline/.
"""
from __future__ import annotations
import argparse, glob, re, sys
from pathlib import Path

import pandas as pd
from sgfmill import sgf

MIN_PLY = 20
RANK_RE = re.compile(r"^(\d{1,2})\s*([kdp])", re.I)
PRO_RANK = 40                       # sentinel strength for a professional (dan-p, not a strength scale)


def rank_to_int(s: str):
    """'9p'->40 (pro), '7d'->37, '12k'->19, '1d'->31. None if unparseable."""
    if not s or "?" in s:
        return None
    m = RANK_RE.match(s.strip())
    if not m:
        return None
    n, unit = int(m.group(1)), m.group(2).lower()
    if unit == "p":
        return PRO_RANK
    return 30 + n if unit == "d" else 31 - n


def year_of(dt: str):
    m = re.search(r"(\d{4})", dt or "")
    return int(m.group(1)) if m else None


def _rp(node, key, default=None):
    try:
        return node.get(key)
    except Exception:
        return default


def _safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def parse_game(path, min_year, max_proyear, min_proyear):
    try:
        with open(path, "rb") as f:
            game = sgf.Sgf_game.from_bytes(f.read())
        if game.get_size() != 19:
            return None
        root = game.get_root()
    except Exception:
        return None
    if _safe(lambda: int(_rp(root, "HA", 0) or 0), 0) > 0:
        return None
    komi = _safe(game.get_komi)
    if komi is None:
        return None
    komi = round(komi * 2) / 2      # KataGo requires komi in multiples of 0.5;
    #                                 some pro DBs store quarter-komi (e.g. Chinese
    #                                 women's events as 3.75) which the engine rejects.
    pw = _safe(lambda: _rp(root, "PW")); pb = _safe(lambda: _rp(root, "PB"))
    if not (pw and pb):
        return None
    dt = _safe(lambda: _rp(root, "DT", ""), "")
    yr = year_of(dt)
    if yr is None or yr < min_year:
        return None
    wr_s = _safe(lambda: _rp(root, "WR", ""), ""); br_s = _safe(lambda: _rp(root, "BR", ""), "")
    wr = rank_to_int(wr_s); br = rank_to_int(br_s)
    # pro DB: default missing/unparseable rank to PRO strength (these are pro games)
    wr = PRO_RANK if wr is None else wr
    br = PRO_RANK if br is None else br
    is_pro = ("p" in (wr_s or "").lower()) and ("p" in (br_s or "").lower())
    profile = f"proyear_{max(min_proyear, min(max_proyear, yr))}"
    tm = _safe(lambda: _rp(root, "TM", None)); ot = _safe(lambda: _rp(root, "OT", ""), "")
    ev = _safe(lambda: _rp(root, "EV", ""), ""); re_ = _safe(lambda: _rp(root, "RE", ""), "")

    moves = []
    for node in _safe(lambda: game.get_main_sequence()[1:], []):
        color, mv = _safe(node.get_move, (None, None))
        if color is None:
            continue
        moves.append((color, "" if mv is None else f"{mv[0]},{mv[1]}"))
    if len(moves) < MIN_PLY:
        return None

    gid = Path(path).stem
    rank = {"w": wr, "b": br}; name = {"w": pw, "b": pb}
    rows = []
    for ply, (color, mv) in enumerate(moves):
        oc = "b" if color == "w" else "w"
        rows.append((gid, ply, color, mv, rank[color], rank[oc], komi,
                     float(tm) if tm else None, ot, dt, name[color], name[oc],
                     pw, pb, ev, re_, "pro", profile, bool(is_pro), path))
    return rows


COLS = ["game_id", "ply", "color", "move", "rank", "oppo_rank", "komi", "tm",
        "ot", "date", "mover", "oppo", "pw", "pb", "event", "result", "band",
        "profile", "is_pro", "sgf_path"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sgf-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-year", type=int, default=2017)
    ap.add_argument("--max-proyear", type=int, default=2023, help="clamp proyear to a model-supported year")
    ap.add_argument("--min-proyear", type=int, default=1800)
    ap.add_argument("--shard-rows", type=int, default=500_000)
    args = ap.parse_args()

    files = sorted(glob.glob(f"{args.sgf_dir}/**/*.sgf", recursive=True))
    if not files:
        print(f"no SGF under {args.sgf_dir}", file=sys.stderr); sys.exit(1)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    buf, shard, kept, dropped, pro = [], 0, 0, 0, 0
    for f in files:
        rows = parse_game(f, args.min_year, args.max_proyear, args.min_proyear)
        if rows:
            buf.extend(rows); kept += 1; pro += int(rows[0][COLS.index("is_pro")])
        else:
            dropped += 1
        while len(buf) >= args.shard_rows:
            pd.DataFrame(buf[:args.shard_rows], columns=COLS).to_parquet(out / f"positions_{shard:04d}.parquet", index=False)
            buf = buf[args.shard_rows:]; shard += 1
    if buf:
        pd.DataFrame(buf, columns=COLS).to_parquet(out / f"positions_{shard:04d}.parquet", index=False); shard += 1
    n_dec = sum(pd.read_parquet(p, columns=["ply"]).shape[0] for p in glob.glob(f"{out}/positions_*.parquet"))
    # note: `pro` counts games where BOTH SGF rank strings are explicit "Np" pro
    # ranks; many pro databases omit or use dan strings, so a low count here does
    # NOT mean the games aren't professional (provenance comes from the source).
    print(f"games: {kept:,} kept / {dropped:,} dropped ({pro:,} with explicit 'Np' ranks both sides); "
          f"decisions: {n_dec:,}; shards: {shard} -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
