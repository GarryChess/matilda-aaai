"""KGS SGF archives -> decisions parquet, one row per played move.

Each decision carries the mover's rank (the prediction target's skill), so a
single archive spans the full KGS rank ladder: "at least one 7d+" games pair
strong players against weaker opponents, giving both the high-dan claim band
and the low-kyu preservation band from one source.

Filters (even, ranked, standard board -- the Go analog of rated Blitz/Rapid):
  - 19x19 only (SZ=19)
  - no handicap (no HA, or HA<=0); komi present
  - both ranks parseable and not provisional ("?"), both accounts named
  - >= MIN_PLY moves (drop instant resigns / abandoned games)

Rank scale (monotone integer `rank`): kyu k -> 31-k (so 30k=1 .. 1k=30),
dan d -> 30+d (1d=31 .. 9d=39). Higher is stronger; the 30/31 boundary is the
1k/1d line. Stored alongside the raw string for auditing.

Output columns: game_id, ply, color, move, rank, oppo_rank, rank_str,
oppo_rank_str, komi, tm, ot, date, pw, pb, result, sgf_path. Position is
reconstructed at featurization time by replaying moves[:ply]; storing the move
list per game keeps the parquet compact and lossless.

  python extract/parse_sgf.py --sgf-dir data/sgf/KGS2001 --out data/positions/kgs2001
Run from go_pipeline/.
"""
from __future__ import annotations
import argparse, glob, re, sys
from pathlib import Path

import pandas as pd
from sgfmill import sgf

MIN_PLY = 20
RANK_RE = re.compile(r"^(\d{1,2})\s*([kd])", re.I)


def rank_to_int(s: str):
    """'7d'->37, '12k'->19, '1d'->31, '1k'->30. None if unparseable/provisional."""
    if not s or "?" in s:
        return None
    m = RANK_RE.match(s.strip())
    if not m:
        return None
    n, unit = int(m.group(1)), m.group(2).lower()
    return 30 + n if unit == "d" else 31 - n


def _root_prop(node, key, default=None):
    try:
        return node.get(key)
    except KeyError:
        return default


def _safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def parse_game(path: str):
    try:
        with open(path, "rb") as f:
            game = sgf.Sgf_game.from_bytes(f.read())
        if game.get_size() != 19:
            return None
        root = game.get_root()
    except Exception:
        return None
    if _safe(lambda: int(_root_prop(root, "HA", 0) or 0), 0) > 0:
        return None
    komi = _safe(game.get_komi)
    if komi is None:
        return None
    pw = _safe(lambda: _root_prop(root, "PW")); pb = _safe(lambda: _root_prop(root, "PB"))
    wr = rank_to_int(_safe(lambda: _root_prop(root, "WR", ""), ""))
    br = rank_to_int(_safe(lambda: _root_prop(root, "BR", ""), ""))
    if not (pw and pb and wr is not None and br is not None):
        return None
    tm = _safe(lambda: _root_prop(root, "TM", None)); ot = _safe(lambda: _root_prop(root, "OT", ""), "")
    dt = _safe(lambda: _root_prop(root, "DT", ""), ""); re_ = _safe(lambda: _root_prop(root, "RE", ""), "")

    moves = []
    for node in _safe(lambda: game.get_main_sequence()[1:], []):
        color, mv = _safe(node.get_move, (None, None))
        if color is None:
            continue
        moves.append((color, "" if mv is None else f"{mv[0]},{mv[1]}"))
    if len(moves) < MIN_PLY:
        return None

    gid = Path(path).stem
    rank = {"w": wr, "b": br}
    rows = []
    for ply, (color, mv) in enumerate(moves):
        rows.append((gid, ply, color, mv, rank[color], rank["b" if color == "w" else "w"],
                     komi, float(tm) if tm else None, ot, dt, pw, pb, re_, path))
    return rows


COLS = ["game_id", "ply", "color", "move", "rank", "oppo_rank", "komi", "tm",
        "ot", "date", "pw", "pb", "result", "sgf_path"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sgf-dir", required=True)
    ap.add_argument("--out", required=True, help="output dir for positions_*.parquet")
    ap.add_argument("--shard-rows", type=int, default=500_000)
    args = ap.parse_args()

    files = sorted(glob.glob(f"{args.sgf_dir}/**/*.sgf", recursive=True))
    if not files:
        print(f"no SGF under {args.sgf_dir}", file=sys.stderr); sys.exit(1)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    buf, shard, kept, dropped = [], 0, 0, 0
    def flush(force=False):
        nonlocal buf, shard
        while buf and (force or len(buf) >= args.shard_rows):
            take, buf = buf[:args.shard_rows], buf[args.shard_rows:]
            pd.DataFrame(take, columns=COLS).to_parquet(
                out / f"positions_{shard:04d}.parquet", index=False)
            shard += 1
            if force and not buf:
                return

    for i, f in enumerate(files):
        rows = parse_game(f)
        if rows:
            buf.extend(rows); kept += 1
        else:
            dropped += 1
        if len(buf) >= args.shard_rows:
            flush()
    flush(force=True)
    n_dec = sum(pd.read_parquet(p, columns=["ply"]).shape[0]
                for p in glob.glob(f"{out}/positions_*.parquet"))
    print(f"games: {kept:,} kept / {dropped:,} dropped (handicap + provisional-rank "
          f"games excluded); decisions: {n_dec:,}; shards: {shard} -> {out}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
