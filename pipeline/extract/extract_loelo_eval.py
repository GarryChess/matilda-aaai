"""Low-Elo EVAL-ONLY tranche: how does the 2500+-trained base behave down-range?

Rated Blitz/Rapid, both players >= --min-elo (default 1000), mover in one of six
250-wide bands 1000-2500. Per-band monthly quotas with early month exit once all
bands fill, so a month scan stops in minutes. Never used in training.

    .venv/bin/python extract/extract_loelo_eval.py --month 2026-05

Writes data/positions/loelo_eval/<month>.parquet (same schema as style extraction,
player kept for bookkeeping only).
"""
from __future__ import annotations
import argparse, io, re
from pathlib import Path

import chess.pgn
import pandas as pd

import sys
for _d in ("lib", "train", "eval"): sys.path.insert(0, _d)
from extract_style_players import games_from_month, CLK_RE, HIST

BANDS = [(1000, 1250), (1250, 1500), (1500, 1750), (1750, 2000), (2000, 2250), (2250, 2500)]


def band_of(elo):
    for i, (lo, hi) in enumerate(BANDS):
        if lo <= elo < hi:
            return i
    return -1


def run(args):
    src = f"data/lichess/lichess_db_standard_rated_{args.month}.pgn.zst"
    out_dir = Path(f"data/positions/{args.out_name}"); out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{args.month}.parquet"
    if dst.exists():
        print(f"[{args.month}] done"); return
    KEYS = ("fen", "target_move", "elo_self", "elo_oppo", "ply",
            "board_history", "player", "time_class", "tc_base", "tc_inc", "clk_self")
    rows = {k: [] for k in KEYS}
    quota = [args.per_band] * len(BANDS)
    n_games = 0
    for text, tc in games_from_month(src, args.min_elo):
        if all(q <= 0 for q in quota):
            break  # month done early - all bands full
        game = chess.pgn.read_game(io.StringIO(text))
        if game is None:
            continue
        hdr = game.headers
        try:
            we, be = int(hdr["WhiteElo"]), int(hdr["BlackElo"])
        except (KeyError, ValueError):
            continue
        wb, bb = band_of(we), band_of(be)
        if (wb < 0 or quota[wb] <= 0) and (bb < 0 or quota[bb] <= 0):
            continue
        wname, bname = hdr.get("White", "?"), hdr.get("Black", "?")
        try:
            tc_b, tc_i = (int(x) for x in hdr.get("TimeControl", "0+0").split("+"))
        except ValueError:
            tc_b, tc_i = 0, 0
        board = game.board(); hist = []
        for i, node in enumerate(game.mainline()):
            mv = node.move
            white_to_move = board.turn == chess.WHITE
            b = wb if white_to_move else bb
            if i >= 2 and b >= 0 and quota[b] > 0:
                cm = CLK_RE.search(node.comment or "")
                clk = int(cm.group(1))*3600 + int(cm.group(2))*60 + int(cm.group(3)) if cm else -1
                rows["fen"].append(board.fen()); rows["target_move"].append(mv.uci())
                rows["elo_self"].append(we if white_to_move else be)
                rows["elo_oppo"].append(be if white_to_move else we)
                rows["ply"].append(i); rows["board_history"].append("|".join(hist[-HIST:]))
                rows["player"].append(wname if white_to_move else bname)
                rows["time_class"].append(tc); rows["tc_base"].append(tc_b)
                rows["tc_inc"].append(tc_i); rows["clk_self"].append(clk)
                quota[b] -= 1
            hist.append(board.fen()); board.push(mv)
        n_games += 1
        if n_games % 2000 == 0:
            print(f"[{args.month}] games={n_games} quota={quota}", flush=True)
    pd.DataFrame(rows).to_parquet(dst, index=False)
    print(f"[{args.month}] DONE games={n_games} rows={len(rows['fen'])} quota_left={quota}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--month", required=True)
    p.add_argument("--min-elo", type=int, default=1000, dest="min_elo")
    p.add_argument("--out-name", default="loelo_eval", dest="out_name")
    p.add_argument("--per-band", type=int, default=6000, dest="per_band",
                   help="rows per 250-Elo band per month (6 bands x 6k x 12 months ~ 430k total)")
    run(p.parse_args())
