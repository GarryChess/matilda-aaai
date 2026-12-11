"""Extract per-player decisions (WITH usernames) from raw Lichess monthly dumps,
for the V2-E7 style-embedding retrain. Mirrors the hielo regime: rated Blitz/Rapid,
BOTH players >= --min-elo (default 2500). One process per month:

    .venv/bin/python extract/extract_style_players.py --month 2026-05

Writes data/positions/style_raw/<month>.parquet with columns:
    fen, target_move, elo_self, elo_oppo, ply, board_history, player, time_class
(same schema the maia3 featurizer consumes, plus player/time_class).
Header-prefilters the text stream so python-chess only parses qualifying games.
"""
from __future__ import annotations
import argparse, io, re, subprocess, zlib
from pathlib import Path

import chess.pgn
import pandas as pd

ELO_RE = re.compile(r'\[(White|Black)Elo "(\d+)"\]')
EVENT_RE = re.compile(r'\[Event "Rated (Blitz|Rapid) ')
NAME_RE = re.compile(r'\[(White|Black) "([^"]+)"\]')


def hash_ok(name: str, mod: int) -> bool:
    """Stable player subsample: keep ~1/mod of players (mod<=1 disables)."""
    return mod <= 1 or zlib.crc32(name.encode()) % mod == 0
CLK_RE = re.compile(r"\[%clk (\d+):(\d+):(\d+)")  # Lichess: mover's clock AFTER the move
HIST = 8  # trailing FENs fed to Maia-3


def games_from_month(path: str, min_elo: int, hash_mod: int = 0):
    """Yield (headers+movetext) strings for rated blitz/rapid games with both Elos >= min_elo
    and (when hash_mod > 1) at least one hash-sampled player — rejected at the header stage
    so python-chess never parses non-qualifying games.
    Raises at exhaustion if zstdcat exited nonzero (truncated/corrupt archive)."""
    proc = subprocess.Popen(["zstdcat", "--long=31", path], stdout=subprocess.PIPE, bufsize=1 << 20)
    if True:  # keep indentation of the streaming block below
        txt = io.TextIOWrapper(proc.stdout, encoding="utf-8", errors="replace")
        buf: list[str] = []
        keep = True
        tc = None
        elos = {}
        names = {}
        in_moves = False
        for line in txt:
            if line.startswith("["):
                if in_moves:  # new game begins
                    buf, keep, tc, elos, names, in_moves = [], True, None, {}, {}, False
                if keep:
                    if line.startswith("[Event "):
                        m = EVENT_RE.match(line)
                        if m:
                            tc = m.group(1).lower()
                        else:
                            keep = False
                    elif hash_mod > 1 and line.startswith(("[White ", "[Black ")):
                        m = NAME_RE.match(line)
                        if m:
                            names[m.group(1)] = m.group(2)
                            if len(names) == 2 and not (hash_ok(names["White"], hash_mod)
                                                        or hash_ok(names["Black"], hash_mod)):
                                keep = False
                    elif line.startswith(("[WhiteElo ", "[BlackElo ")):
                        m = ELO_RE.match(line)
                        if not m or int(m.group(2)) < min_elo:
                            keep = False
                        else:
                            elos[m.group(1)] = int(m.group(2))
                    buf.append(line)
            elif line.strip():
                in_moves = True
                if keep and len(elos) == 2:
                    buf.append(line)
                    yield "".join(buf), tc
                    keep = False  # movetext may span lines; only first line matters after yield? no:
                    # (we yield on the first movetext line only if the game is one line, which
                    #  lichess dumps are; multi-line movetext is not produced by lichess exports)
            else:
                if not in_moves:
                    buf.append(line)
        if proc.wait() != 0:
            raise RuntimeError(f"zstdcat rc={proc.returncode} on {path} -- truncated/corrupt archive")


def run(args):
    src = f"data/lichess/lichess_db_standard_rated_{args.month}.pgn.zst"
    out_dir = Path(f"data/positions/{args.out_name}/{args.month}"); out_dir.mkdir(parents=True, exist_ok=True)
    done_marker = out_dir / "_DONE"
    if done_marker.exists():
        print(f"[{args.month}] done"); return
    KEYS = ("fen", "target_move", "elo_self", "elo_oppo", "ply",
            "board_history", "player", "time_class", "tc_base", "tc_inc", "clk_self",
            "game_id")  # lichess id from the Site header (sibling-game audits)
    rows = {k: [] for k in KEYS}
    n_games = n_rows = part = 0
    taken: dict[str, int] = {}  # per-player rows this month (bounds RAM + raw volume)

    def flush():
        nonlocal rows, part
        if not rows["fen"]:
            return
        pd.DataFrame(rows).to_parquet(out_dir / f"part-{part:03d}.parquet", index=False)
        part += 1
        rows = {k: [] for k in KEYS}

    gen = games_from_month(src, args.min_elo, args.player_hash_mod)
    for text, tc in gen:
        game = chess.pgn.read_game(io.StringIO(text))
        if game is None:
            continue
        hdr = game.headers
        try:
            we, be = int(hdr["WhiteElo"]), int(hdr["BlackElo"])
        except (KeyError, ValueError):
            continue
        wname, bname = hdr.get("White", "?"), hdr.get("Black", "?")
        if wname == "?" or bname == "?":
            continue
        # Lichess TimeControl header: "<base_seconds>+<increment_seconds>" (e.g. 180+2)
        try:
            tc_b, tc_i = (int(x) for x in hdr.get("TimeControl", "0+0").split("+"))
        except ValueError:
            tc_b, tc_i = 0, 0
        w_ok = taken.get(wname, 0) < args.cap_per_player
        b_ok = taken.get(bname, 0) < args.cap_per_player
        if not (w_ok or b_ok):
            continue
        board = game.board()
        hist: list[str] = []
        for i, node in enumerate(game.mainline()):
            mv = node.move
            white_to_move = board.turn == chess.WHITE
            mover_elo = we if white_to_move else be
            if (i >= args.min_ply and args.mover_min_elo <= mover_elo < args.mover_max_elo
                    and (w_ok if white_to_move else b_ok)
                    and hash_ok(wname if white_to_move else bname, args.player_hash_mod)):
                name = wname if white_to_move else bname
                cm = CLK_RE.search(node.comment or "")
                clk = int(cm.group(1))*3600 + int(cm.group(2))*60 + int(cm.group(3)) if cm else -1
                rows["fen"].append(board.fen())
                rows["target_move"].append(mv.uci())
                rows["elo_self"].append(we if white_to_move else be)
                rows["elo_oppo"].append(be if white_to_move else we)
                rows["ply"].append(i)
                rows["board_history"].append("|".join(hist[-HIST:]))
                rows["player"].append(name)
                rows["time_class"].append(tc)
                rows["tc_base"].append(tc_b)
                rows["tc_inc"].append(tc_i)
                rows["clk_self"].append(clk)  # mover's clock after the move, seconds (-1 unrecorded)
                rows["game_id"].append(hdr.get("Site", "?").rsplit("/", 1)[-1])
                taken[name] = taken.get(name, 0) + 1
                n_rows += 1
            hist.append(board.fen())
            board.push(mv)
        n_games += 1
        if len(rows["fen"]) >= args.chunk_rows:
            flush()
        if n_games % 5000 == 0:
            print(f"[{args.month}] games={n_games} rows={n_rows} parts={part}", flush=True)
    flush()
    done_marker.touch()
    print(f"[{args.month}] DONE games={n_games} rows={n_rows} parts={part}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--month", required=True)
    p.add_argument("--min-elo", type=int, default=2500, dest="min_elo")
    p.add_argument("--min-ply", type=int, default=2, dest="min_ply")
    p.add_argument("--cap-per-player", type=int, default=250, dest="cap_per_player",
                   help="rows per player per month (12 months x 250 = 3000 max, 2x the training cap)")
    p.add_argument("--chunk-rows", type=int, default=500_000, dest="chunk_rows")
    p.add_argument("--out-name", default="style_raw", dest="out_name")
    p.add_argument("--mover-min-elo", type=int, default=0, dest="mover_min_elo",
                   help="keep only rows where the mover's Elo >= this (e.g. 2800 for the hi2800 tranche)")
    p.add_argument("--mover-max-elo", type=int, default=10_000, dest="mover_max_elo",
                   help="keep only rows where the mover's Elo < this (band ceiling, e.g. 2500 for low-Elo)")
    p.add_argument("--player-hash-mod", type=int, default=0, dest="player_hash_mod",
                   help="stable player subsample: keep only players with crc32(name) %% mod == 0; "
                        "games with no sampled player are rejected at the header stage (0/1 = off)")
    run(p.parse_args())
