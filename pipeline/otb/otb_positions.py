"""Over-the-board (OTB) test, step 4: decision rows in the featurizer's schema, with every player's
FIDE rating put on the Lichess scale by the approved conversion (paper: supplement "Over-the-board
games"; numbers.json `otb`).

Inputs : otb/filt/games.parquet                (otb_filter.py)
         otb/fide/{blitz,rapid}_YYYY-MM.parquet  (otb_fide.py; the list of the game's month)
         otb/linkage/conversion.json           (otb_linkage.py; linear fit Lichess blitz ~ FIDE)
Outputs: code/data/positions/otb_<class>_<off>/positions_NNNN.parquet (5,000 rows each), for class
         in {blitz, rapid} and offset off in {m200, m100, 0, p100, p200} (Lichess points added to
         the fitted mapping, both players shifted alike); same columns as extract_style_players.py
         (fen, target_move, elo_self, elo_oppo, ply, board_history, player, time_class, tc_base,
         tc_inc, clk_self) plus fide_self, fide_oppo (official ratings) and fideid_self, game_id.
         otb/positions_summary.json (rows, games, players per class and FIDE band).

Sensitivity subset: the +/-100 and +/-200 offsets are built only for a fixed 25% of games
(md5(game_id) % 4 == 0); offset-0 rows carry `sens` = membership, so every offset is compared on the
same games. The headline (offset 0) keeps every game.

Rules: a game's ratings are the official FIDE list of the game's month for its time-control class
(blitz list for blitz games, rapid list for rapid games), mapped with that class's linear fit;
games where either player lacks a rating on that list are dropped. Rows are the mover's decisions
from ply 2 on (as in the main benchmark), kept when the mover's FIDE rating is >= 2400. The player
key is the FIDE ID (no names in any artifact). Board history: the previous 8 positions.

  python otb/otb_positions.py <otb_root> <code_root>
"""
from __future__ import annotations

import hashlib, io, json, os, re, sys
from pathlib import Path

import chess, chess.pgn
import numpy as np, pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("RUN_ROOT", ".") + "/otb")
CODE = Path(sys.argv[2] if len(sys.argv) > 2 else os.environ.get("RUN_ROOT", ".") + "/code")
CLK = re.compile(r"\[%clk (\d+):(\d+):(\d+)")
HIST, MIN_FIDE, SHARD = 8, 2400, 5000
OFFSETS = {"m200": -200, "m100": -100, "0": 0, "p100": 100, "p200": 200}


def main():
    G = pd.read_parquet(ROOT / "filt" / "games.parquet")
    conv = json.load(open(ROOT / "linkage" / "conversion.json"))
    fit = {c: conv[f"lichess_blitz_vs_fide_{c}"]["linear"] for c in ("blitz", "rapid")}
    lists = {}

    def fide(kind, month, fid):
        k = (kind, month)
        if k not in lists:
            p = ROOT / "fide" / f"{kind}_{month}.parquet"
            lists[k] = pd.read_parquet(p).set_index("fideid")["rating"].to_dict() if p.exists() else {}
        return lists[k].get(fid)

    rows = {c: [] for c in ("blitz", "rapid")}
    for gi, g in G.iterrows():
        cls = g["tc_class"]
        wf, bf = fide(cls, g["month"], g["white_fide"]), fide(cls, g["month"], g["black_fide"])
        if wf is None or bf is None or max(wf, bf) < MIN_FIDE:
            continue
        game = chess.pgn.read_game(io.StringIO(g["pgn"]))
        if game is None:
            continue
        board, hist = game.board(), []
        for i, node in enumerate(game.mainline()):
            white = board.turn == chess.WHITE
            me, op = (wf, bf) if white else (bf, wf)
            if i >= 2 and me >= MIN_FIDE:
                cm = CLK.search(node.comment or "")
                rows[cls].append({"fen": board.fen(), "target_move": node.move.uci(), "fide_self": me, "fide_oppo": op,
                                  "ply": i, "board_history": "|".join(hist[-HIST:]),
                                  "fideid_self": int(g["white_fide"] if white else g["black_fide"]),
                                  "time_class": cls, "tc_base": int(g["base_s"]), "tc_inc": int(g["inc_s"]),
                                  "clk_self": int(cm.group(1)) * 3600 + int(cm.group(2)) * 60 + int(cm.group(3)) if cm else -1,
                                  "game_id": g["game_url"] or f"g{gi}"})
            hist.append(board.fen()); board.push(node.move)
    summ = {}
    for cls, R in rows.items():
        D = pd.DataFrame(R)
        if D.empty:
            continue
        D["player"] = D["fideid_self"].astype(str)
        D["sens"] = [int(hashlib.md5(g.encode()).hexdigest(), 16) % 4 == 0 for g in D["game_id"]]
        a, b = fit[cls]["slope"], fit[cls]["intercept"]
        band = (D["fide_self"] // 100 * 100).clip(upper=2800)
        summ[cls] = {"rows": int(len(D)), "games": int(D["game_id"].nunique()), "players": int(D["player"].nunique()),
                     "sens_rows": int(D["sens"].sum()), "sens_games": int(D.loc[D["sens"], "game_id"].nunique()),
                     "by_fide_band": {f"{int(k)}+" if k == 2800 else f"{int(k)}-{int(k) + 100}": {"rows": int((band == k).sum()), "players": int(D.loc[band == k, "player"].nunique())}
                                      for k in sorted(band.unique())}}
        for tag, off in OFFSETS.items():
            E = D.copy() if off == 0 else D[D["sens"]].copy()
            E["elo_self"] = np.round(a * E["fide_self"] + b + off).astype(int)
            E["elo_oppo"] = np.round(a * E["fide_oppo"] + b + off).astype(int)
            out = CODE / "data" / "positions" / f"otb_{cls}_{tag}"
            out.mkdir(parents=True, exist_ok=True)
            for k in range(0, len(E), SHARD):
                E.iloc[k:k + SHARD].reset_index(drop=True).to_parquet(out / f"positions_{k // SHARD:04d}.parquet", index=False)
    json.dump(summ, open(ROOT / "positions_summary.json", "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
