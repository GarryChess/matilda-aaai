"""Search grid, step 2: actually run every search setting on one chunk of positions, timed.

Settings per position (Stockfish 17.1, Threads 1, Hash 192 MB, `ucinewgame` = fresh hash before
EVERY search, root moves restricted with searchmoves, multipv = number of root moves):
  depth D in {6, 10, 14, 21} x top-k in {1, 2, 4, 8, 16}: root moves = the prior's (Maia-3's) k
      highest-ranked candidates; caps as in production (10 s for D <= 14, 30 s for D = 21);
  time T in {0.05, 0.2, 0.5, 2.0} s, all 16 candidates (Limit(time=T) only).
Recorded per (position, setting): the centipawn score of each of the 16 candidate slots from the
side to move (-32001 = not searched / no line), wall-clock seconds of the search call, depth
reached, nodes.

  ENGINE_CMD=$RUN_ROOT/env/sf/17-1/usr/games/stockfish \\
  ../env/venv/bin/python rebuttal/searchgrid/sg_search.py data/sg/tasks/chunk_00000.parquet data/sg/out/chunk_00000.parquet
Idempotent: exits if the output exists; writes via a .part file. One CPU per task.
Feeds: supplement search-grid section; numbers.json `search_grid`.
"""
import os, shlex, sys, time

import chess, chess.engine
import numpy as np, pandas as pd

MISS = -32001
DEPTHS = [6, 10, 14, 21]
KS = [1, 2, 4, 8, 16]
TIMES = [0.05, 0.2, 0.5, 2.0]
SETTINGS = [(f"d{d}_k{k}", ("depth", d, k)) for d in DEPTHS for k in KS] + [(f"t{t}_k16", ("time", t, 16)) for t in TIMES]


def main(src, dst):
    if os.path.exists(dst):
        return
    t = pd.read_parquet(src)
    eng = chess.engine.SimpleEngine.popen_uci(shlex.split(os.environ["ENGINE_CMD"]))
    eng.configure({"Threads": 1, "Hash": 192})
    recs = []
    for pid_, fen, cands, prank in zip(t.pos_id, t.fen, t.cands, t.prior_rank):
        b = chess.Board(fen)
        prank = np.asarray(prank)
        slot_ok = [bool(u) and b.is_legal(chess.Move.from_uci(u)) for u in cands]
        for name, (kind, val, k) in SETTINGS:
            slots = [i for i in range(16) if slot_ok[i] and 0 <= prank[i] < k]
            mv = [chess.Move.from_uci(cands[i]) for i in slots]
            cp = np.full(16, MISS, np.int32)
            if not mv:
                recs.append({"pos_id": int(pid_), "setting": name, "sec": 0.0, "depth": 0, "nodes": 0, "cp": cp}); continue
            lim = chess.engine.Limit(depth=val, time=10.0 if val <= 14 else 30.0) if kind == "depth" else chess.engine.Limit(time=val)
            eng.protocol.send_line("ucinewgame")
            t0 = time.perf_counter()
            infos = eng.analyse(b, lim, root_moves=mv, multipv=len(mv))
            sec = time.perf_counter() - t0
            infos = infos if isinstance(infos, list) else [infos]
            slot_of = {cands[i]: i for i in slots}
            for info in infos:
                pv = info.get("pv")
                if pv and pv[0].uci() in slot_of:
                    cp[slot_of[pv[0].uci()]] = int(max(-32000, min(32000, info["score"].pov(b.turn).score(mate_score=32000))))
            recs.append({"pos_id": int(pid_), "setting": name, "sec": round(sec, 5),
                         "depth": max(int(i.get("depth", 0)) for i in infos), "nodes": max(int(i.get("nodes", 0)) for i in infos), "cp": cp})
    eng.quit()
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    pd.DataFrame(recs).to_parquet(dst + ".part", index=False)
    os.replace(dst + ".part", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
