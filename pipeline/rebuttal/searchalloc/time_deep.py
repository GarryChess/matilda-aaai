"""sa56 deep tier: time Stockfish 17.1 at deeper depths on sampled positions, production protocol
(1 thread, Hash 192 MB, root moves = the 16 Maia-3 candidates, multipv = all), fresh hash per search.

  ENGINE_CMD=... python rebuttal/searchalloc/time_deep.py <task.parquet> <lo> <n> <depths> <cap_s> <out.json>
  e.g. depths 21,24,26,28 and cap 600: per position and depth, seconds and depth reached.
Feeds: supplement search-allocation section (depth ladder / end-to-end); numbers.json `search_depth`.
"""
import json, os, shlex, sys, time

import chess, chess.engine
import pandas as pd

src, lo, n, depths, cap, dst = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [int(x) for x in sys.argv[4].split(",")], float(sys.argv[5]), sys.argv[6]
if os.path.exists(dst):
    sys.exit(0)
t = pd.read_parquet(src).iloc[lo:lo + n]
eng = chess.engine.SimpleEngine.popen_uci(shlex.split(os.environ["ENGINE_CMD"]))
eng.configure({"Threads": 1, "Hash": 192})
out = []
for fen, cands, s_, r_ in zip(t.fen, t.cands, t.src, t.row):
    b = chess.Board(fen)
    mv = [chess.Move.from_uci(u) for u in cands if u and b.is_legal(chess.Move.from_uci(u))]
    rec = {"src": s_, "row": int(r_), "ply": b.ply(), "n_cands": len(mv)}
    for D in depths:
        eng.protocol.send_line("ucinewgame")
        t0 = time.perf_counter()
        infos = eng.analyse(b, chess.engine.Limit(depth=D, time=cap), root_moves=mv, multipv=len(mv))
        infos = infos if isinstance(infos, list) else [infos]
        rec[f"sec_d{D}"] = round(time.perf_counter() - t0, 3)
        rec[f"reached_d{D}"] = max(int(i.get("depth", 0)) for i in infos)
    out.append(rec)
eng.quit()
json.dump(out, open(dst + ".part", "w")); os.replace(dst + ".part", dst)
