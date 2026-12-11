"""Stockfish annotation on local files (cluster spot tasks). Same search and output schema as
annotate/sf_annotate_worker.py (its analyse_row is imported unchanged); only the I/O is
local instead of GCS. One engine process per task file, positions in file order, so a task
reproduces the original worker's hash history.

  ENGINE_CMD=.../stockfish DEPTH=14 TIMEOUT_S=10 [NO_DUAL=1] \
      python rebuttal/cluster/sf_file_worker.py <task.parquet> <out.parquet> [max_rows]
"""
import os, shlex, sys, time

import chess, chess.engine
import pyarrow as pa, pyarrow.parquet as pq

sys.path.insert(0, "annotate")
import sf_annotate_worker as W

src, dst = sys.argv[1], sys.argv[2]
max_rows = int(sys.argv[3]) if len(sys.argv) > 3 else None
if os.path.exists(dst):
    print(f"skip {dst} (done)"); sys.exit(0)
rows = pq.read_table(src).to_pylist()[:max_rows]
eng = chess.engine.SimpleEngine.popen_uci(shlex.split(os.environ["ENGINE_CMD"]))
for opt, val in (("Threads", W.THREADS), ("Hash", W.HASH_MB)):
    try:
        eng.configure({opt: val})
    except chess.engine.EngineError:
        pass
out = {k: [] for k in ("src", "row", "cp", "sf_rank", "depth_reached", "cp_dual", "depth_reached_dual")}
t0 = time.time()
for n, r in enumerate(rows):
    board = chess.Board(r["fen"])
    res = W.analyse_row(eng, board, r["cands"], W.DEPTH)
    cp, rk, dep = res if res else ([-W.MATE - 1] * len(r["cands"]), [0] * len(r["cands"]), 0)
    out["src"].append(r["src"]); out["row"].append(r["row"])
    out["cp"].append(cp); out["sf_rank"].append(rk); out["depth_reached"].append(dep)
    if r.get("dual") and os.environ.get("NO_DUAL") != "1":
        res2 = W.analyse_row(eng, board, r["cands"], W.DUAL_DEPTH, timeout=W.DUAL_TIMEOUT_S)
        out["cp_dual"].append(res2[0] if res2 else None)
        out["depth_reached_dual"].append(res2[2] if res2 else 0)
    else:
        out["cp_dual"].append(None); out["depth_reached_dual"].append(0)
    if (n + 1) % W.LOG_EVERY == 0:
        print(f"{src}: {n+1}/{len(rows)} ({(time.time()-t0)/(n+1):.2f}s/pos)", flush=True)
eng.quit()
os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
pq.write_table(pa.table(out), dst + ".part")
os.replace(dst + ".part", dst)
print(f"wrote {dst} ({len(rows)} rows, {(time.time()-t0)/60:.1f} min)", flush=True)
