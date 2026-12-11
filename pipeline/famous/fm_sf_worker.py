"""Famous-players appendix: Stockfish 17.1 annotation of one task file, identical search to
rebuttal/cluster/sf_file_worker.py (annotate/sf_annotate_worker.py analyse_row, depth 14 / 10 s,
the 16 Maia-3 candidates via root_moves, multipv 16), plus the search effort per position for the
private per-decision log: `nodes` and `time_s` as reported by the engine's final info line.

  ENGINE_CMD=.../stockfish DEPTH=14 TIMEOUT_S=10 NO_DUAL=1 \
      python famous/fm_sf_worker.py <task.parquet> <out.parquet>
Output columns: src, row, cp[16], sf_rank[16], depth_reached, cp_dual, depth_reached_dual (as the
v8 worker, so annotate/join_sf_sidecars.py builds the same sidecar), nodes, time_s.
"""
import os, shlex, sys, time

import chess, chess.engine
import pyarrow as pa, pyarrow.parquet as pq

sys.path.insert(0, "annotate")
import sf_annotate_worker as W

src, dst = sys.argv[1], sys.argv[2]
if os.path.exists(dst):
    print(f"skip {dst} (done)"); sys.exit(0)
rows = pq.read_table(src).to_pylist()
eng = chess.engine.SimpleEngine.popen_uci(shlex.split(os.environ["ENGINE_CMD"]))
for opt, val in (("Threads", W.THREADS), ("Hash", W.HASH_MB)):
    try:
        eng.configure({opt: val})
    except chess.engine.EngineError:
        pass
_last = {}
_orig = eng.analyse


def analyse(board, limit, **kw):  # same call; records the effort the engine reports
    infos = _orig(board, limit, **kw)
    L = infos if isinstance(infos, list) else [infos]
    _last["nodes"] = max(int(i.get("nodes", 0)) for i in L) if L else 0
    _last["time"] = max(float(i.get("time", 0.0)) for i in L) if L else 0.0
    return infos


eng.analyse = analyse
out = {k: [] for k in ("src", "row", "cp", "sf_rank", "depth_reached", "cp_dual", "depth_reached_dual", "nodes", "time_s")}
t0 = time.time()
for r in rows:
    _last.clear()
    res = W.analyse_row(eng, chess.Board(r["fen"]), r["cands"], W.DEPTH)
    cp, rk, dep = res if res else ([-W.MATE - 1] * len(r["cands"]), [0] * len(r["cands"]), 0)
    out["src"].append(r["src"]); out["row"].append(r["row"])
    out["cp"].append(cp); out["sf_rank"].append(rk); out["depth_reached"].append(dep)
    out["cp_dual"].append(None); out["depth_reached_dual"].append(0)
    out["nodes"].append(_last.get("nodes", 0)); out["time_s"].append(_last.get("time", 0.0))
eng.quit()
os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
pq.write_table(pa.table(out), dst + ".part")
os.replace(dst + ".part", dst)
print(f"wrote {dst} ({len(rows)} rows, {(time.time()-t0)/60:.1f} min)", flush=True)
