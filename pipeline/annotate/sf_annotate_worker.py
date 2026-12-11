"""Cloud Run worker: Stockfish annotation of Maia-3 candidate moves (v2 pipeline).

One search per position: `analyse(board, Limit(depth=DEPTH, time=TIMEOUT_S),
root_moves=<the 16 candidates>, multipv=k)` ranks every candidate in a shared
tree. Records per candidate: cp (side-to-move POV, mate-clamped), sf rank, and
the achieved depth (so depth-21 truncation by the time cap is auditable).
Rows flagged `dual` are additionally searched at DUAL_DEPTH for the
depth-sensitivity subsample.

Task sharding follows the v1 convention: file_index % CLOUD_RUN_TASK_COUNT ==
CLOUD_RUN_TASK_INDEX; existing outputs are skipped (resumable across executions).

Env: INPUT_URI, OUTPUT_URI (gs://...), DEPTH=21, TIMEOUT_S=30, DUAL_DEPTH=11,
     STOCKFISH_THREADS=1, STOCKFISH_HASH_MB=192, LOG_EVERY=200.
"""
from __future__ import annotations
import io, os, time

import chess
import chess.engine
import pyarrow as pa
import pyarrow.parquet as pq

DEPTH = int(os.environ.get("DEPTH", "21"))
TIMEOUT_S = float(os.environ.get("TIMEOUT_S", "30"))
DUAL_DEPTH = int(os.environ.get("DUAL_DEPTH", "21"))
DUAL_TIMEOUT_S = float(os.environ.get("DUAL_TIMEOUT_S", "30"))
THREADS = int(os.environ.get("STOCKFISH_THREADS", "1"))
HASH_MB = int(os.environ.get("STOCKFISH_HASH_MB", "192"))
LIMIT_NODES = int(os.environ.get("LIMIT_NODES", "0"))  # >0: fixed-nodes limit (lc0)
LOG_EVERY = int(os.environ.get("LOG_EVERY", "200"))
MATE = 32000


def parse_gs(uri):
    assert uri.startswith("gs://")
    bucket, _, prefix = uri[5:].partition("/")
    return bucket, prefix.rstrip("/")


def analyse_row(engine, board, cands, depth, timeout=None):
    moves = []
    for u in cands:
        if not u:
            continue
        try:
            mv = chess.Move.from_uci(u)
        except ValueError:
            continue
        if board.is_legal(mv):
            moves.append(mv)
    if not moves:
        return None
    if LIMIT_NODES:
        lim = chess.engine.Limit(nodes=LIMIT_NODES)          # MCTS engines (lc0): node budget
    else:
        lim = chess.engine.Limit(depth=depth, time=timeout or TIMEOUT_S)
    infos = engine.analyse(board, lim, root_moves=moves, multipv=len(moves))
    if isinstance(infos, dict):
        infos = [infos]
    cp_by_uci, reached = {}, 0
    for rank, info in enumerate(infos):
        pv = info.get("pv")
        if not pv:
            continue
        sc = info["score"].pov(board.turn).score(mate_score=MATE)
        cp_by_uci[pv[0].uci()] = (int(max(-MATE, min(MATE, sc))), rank + 1)
        reached = max(reached, int(info.get("depth", 0)))
    out_cp, out_rank = [], []
    for u in cands:
        cp, rk = cp_by_uci.get(u, (-MATE - 1, 0))  # sentinel: not scored (illegal/absent)
        out_cp.append(cp); out_rank.append(rk)
    return out_cp, out_rank, reached


def main():
    from google.cloud import storage  # lazy: only the Cloud Run path needs GCS
    idx = int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0"))
    cnt = int(os.environ.get("CLOUD_RUN_TASK_COUNT", "1"))
    in_b, in_p = parse_gs(os.environ["INPUT_URI"])
    out_b, out_p = parse_gs(os.environ["OUTPUT_URI"])
    cli = storage.Client()
    tasks = sorted(b.name for b in cli.list_blobs(in_b, prefix=in_p) if b.name.endswith(".parquet"))
    mine = [t for i, t in enumerate(tasks) if i % cnt == idx]
    print(f"task {idx}/{cnt}: {len(mine)} files", flush=True)
    import shlex
    cmd = os.environ.get("ENGINE_CMD")  # full command incl. args, e.g. "lc0 --weights=/nets/net.pb.gz"
    if not cmd:
        cmd = os.environ.get("ENGINE_PATH", os.environ.get("STOCKFISH_PATH", "/usr/games/stockfish"))
        extra = os.environ.get("LC0_ARGS", "")
        if extra:
            cmd = f"{cmd} {extra}"
    eng = chess.engine.SimpleEngine.popen_uci(shlex.split(cmd))
    for opt, val in (("Threads", THREADS), ("Hash", HASH_MB)):
        try:
            eng.configure({opt: val})
        except chess.engine.EngineError:
            pass  # e.g. lc0 has no Hash option
    for tname in mine:
        oname = f"{out_p}/{tname.split('/')[-1]}"
        if storage.Blob(oname, cli.bucket(out_b)).exists(cli):
            print(f"skip {tname} (done)", flush=True); continue
        buf = io.BytesIO(); cli.bucket(in_b).blob(tname).download_to_file(buf); buf.seek(0)
        t = pq.read_table(buf)
        rows = t.to_pylist()
        out = {k: [] for k in ("src", "row", "cp", "sf_rank", "depth_reached",
                               "cp_dual", "depth_reached_dual")}
        t0 = time.time()
        for n, r in enumerate(rows):
            board = chess.Board(r["fen"])
            res = analyse_row(eng, board, r["cands"], DEPTH)
            if res is None:
                cp, rk, dep = [-MATE - 1] * len(r["cands"]), [0] * len(r["cands"]), 0
            else:
                cp, rk, dep = res
            out["src"].append(r["src"]); out["row"].append(r["row"])
            out["cp"].append(cp); out["sf_rank"].append(rk); out["depth_reached"].append(dep)
            if r.get("dual"):
                res2 = analyse_row(eng, board, r["cands"], DUAL_DEPTH, timeout=DUAL_TIMEOUT_S)
                out["cp_dual"].append(res2[0] if res2 else None)
                out["depth_reached_dual"].append(res2[2] if res2 else 0)
            else:
                out["cp_dual"].append(None); out["depth_reached_dual"].append(0)
            if (n + 1) % LOG_EVERY == 0:
                print(f"{tname}: {n+1}/{len(rows)} ({(time.time()-t0)/(n+1):.2f}s/pos)", flush=True)
        obuf = io.BytesIO()
        pq.write_table(pa.table(out), obuf); obuf.seek(0)
        cli.bucket(out_b).blob(oname).upload_from_file(obuf, content_type="application/octet-stream")
        print(f"wrote {oname} ({len(rows)} rows, {(time.time()-t0)/60:.1f} min)", flush=True)
    eng.quit()
    print("WORKER DONE", flush=True)


if __name__ == "__main__":
    main()
