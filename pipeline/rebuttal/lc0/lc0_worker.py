"""Lc0 node-budget frontier, step 2: annotate the input chunks at NODES nodes with NPROC
concurrent lc0 processes (one engine per chunk, fresh NN cache, rows in July order).
Search + feature extraction are the July worker's own `analyse_row` (annotate/
sf_annotate_worker.py, imported unchanged): root_moves = the 16 Maia-3 candidates,
multipv = #legal candidates, Limit(nodes=NODES), Threads=1. Resumable: finished chunks are
skipped, running ones are claimed with an O_EXCL `.lock` holding JOB and touched every row (several
jobs share a budget; a lock untouched for STALE_S is a dead job's and is taken over); the worker
exits only when every chunk has an output; outputs are written atomically. Output columns = the July worker's + `sec` (per-row
wall time), `kern` (blas kernel / backend) and `host`.

  LC0_CMD="lc0 --weights=/nets/net.pb.gz --backend=cuda --minibatch-size=7 --task-workers=0" \
  python rebuttal/lc0/lc0_worker.py NODES IN_DIR OUT_DIR NPROC [MAX_ROWS]
"""
import glob, os, shlex, sys, time
from multiprocessing import get_context

NODES, IN, OUT, NPROC = int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
MAX_ROWS = int(sys.argv[5]) if len(sys.argv) > 5 else 0  # >0: first rows of each chunk only (checks)
STALE_S = 1200
os.environ["LIMIT_NODES"] = str(NODES)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "annotate"))


def stale(lk):
    try:
        return time.time() - os.path.getmtime(lk) > STALE_S
    except FileNotFoundError:
        return True


def claim(lk):
    for _ in range(2):
        try:
            fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, os.environ.get("JOB", "?").encode()); os.close(fd)
            return True
        except FileExistsError:
            if not stale(lk):
                return False
            try:  # take over a dead job's lock: only one renamer wins
                os.rename(lk, f"{lk}.dead{os.getpid()}"); os.remove(f"{lk}.dead{os.getpid()}")
            except FileNotFoundError:
                return False
    return False


def run_chunk(f):
    import chess, chess.engine, pyarrow as pa, pyarrow.parquet as pq
    import sf_annotate_worker as W  # reads LIMIT_NODES at import
    assert W.LIMIT_NODES == NODES
    o = f"{OUT}/{os.path.basename(f)}"
    if os.path.exists(o):
        return o, 0, 0.0
    if not claim(o + ".lock"):
        return o + " (claimed elsewhere)", 0, 0.0
    rows = pq.read_table(f).to_pylist()
    if MAX_ROWS:
        rows = rows[:MAX_ROWS]
    eng = chess.engine.SimpleEngine.popen_uci(shlex.split(os.environ["LC0_CMD"]))
    for opt, val in (("Threads", 1), ("Hash", 192)):  # as July (lc0 has no Hash)
        try:
            eng.configure({opt: val})
        except chess.engine.EngineError:
            pass
    out = {k: [] for k in ("src", "row", "cp", "sf_rank", "depth_reached", "sec")}
    host = os.uname().nodename.split(".")[0]
    t0 = time.time()
    for r in rows:
        t1 = time.time()
        res = W.analyse_row(eng, chess.Board(r["fen"]), list(r["cands"]), W.DEPTH)
        cp, rk, dep = res if res is not None else ([-W.MATE - 1] * 16, [0] * 16, 0)
        for k, v in (("src", r["src"]), ("row", r["row"]), ("cp", cp), ("sf_rank", rk),
                     ("depth_reached", dep), ("sec", time.time() - t1)):
            out[k].append(v)
        try:
            os.utime(o + ".lock")  # heartbeat
        except FileNotFoundError:
            pass
    eng.quit()
    out["kern"] = [os.environ.get("KERN", "?")] * len(rows); out["host"] = [host] * len(rows)
    pq.write_table(pa.table(out), f"{o}.tmp{os.getpid()}")
    os.replace(f"{o}.tmp{os.getpid()}", o)
    try:
        os.remove(o + ".lock")
    except FileNotFoundError:
        pass
    return o, len(rows), time.time() - t0


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    T0 = time.time(); done = 0
    while True:  # passes until every chunk has an output (others' live chunks: wait for them)
        miss = [f for f in sorted(glob.glob(f"{IN}/chunk_*.parquet"))
                if not os.path.exists(f"{OUT}/{os.path.basename(f)}")]
        fs = [f for f in miss if stale(f"{OUT}/{os.path.basename(f)}.lock")]
        if not miss:
            break
        if not fs:
            time.sleep(60); continue
        print(f"nodes={NODES} todo={len(fs)} (missing {len(miss)}) nproc={NPROC} cmd={os.environ['LC0_CMD']}", flush=True)
        with get_context("spawn").Pool(NPROC, maxtasksperchild=1) as p:
            for o, n, dt in p.imap_unordered(run_chunk, fs):
                done += n
                if n:
                    print(f"{time.strftime('%H:%M:%S')} {os.path.basename(o)} {n} rows {dt/max(n,1):.2f}s/pos/proc; "
                          f"agg {(time.time()-T0)/max(done,1):.3f}s/pos", flush=True)
    print("WORKER DONE", flush=True)
