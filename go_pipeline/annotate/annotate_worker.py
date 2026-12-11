"""Stage 3b: annotate one task shard with KataGo search (the "engine oracle").

Runs on a single isolated vCPU (one Cloud Run task per shard). For each
position, KataGo searches with the root move restricted to the human prior's
candidate set (allowMoves, untilDepth 1) at a fixed visit budget, distributing
visits across candidates. Per candidate we record the five engine features --
the Go analog of the chess (scored, cp, cp-loss, engine-rank, engine-top1)
interface:
  winrate, scoreLead, scoreLead-loss vs the search's best candidate,
  search order (rank by visits), visits share, is-search-top1.

Idempotent + fault tolerant: writes data/annotate/out/<band>/task_<nnnn>.parquet
and skips if it already exists, so a killed task is simply re-run and completed
tasks are never redone. No shared mutable state between tasks; the only join is
the gather step.

  python annotate/annotate_worker.py --task data/annotate/tasks/claim/task_0000.jsonl \
      --model /path/strong_kata.bin.gz --out data/annotate/out/claim/task_0000.parquet
Run inside the Cloud Run container (KataGo on PATH).
"""
from __future__ import annotations
import argparse, json, queue, subprocess, sys, threading
from pathlib import Path

import numpy as np
import pandas as pd

GTP_COLS = "ABCDEFGHJKLMNOPQRST"


def gtp_to_vocab(v: str) -> int:
    if v.lower() == "pass":
        return 361
    c = GTP_COLS.index(v[0].upper()); r = int(v[1:]) - 1
    return (18 - r) * 19 + c


class Engine:
    """Pipelined analysis-engine client: many queries can be in flight at once so
    the engine (numAnalysisThreads) batches their nn evals and keeps the GPU
    busy -- the single biggest local throughput lever. submit() writes a query;
    read_one() returns responses as they complete, matched by id.

    A dedicated reader THREAD drains stdout into a queue. This is required for
    correctness, not just speed: the submit loop writes a full window of queries
    to stdin before reading, so without an independent stdout drainer KataGo
    blocks on write(stdout) once its ~64KB stdout pipe buffer fills, stops
    reading stdin, and the worker then blocks on write(stdin) -> classic
    two-pipe deadlock (both processes wedge at 0% CPU indefinitely)."""
    def __init__(self, model, config):
        self.p = subprocess.Popen(
            ["katago", "analysis", "-config", config, "-model", model],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            bufsize=1, text=True)
        self.q: queue.Queue = queue.Queue()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self):
        # Continuously drain stdout so KataGo never blocks writing responses.
        for line in self.p.stdout:
            try:
                self.q.put(json.loads(line))
            except Exception:
                pass  # ignore any non-JSON diagnostic line
        self.q.put(None)  # EOF sentinel: engine exited / closed stdout

    def submit(self, q):
        self.p.stdin.write(json.dumps(q) + "\n"); self.p.stdin.flush()

    def read_one(self, timeout=None):
        # Raises queue.Empty on watchdog timeout (engine wedged); returns None
        # on engine EOF (engine died).
        return self.q.get(timeout=timeout)

    def close(self):
        try:
            self.p.stdin.close(); self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def build_queries(game, visits):
    """One query PER POSITION (allowMoves is query-global, so different candidate
    sets per turn cannot share a query). Returns [(id, (game_id, ply), query)]."""
    moves = game["moves"]
    qs = []
    nm = len(moves)
    for p in game["positions"]:
        t = p["ply"]
        if t >= nm:
            # Terminal-position decision (ply == len(moves)): there is no move to
            # annotate, so it is not a real decision. Skip rather than let one
            # malformed row (IndexError on moves[t]) kill the whole worker/stride.
            continue
        mover = "B" if moves[t][0] == "B" else "W"
        qid = f"{game['game_id']}__{t}"
        qs.append((qid, (game["game_id"], t), {
            "id": qid, "moves": moves, "rules": "japanese", "komi": game["komi"],
            "boardXSize": 19, "boardYSize": 19, "analyzeTurns": [t], "maxVisits": visits,
            "allowMoves": [{"player": mover, "moves": p["candidates"], "untilDepth": 1}],
            "includePolicy": False}))
    return qs


def rows_from_response(o, game_id, ply):
    mis = o.get("moveInfos", [])
    if not mis:
        return []
    mis = sorted(mis, key=lambda m: -m["visits"])       # search-best by visits
    best_lead = max(m["scoreLead"] for m in mis)         # lead_loss >= 0 (chess cp_loss parity)
    tot = sum(m["visits"] for m in mis) or 1
    return [{
        "game_id": game_id, "ply": ply, "cand_vocab": gtp_to_vocab(m["move"]),
        "winrate": m["winrate"], "score_lead": m["scoreLead"],
        "lead_loss": best_lead - m["scoreLead"], "search_order": order,
        "visit_share": m["visits"] / tot, "is_search_top1": int(order == 0),
    } for order, m in enumerate(mis)]


def annotate_pipelined(games, eng, visits, window=256):
    """Keep up to `window` queries in flight so the engine batches nn evals and
    saturates the GPU. Responses arrive out of order; match by id."""
    all_q = [q for g in games for q in build_queries(g, visits)]
    meta = {qid: gp for qid, gp, _ in all_q}
    rows = []
    inflight = 0; i = 0; done = 0; total = len(all_q)
    while done < total:
        while inflight < window and i < total:
            eng.submit(all_q[i][2]); inflight += 1; i += 1
        try:
            o = eng.read_one(timeout=600)   # watchdog: >10 min with no response => wedged
        except queue.Empty:
            raise RuntimeError(
                f"KataGo produced no response for 600s ({done}/{total} done) -- engine wedged")
        if o is None:
            raise RuntimeError(
                f"KataGo closed stdout / exited mid-task ({done}/{total} done)")
        if "moveInfos" in o and o.get("id") in meta:
            gid, ply = meta[o["id"]]
            rows.extend(rows_from_response(o, gid, ply))
        inflight -= 1; done += 1
    return rows


def annotate_one(task_path, out_path, eng, visits, window):
    """Annotate one task file with an already-running engine; idempotent skip."""
    if out_path.exists():
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    games = [json.loads(l) for l in open(task_path) if l.strip()]
    rows = annotate_pipelined(games, eng, visits, window=window)
    tmp = out_path.with_suffix(".part.parquet")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    tmp.rename(out_path)
    return len(rows)


def main():
    import glob
    ap = argparse.ArgumentParser()
    # single-task mode (back-compat, used by the equivalence test):
    ap.add_argument("--task")
    ap.add_argument("--out")
    # persistent batch mode: process many tasks with ONE long-lived engine
    # (no per-task KataGo reload, keeps the GPU batch warm). One worker handles
    # tasks[offset::stride] of --task-dir, so N workers = N stride/offset shards.
    ap.add_argument("--task-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default="annotate/search.cfg")
    ap.add_argument("--visits", type=int, default=200)
    ap.add_argument("--window", type=int, default=256)
    # A single KataGo/Metal process kept alive for hours leaks unified memory
    # steadily across hundreds of thousands of nn evals (buffers not released),
    # thrashing the machine into swap. Recycle the engine every N *annotated*
    # tasks to cap that growth while still amortizing reload over N tasks. 0
    # disables recycling (old single-engine behavior).
    ap.add_argument("--recycle-every", type=int, default=25)
    args = ap.parse_args()

    if args.task_dir:
        tasks = sorted(glob.glob(f"{args.task_dir}/task_*.jsonl"))[args.offset::args.stride]
        outd = Path(args.out_dir)
        eng = Engine(args.model, args.config)
        done = 0
        for t in tasks:
            op = outd / (Path(t).stem + ".parquet")
            n = annotate_one(Path(t), op, eng, args.visits, args.window)
            if n is not None:
                done += 1
                print(f"[off{args.offset}] {Path(t).name}: {n:,} rows ({done} done)", file=sys.stderr)
                # only count real work toward recycling; skipped (already-done)
                # shards on resume must not trigger a needless engine restart.
                if args.recycle_every and done % args.recycle_every == 0:
                    print(f"[off{args.offset}] recycling engine after {done} tasks",
                          file=sys.stderr)
                    eng.close()
                    eng = Engine(args.model, args.config)
        eng.close()
    else:
        assert args.task and args.out, "single mode needs --task and --out"
        eng = Engine(args.model, args.config)
        n = annotate_one(Path(args.task), Path(args.out), eng, args.visits, args.window)
        print(f"{args.task}: {'skip' if n is None else f'{n:,} rows'}", file=sys.stderr)
        eng.close()


if __name__ == "__main__":
    main()
