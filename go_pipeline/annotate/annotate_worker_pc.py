"""Per-candidate annotation: instead of ONE allowMoves query per position that
lets PUCT distribute a fixed visit budget across the k candidates (starving the
tail -- only ~8/24 ever get visited), issue ONE query PER CANDIDATE that forces
the root to that single move (allowMoves=[c], untilDepth 1) and searches it with
a FIXED per-candidate visit budget. Every candidate therefore gets a uniform,
fully-searched evaluation -- the clean "fully search the top-k" the pro
experiment needs (sharp winrate/scoreLead on all k, not a noisy PUCT tail).

Emits the SAME schema as annotate_worker.py (game_id, ply, cand_vocab, winrate,
score_lead, lead_loss, search_order, visit_share, is_search_top1) so the rest of
the pipeline (gather.py, build_rerank_cache.py) is unchanged. Reuses the
pipelined, memory-recycling Engine from annotate_worker.

  python annotate/annotate_worker_pc.py --task-dir data/annotate_pro/tasks/pro \
      --out-dir data/annotate_pro/out/pro --model <oracle> --config <cfg> \
      --cand-visits 150 --stride 2 --offset 0
"""
from __future__ import annotations
import argparse, json, queue, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "annotate"); sys.path.insert(0, ".")
from annotate.annotate_worker import Engine, gtp_to_vocab  # reuse pipelined engine + vocab map


def build_queries_pc(game, cand_visits):
    """One query per (position, candidate): force that single move at root and
    search it with `cand_visits`. Returns [(qid, (gid, ply, cand_gtp), query)] and
    a per-position expected-candidate count."""
    moves = game["moves"]; nm = len(moves)
    qs = []; expected = {}
    for p in game["positions"]:
        t = p["ply"]
        if t >= nm:                                  # terminal-position guard (see annotate_worker)
            continue
        mover = "B" if moves[t][0] == "B" else "W"
        cands = p["candidates"]
        expected[(game["game_id"], t)] = len(cands)
        for c in cands:
            qid = f"{game['game_id']}__{t}__{c}"
            qs.append((qid, (game["game_id"], t, c), {
                "id": qid, "moves": moves, "rules": "japanese", "komi": game["komi"],
                "boardXSize": 19, "boardYSize": 19, "analyzeTurns": [t], "maxVisits": cand_visits,
                "allowMoves": [{"player": mover, "moves": [c], "untilDepth": 1}],
                "includePolicy": False}))
    return qs, expected


def rows_from_positions(results, expected):
    """results[(gid,ply)] = {cand_gtp: (winrate, scoreLead, visits)}. Compute the
    per-candidate features once a position has all its candidates."""
    rows = []
    for (gid, ply), cand_map in results.items():
        if len(cand_map) == 0:
            continue
        items = list(cand_map.items())                          # [(gtp,(wr,lead,visits))]
        best_lead = max(v[1] for _, v in items)
        order = sorted(range(len(items)), key=lambda i: -items[i][1][1])  # rank by scoreLead desc
        rank_of = {i: r for r, i in enumerate(order)}
        tot = sum(v[2] for _, v in items) or 1
        for i, (gtp, (wr, lead, visits)) in enumerate(items):
            rows.append({
                "game_id": gid, "ply": ply, "cand_vocab": gtp_to_vocab(gtp),
                "winrate": wr, "score_lead": lead, "lead_loss": best_lead - lead,
                "search_order": rank_of[i], "visit_share": visits / tot,
                "is_search_top1": int(rank_of[i] == 0)})
    return rows


def annotate_task_pc(games, eng, cand_visits, window):
    all_q = []; expected = {}
    for g in games:
        qs, exp = build_queries_pc(g, cand_visits)
        all_q.extend(qs); expected.update(exp)
    meta = {qid: key for qid, key, _ in all_q}
    results = {k: {} for k in expected}                          # (gid,ply) -> {cand: (wr,lead,visits)}
    total = len(all_q); done = 0; i = 0; inflight = 0
    while done < total:
        while inflight < window and i < total:
            eng.submit(all_q[i][2]); inflight += 1; i += 1
        try:
            o = eng.read_one(timeout=600)
        except queue.Empty:
            raise RuntimeError(f"KataGo produced no response for 600s ({done}/{total} done) -- wedged")
        if o is None:
            raise RuntimeError(f"KataGo closed stdout / exited mid-task ({done}/{total} done)")
        if "moveInfos" in o and o.get("id") in meta:
            gid, ply, c = meta[o["id"]]
            mis = o["moveInfos"]
            if mis:                                              # the single forced candidate
                mi = mis[0]
                results[(gid, ply)][c] = (mi["winrate"], mi["scoreLead"], mi["visits"])
            inflight -= 1; done += 1
        else:
            inflight -= 1; done += 1
    return rows_from_positions(results, expected)


def annotate_one(task_path, out_path, eng, cand_visits, window):
    if out_path.exists():
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    games = [json.loads(l) for l in open(task_path) if l.strip()]
    rows = annotate_task_pc(games, eng, cand_visits, window)
    tmp = out_path.with_suffix(".part.parquet")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    tmp.rename(out_path)
    return len(rows)


def main():
    import glob
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default="annotate/search.cfg")
    ap.add_argument("--cand-visits", type=int, default=150, help="visits per candidate (uniform)")
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--recycle-every", type=int, default=25)
    args = ap.parse_args()

    tasks = sorted(glob.glob(f"{args.task_dir}/task_*.jsonl"))[args.offset::args.stride]
    outd = Path(args.out_dir)
    eng = Engine(args.model, args.config)
    done = 0
    for t in tasks:
        op = outd / (Path(t).stem + ".parquet")
        n = annotate_one(Path(t), op, eng, args.cand_visits, args.window)
        if n is not None:
            done += 1
            print(f"[off{args.offset}] {Path(t).name}: {n:,} rows ({done} done)", file=sys.stderr)
            if args.recycle_every and done % args.recycle_every == 0:
                print(f"[off{args.offset}] recycling engine after {done} tasks", file=sys.stderr)
                eng.close(); eng = Engine(args.model, args.config)
    eng.close()


if __name__ == "__main__":
    main()
