"""Stage 3a: partition the annotation workload into many small, self-contained,
independent task shards for fault-tolerant Cloud Run fan-out.

Partition variables, outermost first (band is the processing order -- claim is
the headline, so it annotates first):
  band  ->  game-chunk  ->  one task file (JSONL, one game per line)

Each task file is fully self-contained (no shared state, no parquet access at
run time): every line carries a game's komi, its full GTP move list, and the
positions to annotate with their candidate move sets (top-k of the human prior
from the featurized npz). A worker needs only its one task file + a KataGo net.

Sizing: --games-per-task small enough that one task finishes in a few minutes
on a single vCPU (so retries are cheap and stragglers can't dominate), and far
more tasks than concurrent workers so the pool stays saturated. Only eval-side
and a capped train slice of the claim+mid bands are annotated (the bands that
get engine features); per-band caps bound the Cloud Run bill.

Emits data/annotate/tasks/<band>/task_<nnnn>.jsonl and a tasks_manifest.json
(the ledger the gather step checks completeness against).

  python annotate/make_tasks.py --bands claim mid --k 24 \
      --full data/positions/kgs2005 ... --feat data/feat --cap-train 400000
Run from go_pipeline/.
"""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path

import numpy as np
import pandas as pd

GTP_COLS = "ABCDEFGHJKLMNOPQRST"


def vocab_to_gtp(idx: int) -> str:
    if idx == 361:
        return "pass"
    r, c = 18 - (idx // 19), idx % 19      # inverse of featurizer's (18-row)*19+col
    return f"{GTP_COLS[c]}{r + 1}"


def rc_to_gtp(mv: str) -> str:
    if mv == "":
        return "pass"
    r, c = (int(x) for x in mv.split(","))
    return f"{GTP_COLS[c]}{r + 1}"


def load_full(full_dirs):
    moves, komi = {}, {}
    for d in full_dirs:
        for f in sorted(glob.glob(f"{d}/positions_*.parquet")):
            df = pd.read_parquet(f, columns=["game_id", "ply", "color", "move", "komi"])
            for gid, g in df.groupby("game_id", sort=False):
                g = g.sort_values("ply")
                moves[gid] = [[("B" if c == "b" else "W"), rc_to_gtp(m)]
                              for c, m in zip(g.color, g.move)]
                komi[gid] = float(g.komi.iloc[0])
    return moves, komi


def candidate_sets_from_feat(feat_dir, k):
    """(game_id, ply) -> [candidate GTP moves] = top-k human policy. game_id/ply
    are stored directly in the npz, so no select re-read is needed."""
    out = {}
    for f in sorted(glob.glob(f"{feat_dir}/positions_*.npz")):
        d = np.load(f, allow_pickle=False)
        pol = d["policy"].astype(np.float32)
        gids = d["game_id"]; plys = d["ply"]
        topk = np.argsort(-pol, 1)[:, :k]
        for row in range(len(gids)):
            out[(str(gids[row]), int(plys[row]))] = [vocab_to_gtp(int(i)) for i in topk[row]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bands", nargs="+", default=["claim", "mid"])
    ap.add_argument("--splits", nargs="+", default=["eval", "train"])
    ap.add_argument("--k", type=int, default=24)
    ap.add_argument("--full", nargs="+", required=True)
    ap.add_argument("--feat", default="data/feat")
    ap.add_argument("--feat-suffix", default="",
                    help="appended to {band}_{split} for the feat dir, e.g. _p0 "
                         "when featurization used the --parts subsample layout")
    ap.add_argument("--cap-train", type=int, default=400_000,
                    help="max annotated train decisions per band (eval uncapped)")
    ap.add_argument("--games-per-task", type=int, default=40)
    ap.add_argument("--out", default="data/annotate")
    args = ap.parse_args()

    moves, komi = load_full(args.full)
    out = Path(args.out); (out / "tasks").mkdir(parents=True, exist_ok=True)
    manifest = {"bands": {}, "k": args.k, "games_per_task": args.games_per_task}

    for band in args.bands:
        cand = {}
        for split in args.splits:
            fd = f"{args.feat}/{band}_{split}{args.feat_suffix}"
            if glob.glob(f"{fd}/positions_*.npz"):
                c = candidate_sets_from_feat(fd, args.k)
                if split == "train" and len(c) > args.cap_train:
                    keep = list(c)[:args.cap_train]
                    c = {kk: c[kk] for kk in keep}
                cand.update(c)
        # group positions by game
        by_game = {}
        for (gid, ply), cands in cand.items():
            by_game.setdefault(gid, []).append((ply, cands))
        games = [g for g in by_game if g in moves]
        (out / "tasks" / band).mkdir(parents=True, exist_ok=True)
        n_tasks = 0
        for i in range(0, len(games), args.games_per_task):
            chunk = games[i:i + args.games_per_task]
            tp = out / "tasks" / band / f"task_{n_tasks:04d}.jsonl"
            with open(tp, "w") as fh:
                for gid in chunk:
                    positions = [{"ply": ply, "candidates": cands}
                                 for ply, cands in sorted(by_game[gid])]
                    fh.write(json.dumps({"game_id": gid, "komi": komi[gid],
                                         "moves": moves[gid], "positions": positions}) + "\n")
            n_tasks += 1
        manifest["bands"][band] = {"n_games": len(games),
                                   "n_positions": sum(len(v) for v in by_game.values()),
                                   "n_tasks": n_tasks}
        print(f"{band}: {len(games):,} games, "
              f"{manifest['bands'][band]['n_positions']:,} positions, {n_tasks} tasks")

    json.dump(manifest, open(out / "tasks_manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
