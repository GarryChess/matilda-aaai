"""Search-allocation probe, stage 0 (the cost pin): measure the wall-clock
cost of the two annotation settings empirically, on a seeded sample of the
probe's own rows, with the EXACT production worker configuration
(sf_annotate_worker.py: analyse with Limit(depth, time), root_moves = the 16
Maia-3 candidates, multipv, Threads=1, Hash=192MB).

Timing hygiene: the d14 pass and the d21 pass run in SEPARATE engine
processes so the deeper pass cannot inherit the shallow pass's transposition
table; within a pass, positions share one engine sequentially -- exactly how
the production workers ran. Only timings are kept (the cp outputs are
discarded); this is a cost measurement, not new annotation data. Absolute
seconds are hardware-specific (recorded); the RATIO is the quantity the
Pareto figure consumes, and it is first-order hardware-independent.

  .venv/bin/python eval/measure_search_cost.py [--n 300]

Writes data/movehead_cache/search_cost_receipt.json.
"""
from __future__ import annotations
import argparse, glob, json, platform, time

import chess
import chess.engine
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, "lib")
from move_vocab import ALL_MOVES, mirror_uci

EVAL_DIRS = {"style_query": "style_query_tc", "style_heldout": "style_heldout_tc",
             "hi2800_query": "hi2800_query", "hi2800_heldout": "hi2800_heldout"}
SF = "/opt/homebrew/bin/stockfish"
ARMS = [("d14", 14, 10.0), ("d21", 21, 30.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--sf", default=SF)
    args = ap.parse_args()

    df = pd.read_parquet("data/movehead_cache/search_policy_rows.parquet",
                         columns=["src_dir", "shard", "row"])
    rng = np.random.RandomState(0)
    sample = df.iloc[rng.choice(len(df), size=args.n, replace=False)]

    # FEN + candidate UCIs per sampled row
    jobs = []
    for (d_, stem), grp in sample.groupby(["src_dir", "shard"]):
        ix = grp.row.values
        fens = pd.read_parquet(f"data/positions/{EVAL_DIRS[d_]}/{stem}.parquet",
                               columns=["fen"]).fen.values[ix]
        z = np.load(glob.glob(f"data/movehead_cache/{d_}/*__{stem}.npz")[0])
        ci, cv = z["cand_idx"][ix], z["cand_valid"][ix]
        for f, c, v in zip(fens, ci, cv):
            board = chess.Board(f)
            ucis = []
            for idx, valid in zip(c, v):
                if not valid:
                    continue
                u = ALL_MOVES[int(idx)]
                if not board.turn:            # vocab is side-to-move frame
                    u = mirror_uci(u)
                mv = chess.Move.from_uci(u)
                if board.is_legal(mv):
                    ucis.append(mv)
            if ucis:
                jobs.append((f, ucis))
    print(f"{len(jobs)} sampled positions", flush=True)

    times = {}
    with open(args.sf, "rb"):
        pass
    for tag, depth, cap in ARMS:
        eng = chess.engine.SimpleEngine.popen_uci(args.sf)
        eng.configure({"Threads": 1, "Hash": 192})
        sfname = str(eng.id.get("name", "stockfish"))
        ts, depths = [], []
        for i, (fen, moves) in enumerate(jobs):
            board = chess.Board(fen)
            t0 = time.perf_counter()
            infos = eng.analyse(board, chess.engine.Limit(depth=depth, time=cap),
                                root_moves=moves, multipv=len(moves))
            ts.append(time.perf_counter() - t0)
            if isinstance(infos, dict):
                infos = [infos]
            depths.append(max(i.get("depth", 0) for i in infos))
            if (i + 1) % 50 == 0:
                print(f"[{tag}] {i+1}/{len(jobs)}  mean {np.mean(ts):.2f}s", flush=True)
        eng.quit()
        times[tag] = {"per_search_s": ts, "depths": depths}
        print(f"[{tag}] mean {np.mean(ts):.2f}s median {np.median(ts):.2f}s "
              f"p90 {np.percentile(ts, 90):.2f}s cap-bound {np.mean(np.array(ts) > cap*0.98):.1%}", flush=True)

    t14 = np.array(times["d14"]["per_search_s"]); t21 = np.array(times["d21"]["per_search_s"])
    rng2 = np.random.default_rng(23)
    ratios = [t21[i].mean() / t14[i].mean()
              for i in (rng2.integers(0, len(t14), len(t14)) for _ in range(2000))]
    out = {"n": len(jobs), "sf": sfname, "config": {"Threads": 1, "Hash_MB": 192,
           "d14": "depth 14 / 10s", "d21": "depth 21 / 30s",
           "root_moves": "the 16 Maia-3 candidates", "multipv": "n_candidates"},
           "hardware": platform.platform() + " / " + platform.processor(),
           "d14_s": {"mean": round(float(t14.mean()), 3), "median": round(float(np.median(t14)), 3),
                     "p90": round(float(np.percentile(t14, 90)), 3)},
           "d21_s": {"mean": round(float(t21.mean()), 3), "median": round(float(np.median(t21)), 3),
                     "p90": round(float(np.percentile(t21, 90)), 3),
                     "cap_bound_pct": round(float(100 * (t21 > 29.4).mean()), 1)},
           "ratio_mean": round(float(t21.mean() / t14.mean()), 2),
           "ratio_ci95": [round(float(np.percentile(ratios, 2.5)), 2),
                          round(float(np.percentile(ratios, 97.5)), 2)],
           "d21_reached": {str(d): int((np.array(times["d21"]["depths"]) == d).sum())
                           for d in sorted(set(times["d21"]["depths"]))},
           "note": "paired sample; ratio is the Pareto figure's cost unit; seeds: sample RandomState(0), bootstrap 23"}
    json.dump(out, open("data/movehead_cache/search_cost_receipt.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ()}, indent=1))
    print("SEARCH COST RECEIPT DONE", flush=True)


if __name__ == "__main__":
    main()
