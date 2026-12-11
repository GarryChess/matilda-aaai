"""Search-allocation probe: measured wall-clock cost of the Lc0 node budgets (100 / 800 / 3,200 /
12,800 nodes), relative to 800 nodes.

Sample: seeded strict-clean style_query rows at 2800+ (the rows the Lc0 ladder is fitted on).
Each position is searched as in the Lc0 frontier worker (rebuttal/lc0/lc0_worker.py, which calls
the July worker's analyse_row): root_moves = the prior's 16 candidates, multipv = their number,
Limit(nodes=N), Threads=1, July backend options (blas, minibatch 7, no task workers), the July
network (t1-256x10-distilled-swa-2432500). Each budget runs in its own fresh engine process,
positions in sequence. Absolute times are hardware-specific (recorded); ratios to 800 nodes are
what the allocation uses. Bootstrap over positions: 2,000 resamples, seed 23.

  .venv/bin/python eval/measure_lc0_cost.py --net <net.pb.gz> [--n 300]
Writes data/camera/analysis/search_alloc_lc0_cost.json.

Feeds: technical supplement, "Search-allocation probe" (numbers.json section search_alloc ->
\\NSearchAlloc... macros; figure cam_search_alloc). Reproduction: release/reproduce/search_alloc.md.
Superseded for the paper by eval/alloc_cost_{prep,task,collect}.py on the cluster (Lc0 0.31.2 container,
blas, 300 positions); kept as the single-machine variant.
"""
from __future__ import annotations

import argparse, json, platform, time
from concurrent.futures import ProcessPoolExecutor

import chess, chess.engine
import numpy as np, pandas as pd
import sys
sys.path.insert(0, "lib")
from move_vocab import ALL_MOVES, mirror_uci

BUDGETS = (100, 800, 3200, 12800)
OUT = "data/camera/analysis/search_alloc_lc0_cost.json"


def sample(n):
    r = pd.read_parquet("data/camera/benchmark/rows.parquet", columns=["split", "shard", "row", "keep_v2", "elo_self"])
    r = r[(r["split"] == "style_query") & r["keep_v2"] & (r["elo_self"] >= 2800)].reset_index(drop=True)
    s = r.iloc[np.random.RandomState(0).choice(len(r), size=n, replace=False)]
    jobs = []
    for shard, g in s.groupby("shard", observed=True):
        stem = str(shard).split("__")[1].replace(".npz", "")
        ix = g["row"].values
        fens = pd.read_parquet(f"data/positions/style_query_tc/{stem}.parquet", columns=["fen"])["fen"].values[ix]
        z = np.load(f"data/movehead_cache/style_query/{shard}")
        for f, c, v in zip(fens, z["cand_idx"][ix], z["cand_valid"][ix]):
            b = chess.Board(f); mv = []
            for idx, ok in zip(c, v):
                if ok:
                    u = ALL_MOVES[int(idx)]
                    m = chess.Move.from_uci(u if b.turn else mirror_uci(u))
                    if b.is_legal(m):
                        mv.append(m)
            if mv:
                jobs.append((f, mv))
    return jobs


def run(args):
    nodes, jobs, net = args
    eng = chess.engine.SimpleEngine.popen_uci(["lc0", f"--weights={net}", "--backend=blas",
                                               "--minibatch-size=7", "--task-workers=0"])
    eng.configure({"Threads": 1})
    ts = []
    for fen, mv in jobs:
        b = chess.Board(fen)
        t0 = time.perf_counter()
        eng.analyse(b, chess.engine.Limit(nodes=nodes), root_moves=mv, multipv=len(mv))
        ts.append(time.perf_counter() - t0)
    name = str(eng.id.get("name", "lc0")); eng.quit()
    return nodes, ts, name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    jobs = sample(a.n)
    print(f"{len(jobs)} positions", flush=True)
    with ProcessPoolExecutor(len(BUDGETS)) as ex:
        res = {nb: (np.array(ts), nm) for nb, ts, nm in ex.map(run, [(nb, jobs, a.net) for nb in BUDGETS])}
    rng = np.random.default_rng(23)
    B = [rng.integers(0, len(jobs), len(jobs)) for _ in range(2000)]
    ref = res[800][0]
    out = {"n": len(jobs), "engine": res[800][1], "hardware": platform.platform() + " / " + platform.processor(),
           "settings": "root_moves = 16 candidates, multipv = their number, Limit(nodes), Threads 1, blas, minibatch 7, task-workers 0, fresh process per budget (budgets run concurrently)",
           "cost": {}}
    for nb in BUDGETS:
        t = res[nb][0]
        r = [t[b].mean() / ref[b].mean() for b in B]
        out["cost"][str(nb)] = {"mean_s": round(float(t.mean()), 4), "rel_cost": round(float(t.mean() / ref.mean()), 4),
                                "rel_cost_ci95": [round(float(np.percentile(r, 2.5)), 4), round(float(np.percentile(r, 97.5)), 4)]}
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
