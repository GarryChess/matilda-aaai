"""Search-allocation probe: measured cost of searching only the prior's top-k candidates, and
run-to-run search noise.

On a seeded sample of hi2800_query evaluation rows (strict v2 masks), each position is searched
with the production annotation settings (sf_annotate_worker.py: Limit(depth=14, time=10s),
root_moves = the candidates searched, multipv = their number, Threads=1, Hash=192MB) restricted
to the prior's top k candidates, k = 1, 2, 4, 8, 16. Each k runs in its own fresh engine
process, positions in sequence, as the production workers did. Cost is reported in units of the
full 16-candidate search (the main table's setting): mean time(k) / mean time(16), with a
paired player-free bootstrap CI over positions (2,000 resamples, seed 23).

Noise: the 16-candidate pass is run twice in separate fresh processes; the share of positions
whose scores or ranks differ between the two runs bounds run-to-run search noise.

Engine: the local Stockfish binary (its version is recorded; the annotations used 17.1 -- only
cost ratios are used, and those are first-order version-independent).

  .venv/bin/python eval/measure_topk_cost.py [--n 1000] [--procs 6]
Writes data/camera/analysis/search_alloc_cost.json.

Feeds: technical supplement, "Search-allocation probe" (numbers.json section search_alloc ->
\\NSearchAlloc... macros; figure cam_search_alloc). Reproduction: release/reproduce/search_alloc.md.
Superseded for the paper by the cluster tasks eval/alloc_cost_{prep,task,collect}.py (Stockfish 17.1,
1,000 positions); kept as the single-machine variant.
"""
from __future__ import annotations

import argparse, glob, json, platform, time
from concurrent.futures import ProcessPoolExecutor

import chess, chess.engine
import numpy as np, pandas as pd
import sys
sys.path.insert(0, "lib")
from move_vocab import ALL_MOVES, mirror_uci

SF = "/opt/homebrew/bin/stockfish"
KS = (1, 2, 4, 8, 16)
OUT = "data/camera/analysis/search_alloc_cost.json"


def sample(n):
    r = pd.read_parquet("data/camera/benchmark/rows.parquet", columns=["split", "shard", "row", "keep_v2"])
    r = r[(r["split"] == "hi2800_query") & r["keep_v2"]].reset_index(drop=True)
    s = r.iloc[np.random.RandomState(0).choice(len(r), size=n, replace=False)]
    jobs = []
    for shard, g in s.groupby("shard", observed=True):
        stem = str(shard).split("__")[1].replace(".npz", "")
        ix = g["row"].values
        fens = pd.read_parquet(f"data/positions/hi2800_query/{stem}.parquet", columns=["fen"])["fen"].values[ix]
        z = np.load(f"data/movehead_cache/hi2800_query/{shard}")
        for f, c, v in zip(fens, z["cand_idx"][ix], z["cand_valid"][ix]):
            board = chess.Board(f); mv = []
            for idx, ok in zip(c, v):  # candidates are stored in the prior's order
                if not ok:
                    continue
                u = ALL_MOVES[int(idx)]
                if not board.turn:
                    u = mirror_uci(u)
                m = chess.Move.from_uci(u)
                if board.is_legal(m):
                    mv.append(m)
            if mv:
                jobs.append((f, mv))
    return jobs


def run(args):
    tag, k, jobs = args
    eng = chess.engine.SimpleEngine.popen_uci(SF)
    eng.configure({"Threads": 1, "Hash": 192})
    name = str(eng.id.get("name", "stockfish"))
    ts, res = [], []
    for fen, mv in jobs:
        moves = mv[:k]
        b = chess.Board(fen)
        t0 = time.perf_counter()
        infos = eng.analyse(b, chess.engine.Limit(depth=14, time=10.0), root_moves=moves, multipv=len(moves))
        ts.append(time.perf_counter() - t0)
        infos = infos if isinstance(infos, list) else [infos]
        res.append([(i["pv"][0].uci(), i["score"].pov(b.turn).score(mate_score=32000)) for i in infos if i.get("pv")])
    eng.quit()
    return tag, k, ts, res, name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    jobs = sample(a.n)
    print(f"{len(jobs)} positions", flush=True)
    tasks = [(f"k{k}", k, jobs) for k in KS] + [("k16_repeat", 16, jobs)]
    with ProcessPoolExecutor(a.procs) as ex:
        out = {t: (k, ts, res, nm) for t, k, ts, res, nm in ex.map(run, tasks)}
    T = {t: np.array(v[1]) for t, v in out.items()}
    rng = np.random.default_rng(23)
    B = [rng.integers(0, len(jobs), len(jobs)) for _ in range(2000)]
    cost = {}
    for k in KS:
        t = T[f"k{k}"]; r = [t[b].mean() / T["k16"][b].mean() for b in B]
        cost[str(k)] = {"mean_s": round(float(t.mean()), 4), "rel_cost": round(float(t.mean() / T["k16"].mean()), 4),
                        "rel_cost_ci95": [round(float(np.percentile(r, 2.5)), 4), round(float(np.percentile(r, 97.5)), 4)]}
    a1, a2 = out["k16"][2], out["k16_repeat"][2]
    same = np.mean([x == y for x, y in zip(a1, a2)])
    t16, t16r = T["k16"], T["k16_repeat"]
    res = {"n": len(jobs), "engine": out["k16"][3], "hardware": platform.platform() + " / " + platform.processor(),
           "settings": "depth 14 / 10s cap, root_moves = top-k candidates, multipv = k, Threads 1, Hash 192MB, fresh process per k",
           "concurrency": f"{a.procs} engine processes in parallel (one per k)",
           "cost": cost,
           "noise": {"identical_results_pct": round(100 * float(same), 2),
                     "time_repeat_ratio": round(float(t16r.mean() / t16.mean()), 4)},
           "sample": "hi2800_query strict-clean rows, RandomState(0); bootstrap seed 23, 2000 resamples"}
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
