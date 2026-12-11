"""Search-allocation probe, cost measurement step 3: pool the timing chunks into relative costs.

Stockfish: cost of searching the top k candidates relative to all 16 (mean time ratio), paired
bootstrap CI over positions (2,000 resamples, seed 23); run-to-run variation = share of positions
whose 16-candidate results (moves and scores) differ between two fresh processes, and the time
ratio between the two runs. Lc0: cost of each node budget relative to 800 nodes, same bootstrap.

  python eval/alloc_cost_collect.py CHUNK_DIR CAMERA_DIR
Writes CAMERA_DIR/analysis/search_alloc_cost.json and search_alloc_lc0_cost.json.

Feeds: technical supplement, "Search-allocation probe" (numbers.json section search_alloc ->
\\NSearchAlloc... macros; figure cam_search_alloc). Reproduction: release/reproduce/search_alloc.md.
"""
import glob, json, sys

import numpy as np

d, cam = sys.argv[1:3]
rng = np.random.default_rng(23)


def rel(T, ref, keys):
    B = [rng.integers(0, len(ref), len(ref)) for _ in range(2000)]
    out = {}
    for k in keys:
        t = T[k]
        r = [t[b].mean() / ref[b].mean() for b in B]
        out[k] = {"mean_s": round(float(t.mean()), 4), "rel_cost": round(float(t.mean() / ref.mean()), 4),
                  "rel_cost_ci95": [round(float(np.percentile(r, 2.5)), 4), round(float(np.percentile(r, 97.5)), 4)]}
    return out


for kind, fn, ref_key, keys in (("sf", "search_alloc_cost.json", "k16", ["k1", "k2", "k4", "k8", "k16"]),
                                ("lc0", "search_alloc_lc0_cost.json", "n800", ["n100", "n800", "n3200", "n12800"])):
    C = [json.load(open(f)) for f in sorted(glob.glob(f"{d}/{kind}_*.json"))]
    if not C:
        print(kind, "no chunks"); continue
    T = {k: np.concatenate([np.asarray(c["times"][k]) for c in C]) for k in C[0]["times"]}
    out = {"n": int(len(T[ref_key])), "chunks": len(C), "engine": C[0].get("engine_name"),
           "hosts": sorted({c["host"] for c in C}),
           "cost": {k.lstrip("kn"): v for k, v in rel(T, T[ref_key], keys).items()}}
    if kind == "sf":
        a = [x for c in C for x in c["results"]["k16"]]; b = [x for c in C for x in c["results"]["k16_repeat"]]
        out["noise"] = {"identical_results_pct": round(100 * float(np.mean([x == y for x, y in zip(a, b)])), 2),
                        "time_repeat_ratio": round(float(T["k16_repeat"].mean() / T["k16"].mean()), 4)}
        out["settings"] = "depth 14 / 10 s cap, root_moves = top-k candidates, multipv = k, Threads 1, Hash 192 MB; fresh process per setting; settings paired per position on one core"
    else:
        out["settings"] = "root_moves = all candidates, multipv = their number, Limit(nodes), Threads 1, July network, blas backend; fresh process per budget; budgets paired per position on one core"
    json.dump(out, open(f"{cam}/analysis/{fn}", "w"), indent=1)
    print(kind, json.dumps(out["cost"]))
