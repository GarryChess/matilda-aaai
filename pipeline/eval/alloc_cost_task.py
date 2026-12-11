"""Search-allocation probe, cost measurement step 2: time one chunk of the sampled positions under
every search setting, each setting in its own fresh engine process, positions in sequence, all on
the same core (so per-position cost ratios are hardware-paired).

  stockfish  root_moves = the prior's top k candidates (k = 1, 2, 4, 8, 16), multipv = k,
             Limit(depth=14, time=10s), Threads 1, Hash 192 MB (the annotation settings); the
             16-candidate search runs twice (fresh processes) to measure run-to-run variation
  lc0        root_moves = all candidates, multipv = their number, Limit(nodes = 100 / 800 / 3,200 /
             12,800), Threads 1, the July network and blas backend (LC0_CMD)

  python eval/alloc_cost_task.py {sf|lc0} JOBS_JSON CHUNK NCHUNK OUT_JSON
Needs only python-chess (runs inside the Lc0 container). ENGINE_CMD / LC0_CMD give the binaries.

Feeds: technical supplement, "Search-allocation probe" (numbers.json section search_alloc ->
\\NSearchAlloc... macros; figure cam_search_alloc). Reproduction: release/reproduce/search_alloc.md.
"""
import json, os, platform, shlex, sys, time

import chess, chess.engine

eng_kind, jobs_path, i, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
if os.path.exists(out):
    sys.exit(0)
P = json.load(open(jobs_path))["positions"]
P = P[:1000] if eng_kind == "sf" else P[:300]
mine = list(range(i, len(P), n))
res = {"engine": eng_kind, "positions": mine, "host": platform.node(), "times": {}, "results": {}}
if eng_kind == "sf":
    cmd = shlex.split(os.environ["ENGINE_CMD"]); settings = [("k1", 1), ("k2", 2), ("k4", 4), ("k8", 8), ("k16", 16), ("k16_repeat", 16)]
else:
    cmd = shlex.split(os.environ["LC0_CMD"]); settings = [(f"n{b}", b) for b in (100, 800, 3200, 12800)]
for tag, v in settings:
    e = chess.engine.SimpleEngine.popen_uci(cmd)
    e.configure({"Threads": 1, **({"Hash": 192} if eng_kind == "sf" else {})})
    res["engine_name"] = str(e.id.get("name", eng_kind))
    ts, rs = [], []
    for j in mine:
        fen, ucis = P[j]
        b = chess.Board(fen)
        mv = [chess.Move.from_uci(u) for u in ucis]
        mv = mv[:v] if eng_kind == "sf" else mv
        lim = chess.engine.Limit(depth=14, time=10.0) if eng_kind == "sf" else chess.engine.Limit(nodes=v)
        t0 = time.perf_counter()
        info = e.analyse(b, lim, root_moves=mv, multipv=len(mv))
        ts.append(time.perf_counter() - t0)
        info = info if isinstance(info, list) else [info]
        rs.append([[x["pv"][0].uci(), x["score"].pov(b.turn).score(mate_score=32000)] for x in info if x.get("pv")])
    e.quit()
    res["times"][tag] = ts
    if eng_kind == "sf" and tag.startswith("k16"):
        res["results"][tag] = rs
json.dump(res, open(out + ".tmp", "w")); os.replace(out + ".tmp", out)
