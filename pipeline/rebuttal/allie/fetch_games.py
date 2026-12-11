"""E4 step 2: fetch the full games (SAN moves + %clk) of every candidate game id.

Lichess export-by-ids (POST /api/games/export/_ids, 300 ids per request, ndjson, clocks=true),
one request at a time, 60 s back-off on 429. Resumable: ids already in games.ndjson (or
listed as missing) are skipped. Run on the login node (compute nodes may lack egress).

  python rebuttal/allie/fetch_games.py [rows.parquet] [games.ndjson]
"""
import json, os, sys, time

import pandas as pd, requests

RUN = os.environ.get("RUN_ROOT", ".") + "/runs/allie"
ROWS = sys.argv[1] if len(sys.argv) > 1 else f"{RUN}/rows.parquet"
OUT = sys.argv[2] if len(sys.argv) > 2 else f"{RUN}/games.ndjson"
MISS = OUT.replace(".ndjson", "_missing.txt")
URL = "https://lichess.org/api/games/export/_ids"
PARAMS = {"moves": "true", "clocks": "true", "tags": "true", "evals": "false", "opening": "false"}

ids = sorted({g for s in pd.read_parquet(ROWS, columns=["game_ids"]).game_ids for g in s.split()})
have = set()
for p in (OUT, MISS):
    if os.path.exists(p):
        have |= {json.loads(l)["id"] if p == OUT else l.strip() for l in open(p) if l.strip()}
todo = [g for g in ids if g not in have]
print(f"{len(ids):,} ids, {len(have):,} done, {len(todo):,} to fetch", flush=True)
s = requests.Session(); s.headers["Accept"] = "application/x-ndjson"
t0 = time.time()
for i in range(0, len(todo), 300):
    chunk = todo[i:i + 300]
    while True:
        try:
            r = s.post(URL, params=PARAMS, data=",".join(chunk), timeout=300)
        except requests.RequestException as e:
            print("net error", e, flush=True); time.sleep(30); continue
        if r.status_code == 429:
            print("429, sleeping 60 s", flush=True); time.sleep(60); continue
        r.raise_for_status(); break
    got = [json.loads(l) for l in r.text.splitlines() if l.strip()]
    with open(OUT, "a") as f:
        for g in got:
            f.write(json.dumps(g) + "\n")
    miss = set(chunk) - {g["id"] for g in got}
    if miss:
        with open(MISS, "a") as f:
            f.write("".join(m + "\n" for m in sorted(miss)))
    if i // 300 % 10 == 0:
        print(f"{i + len(chunk):,}/{len(todo):,} fetched, {len(miss)} missing in last batch, "
              f"{time.time() - t0:.0f}s", flush=True)
print("done", flush=True)
