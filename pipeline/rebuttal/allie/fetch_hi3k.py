"""E4 step 2b: game ids for the hi3k_query rows (the hi3k tranche has no gid re-extraction).

For every player with clean hi3k rows, stream their rated blitz+rapid games over the tranche
window (2023-01-01 .. 2025-06-01) from the Lichess user export (ndjson, clocks=true, one
stream at a time, 60 s back-off on 429), and keep each game in which some row of that player
occurs at (ply, fen, move). Matching games go to games_h3k.ndjson (its own file, so it can run
alongside fetch_games.py); the row -> game_ids map goes to h3k_gids.parquet. Resumable per player.

  python rebuttal/allie/fetch_hi3k.py
"""
import json, os, sys, time
from collections import defaultdict
from datetime import datetime, timezone

import chess, pandas as pd, requests

RUN = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("RUN_ROOT", ".") + "/runs/allie"
T0, T1 = (int(datetime(*d, tzinfo=timezone.utc).timestamp() * 1000) for d in ((2023, 1, 1), (2025, 6, 1)))
rows = pd.read_parquet(f"{RUN}/rows.parquet", columns=["set", "player", "fen", "target_move", "ply"])
rows = rows[rows.set == "h3k"]
want = defaultdict(lambda: defaultdict(list))  # player -> (ply, fen4, move) -> row ids
for rid, r in zip(rows.index, rows.itertuples(index=False)):
    want[r.player][(int(r.ply), " ".join(r.fen.split()[:4]), r.target_move)].append(rid)
DONE, MAP, GAMES = f"{RUN}/h3k_players_done.txt", f"{RUN}/h3k_map.ndjson", f"{RUN}/games_h3k.ndjson"
done = set(open(DONE).read().split("\n")) if os.path.exists(DONE) else set()
have = {json.loads(l)["id"] for l in open(GAMES)} if os.path.exists(GAMES) else set()
s = requests.Session(); s.headers["Accept"] = "application/x-ndjson"
for p in sorted(want, key=lambda p: -sum(map(len, want[p].values()))):
    if p in done:
        continue
    t0, n, kept = time.time(), 0, 0
    while True:
        try:
            r = s.get(f"https://lichess.org/api/games/user/{p}", stream=True, timeout=600,
                      params={"since": T0, "until": T1, "rated": "true", "perfType": "blitz,rapid",
                              "moves": "true", "clocks": "true", "tags": "true", "evals": "false", "opening": "false"})
            if r.status_code == 429:
                print("429, sleeping 60 s", flush=True); time.sleep(60); continue
            if r.status_code == 404:  # account gone since the mask snapshot
                print(p, "404 (no such user now), skipped", flush=True); gm, mp = [], []; break
            r.raise_for_status()
            gm, mp = [], []
            for l in r.iter_lines():
                if not l:
                    continue
                g = json.loads(l); n += 1
                if g.get("variant") != "standard" or "initialFen" in g:
                    continue
                me = "white" if g["players"]["white"].get("user", {}).get("name", "").lower() == p.lower() else "black"
                b = chess.Board(); hits = []
                try:
                    for k, san in enumerate(g.get("moves", "").split()):
                        mv = b.parse_san(san)
                        if (k % 2 == 0) == (me == "white"):
                            hits += want[p].get((k, " ".join(b.fen().split()[:4]), mv.uci()), [])
                        b.push(mv)
                except ValueError:
                    continue
                if hits:
                    kept += 1; mp += [(int(h), g["id"]) for h in hits]
                    if g["id"] not in have:
                        gm.append(g); have.add(g["id"])
            break
        except requests.RequestException as e:
            print(p, "net error, retrying player:", e, flush=True); time.sleep(30); n, kept = 0, 0
    with open(GAMES, "a") as f:
        f.write("".join(json.dumps(g) + "\n" for g in gm))
    with open(MAP, "a") as f:
        f.write("".join(json.dumps(x) + "\n" for x in mp))
    with open(DONE, "a") as f:
        f.write(p + "\n")
    print(f"{p}: {n} games streamed, {kept} with rows, {len(mp)}/{sum(map(len, want[p].values()))} rows, "
          f"{time.time() - t0:.0f}s", flush=True)
mp = pd.read_json(MAP, lines=True, orient="values") if os.path.exists(MAP) else pd.DataFrame(columns=[0, 1])
mp.columns = ["row_id", "game_id"]
mp.groupby("row_id").game_id.apply(lambda s: " ".join(sorted(set(s)))).reset_index().to_parquet(f"{RUN}/h3k_gids.parquet")
print("done", flush=True)
