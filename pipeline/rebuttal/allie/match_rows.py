"""E4 step 3: map each eval row to (game, ply) in the fetched full games.

A candidate game matches a row if, replaying its SAN moves, the board before move `ply`
equals the row FEN (placement, side, castling, ep), the move played is the row's
target_move, and the mover is the row's player; among several such games the one whose
Elos and time control agree with the row wins. Writes matched.parquet (one line per
eval row: row_id into rows.parquet, game_id, ply, game Elos/time control) and
games_uci.parquet (game_id, white/black rating, tc, uci moves) for the scorer. Reads
games.ndjson + games_h3k.ndjson, and the hi3k row -> game id map from fetch_hi3k.py.

  python rebuttal/allie/match_rows.py
"""
import glob, json, os, sys
from collections import Counter

import chess, numpy as np, pandas as pd

RUN = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("RUN_ROOT", ".") + "/runs/allie"
rows = pd.read_parquet(f"{RUN}/rows.parquet", columns=["set", "player", "fen", "target_move", "ply", "elo_self", "elo_oppo",
                                                  "tc_base", "tc_inc", "game_ids"])
if os.path.exists(f"{RUN}/h3k_gids.parquet"):  # hi3k rows: ids found by fetch_hi3k.py
    h = pd.read_parquet(f"{RUN}/h3k_gids.parquet")
    rows.loc[h.row_id.values, "game_ids"] = h.game_id.values
games = {}
for l in (l for p in sorted(glob.glob(f"{RUN}/games*.ndjson")) for l in open(p)):
    g = json.loads(l)
    if g.get("variant") != "standard" or "initialFen" in g or "clock" not in g:
        continue
    b = chess.Board(); uci, fens = [], []
    try:
        for san in g.get("moves", "").split():
            fens.append(" ".join(b.fen().split()[:4]))
            m = b.parse_san(san); uci.append(m.uci()); b.push(m)
    except ValueError:
        continue
    P = g["players"]
    games[g["id"]] = dict(white=P["white"].get("user", {}).get("name", ""), black=P["black"].get("user", {}).get("name", ""),
                          welo=P["white"].get("rating"), belo=P["black"].get("rating"),
                          tc=f"{g['clock']['initial']}+{g['clock']['increment']}", uci=uci, fens=fens)
print(f"{len(games):,} parsed games", flush=True)

out, why = [], Counter()
for i, r in enumerate(rows.itertuples(index=False)):
    hits, k = [], int(r.ply)
    if not r.game_ids:
        why["no_gid"] += 1
    for gid in r.game_ids.split():
        g = games.get(gid)
        if g is None:
            why["game_not_fetched"] += 1; continue
        side, opp = ("white", "black") if k % 2 == 0 else ("black", "white")
        if (k < len(g["uci"]) and g["uci"][k] == r.target_move and g["fens"][k] == " ".join(r.fen.split()[:4])
                and g[side].lower() == r.player.lower()):
            # several games can share (player, ply, fen, move): prefer the one whose Elos and clock agree
            meta = (g["welo" if side == "white" else "belo"] == r.elo_self, g["welo" if opp == "white" else "belo"] == r.elo_oppo,
                    g["tc"] == f"{r.tc_base}+{r.tc_inc}")
            hits.append((sum(meta), gid, k, g["welo"], g["belo"], g["tc"]))
        else:
            why["mismatch"] += 1
    if hits:
        why[f"matched_{len(hits)}_games"] += 1
        out.append((i, *max(hits, key=lambda h: h[0])[1:]))
m = pd.DataFrame(out, columns=["row_id", "game_id", "ply", "welo", "belo", "tc"])
mr = rows.iloc[m.row_id.values]
m["elo_match"] = np.where(m.ply % 2 == 0, m.welo, m.belo) == mr.elo_self.values
m["tc_match"] = m.tc.values == (mr.tc_base.astype(str) + "+" + mr.tc_inc.astype(str)).values
m.to_parquet(f"{RUN}/matched.parquet", index=False)
used = sorted(set(m.game_id))
pd.DataFrame([{"game_id": k, "welo": games[k]["welo"], "belo": games[k]["belo"], "tc": games[k]["tc"],
               "uci": " ".join(games[k]["uci"])} for k in used]).to_parquet(f"{RUN}/games_uci.parquet", index=False)
rate = {s: round(float(np.isin(np.flatnonzero(rows.set.values == s), m.row_id.values).mean()), 4)
        for s in sorted(rows.set.unique())}
stats = {"rows": len(rows), "matched": len(m), "match_rate_by_set": rate, "games_used": len(used),
         "elo_match": round(float(m.elo_match.mean()), 4), "tc_match": round(float(m.tc_match.mean()), 4),
         "fail_reasons(candidate-level)": dict(why)}
json.dump(stats, open(f"{RUN}/match_stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
