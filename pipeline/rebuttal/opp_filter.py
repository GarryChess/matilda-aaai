"""E0c: drop rows whose OPPONENT is a BOT, TOS-flagged, closed/disabled or missing
account, then recompute the gain over Maia-3 per band (player-bootstrap CIs).

Rows -> games come from the Allie matching (runs/allie/allie_rows.parquet: split, shard_file,
row, player, game_id; style_query 2800+, all hi2800_query, a 50k 2500-2800 sample); opponents
from the fetched games (runs/allie/games.ndjson). Opponent status: the Oct users snapshot,
plus a users-API lookup (same fields as requery_accounts.py) for opponents not in it.

  python rebuttal/opp_filter.py fetch                       # login node (network)
  python rebuttal/opp_filter.py score <dump.npz> [...]      # any per-row eval dumps
"""
import json, os, subprocess, sys, time

import numpy as np, pandas as pd

R = os.environ.get("RUN_ROOT", ".")
USERS = json.load(open("data/rebuttal/lichess_users_2026-10-25.json"))
OPP = f"{R}/analysis/opp_users.json"


def status(u):
    if u is None or u.get("missing"):
        return "missing"
    if u.get("title") == "BOT":
        return "bot"
    if u.get("tosViolation"):
        return "tos"
    if u.get("disabled") or u.get("closed"):
        return "closed"
    return "open"


def opponents():
    rows = pd.read_parquet(f"{R}/runs/allie/allie_rows.parquet", columns=["split", "shard_file", "row", "player", "game_id"])
    side = {}
    for line in open(f"{R}/runs/allie/games.ndjson"):
        g = json.loads(line)
        p = g.get("players", {})
        side[g["id"]] = [(p.get(c, {}).get("user") or {}).get("name") for c in ("white", "black")]
    pl = rows.player.str.lower().values
    rows["opp"] = [next((n for n in side.get(gid, [None, None]) if n and n.lower() != me), None)
                   for gid, me in zip(rows.game_id.values, pl)]
    return rows


def fetch():
    rows = opponents()
    known = {k.lower() for k in USERS}
    got = json.load(open(OPP)) if os.path.exists(OPP) else {}
    todo = sorted({o for o in rows.opp.dropna() if o.lower() not in known and o not in got})
    print(f"{rows.opp.isna().sum()} rows without a named opponent; {len(todo)} opponents to look up", flush=True)
    for i in range(0, len(todo), 300):
        batch = todo[i:i + 300]
        for attempt in range(12):
            r = subprocess.run(["curl", "-s", "--max-time", "60", "-X", "POST", "https://lichess.org/api/users",
                                "--data", ",".join(batch)], capture_output=True, text=True)
            try:
                seen = {u["id"].lower(): u for u in json.loads(r.stdout)}; break
            except json.JSONDecodeError:
                time.sleep(65)
        else:
            raise RuntimeError("API kept rate-limiting")
        for n in batch:
            u = seen.get(n.lower())
            got[n] = {k: u.get(k) for k in ("id", "title", "tosViolation", "disabled", "closed")} if u else {"missing": True}
        json.dump(got, open(OPP, "w")); print(f"{i + len(batch)}/{len(todo)}", flush=True); time.sleep(4)


def score(dumps):
    rows = opponents()
    got = json.load(open(OPP))
    low = {k.lower(): v for k, v in USERS.items()}
    rows["opp_status"] = [status(low.get(o.lower(), got.get(o))) if o else "anonymous" for o in rows.opp]
    out = {"opp_status_rows": rows.opp_status.value_counts().to_dict()}
    key = rows.shard_file + "#" + rows.row.astype(str)
    st = dict(zip(key, rows.opp_status))
    for d in dumps:
        z = np.load(d); f = z["shard_files"]
        k = np.array([f"{f[s]}#{r}" for s, r in zip(z["shard"], z["row"])])
        s = np.array([st.get(x, "unmatched") for x in k])
        res = {"matched_rows": int((s != "unmatched").sum())}
        g, inv = np.unique(z["pid"], return_inverse=True)
        B = np.random.default_rng(23).integers(0, len(g), (2000, len(g)))
        for lo, hi in ((2500, 2800), (2800, 2900), (2900, 3000), (3000, 4000), (2800, 4000)):
            for name, sel in (("matched", s != "unmatched"), ("opp_clean", s == "open")):
                mk = sel & (z["elo"] >= lo) & (z["elo"] < hi)
                if mk.sum() < 200:
                    continue
                a, b = np.bincount(inv[mk], z["nll3"][mk], len(g)), np.bincount(inv[mk], z["nllb"][mk], len(g))
                ci = np.percentile(100 * (a[B].sum(1) - b[B].sum(1)) / a[B].sum(1), [2.5, 97.5])
                res[f"{lo}-{hi}/{name}"] = {"rows": int(mk.sum()), "players": int(len(np.unique(inv[mk]))),
                                            "gain_pct": round(float(100 * (a.sum() - b.sum()) / a.sum()), 2),
                                            "ci": [round(float(x), 2) for x in ci]}
        out[d] = res
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    fetch() if sys.argv[1] == "fetch" else score(sys.argv[2:])
