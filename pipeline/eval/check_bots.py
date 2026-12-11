"""BOT audit: the extractor filtered Event/Elo but never the Title PGN header,
and Lichess BOT accounts concentrate at high ratings. Resolve every tranche
player's title via the Lichess users API and measure, per split, what fraction
of ROWS have a BOT as the mover (mover rows are the prediction targets).

  .venv/bin/python eval/check_bots.py

Writes data/movehead_cache/bot_audit.json (+ player->title map for reuse).
"""
from __future__ import annotations
import glob, json, subprocess, time
from pathlib import Path

import pandas as pd

# ---- collect every username we ever trained/evaluated on ----
names = set()
mf = json.load(open("data/positions/style_players_tc.json"))
names |= set(mf["players"].keys())
for f in ("hi2800_manifest.json", "hi3k_manifest.json"):
    m = json.load(open(f"data/positions/{f}"))
    names |= set(m.get("pid_new", {}).keys()) | set(m.get("support_counts", {}).keys())
lo = json.load(open("data/positions/lostyle_manifest.json"))
names |= set(lo["players"].keys())
# base_extra movers aren't in any manifest -- pull from its parquets
for f in sorted(glob.glob("data/positions/base_extra/positions_*.parquet")):
    names |= set(pd.read_parquet(f, columns=["player"]).player.unique())
names = sorted(names)
print(f"{len(names):,} unique accounts to resolve", flush=True)

# ---- resolve titles via the Lichess users API (POST, <=300 ids/call) ----
cache_p = Path("data/movehead_cache/lichess_titles.json")
titles = json.load(open(cache_p)) if cache_p.exists() else {}
todo = [n for n in names if n not in titles]
print(f"{len(todo):,} not in cache", flush=True)
def fetch(batch):
    """POST once; on 429/non-JSON honor Lichess's rule: wait a full minute."""
    for attempt in range(12):
        r = subprocess.run(["curl", "-s", "--max-time", "60", "-X", "POST",
                            "https://lichess.org/api/users", "--data", ",".join(batch)],
                           capture_output=True, text=True)
        try:
            return json.loads(r.stdout)
        except json.JSONDecodeError:
            print(f"  rate-limited (attempt {attempt+1}); sleeping 65s", flush=True)
            time.sleep(65)
    raise RuntimeError("API kept rate-limiting after 12 minutes")


for i in range(0, len(todo), 300):
    batch = todo[i:i + 300]
    users = fetch(batch)
    seen = {}
    for u in users:
        seen[u["id"].lower()] = {"title": u.get("title", ""),
                                 "tos": bool(u.get("tosViolation", False)),
                                 "closed": bool(u.get("disabled", False))}
    for n in batch:
        titles[n] = seen.get(n.lower(), {"title": "", "tos": False, "closed": True, "missing": True})
    print(f"  resolved {i + len(batch):,}/{len(todo):,}", flush=True)
    json.dump(titles, open(cache_p, "w"))
    time.sleep(4)
json.dump(titles, open(cache_p, "w"))
bots = {n for n, t in titles.items() if t["title"] == "BOT"}
tos = {n for n, t in titles.items() if t.get("tos")}
print(f"BOT accounts: {len(bots)}  TOS-flagged: {len(tos)}", flush=True)

# ---- per-split row exposure ----
out = {"n_accounts": len(names), "n_bots": len(bots), "n_tos": len(tos),
       "bot_names_sample": sorted(bots)[:20], "splits": {}}
SPLITS = ["style_support_tc", "style_query_tc", "style_heldout_tc", "base_extra",
          "hi2800_support", "hi2800_query", "hi2800_heldout",
          "hi3k_support", "hi3k_query", "hi3k_heldout",
          "lostyle_support", "lostyle_query", "lostyle_heldout"]
for name in SPLITS:
    fs = sorted(glob.glob(f"data/positions/{name}/positions_*.parquet"))
    if not fs:
        continue
    n = bot_rows = tos_rows = 0
    band = {}
    for f in fs:
        df = pd.read_parquet(f, columns=["player", "elo_self"])
        n += len(df)
        isbot = df.player.isin(bots)
        bot_rows += int(isbot.sum()); tos_rows += int(df.player.isin(tos).sum())
        for lo_, hi_ in [(2800, 2900), (2900, 3000), (3000, 4200)]:
            mk = (df.elo_self >= lo_) & (df.elo_self < hi_)
            if mk.any():
                b = band.setdefault(f"{lo_}-{hi_}", [0, 0])
                b[0] += int((mk & isbot).sum()); b[1] += int(mk.sum())
    out["splits"][name] = {"rows": n, "bot_rows_pct": round(100 * bot_rows / n, 3),
                           "tos_rows_pct": round(100 * tos_rows / n, 3),
                           "bot_by_band": {k: round(100 * a / b, 2) for k, (a, b) in band.items() if b}}
    print(f"{name}: {n:,} rows, bot {out['splits'][name]['bot_rows_pct']}%, "
          f"tos {out['splits'][name]['tos_rows_pct']}%  bands {out['splits'][name]['bot_by_band']}", flush=True)

json.dump(out, open("data/movehead_cache/bot_audit.json", "w"), indent=1)
print("BOT AUDIT DONE", flush=True)
