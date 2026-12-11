"""Rebuttal E0a: re-resolve every account in the July title cache against the
Lichess users API and keep the raw fields verbatim (the July audit stored only
title/tos/closed and treated closed accounts as clean -- but for a closed
account the API returns only {id, disabled}, hiding BOT title and TOS flag).

  .venv/bin/python rebuttal/requery_accounts.py

Writes data/rebuttal/lichess_users_<date>.json  {name: raw API dict | {"missing": true}}
and prints the change vs the July snapshot. Resumable (skips names already fetched).
"""
from __future__ import annotations
import datetime, json, subprocess, time
from pathlib import Path

DATE = datetime.date.today().isoformat()
july = json.load(open("data/movehead_cache/lichess_titles.json"))
names = sorted(july)
out_p = Path(f"data/rebuttal/lichess_users_{DATE}.json")
out_p.parent.mkdir(parents=True, exist_ok=True)
got = json.load(open(out_p)) if out_p.exists() else {}
todo = [n for n in names if n not in got]
print(f"{len(names):,} accounts; {len(todo):,} to fetch", flush=True)


def fetch(batch):
    for attempt in range(12):
        r = subprocess.run(["curl", "-s", "--max-time", "60", "-X", "POST",
                            "https://lichess.org/api/users", "--data", ",".join(batch)],
                           capture_output=True, text=True)
        try:
            return json.loads(r.stdout)
        except json.JSONDecodeError:
            print(f"  rate-limited (attempt {attempt+1}); sleeping 65s", flush=True)
            time.sleep(65)
    raise RuntimeError("API kept rate-limiting")


for i in range(0, len(todo), 300):
    batch = todo[i:i + 300]
    seen = {u["id"].lower(): u for u in fetch(batch)}
    for n in batch:
        u = seen.get(n.lower())
        got[n] = ({k: u.get(k) for k in ("id", "username", "title", "tosViolation", "disabled",
                                          "closed", "createdAt", "seenAt", "verified")}
                  if u else {"missing": True})
    json.dump(got, open(out_p, "w"))
    print(f"  {i + len(batch):,}/{len(todo):,}", flush=True)
    time.sleep(4)


def status(u):
    if u.get("missing"):
        return "missing"
    if u.get("title") == "BOT":
        return "bot"
    if u.get("tosViolation"):
        return "tos"
    if u.get("disabled") or u.get("closed"):
        return "closed"
    return "open"


def july_status(t):
    if t.get("missing"):
        return "missing"
    if t.get("title") == "BOT":
        return "bot"
    if t.get("tos"):
        return "tos"
    if t.get("closed"):
        return "closed"
    return "open"


from collections import Counter
now = Counter(status(got[n]) for n in names)
trans = Counter((july_status(july[n]), status(got[n])) for n in names)
summary = {"date": DATE, "n": len(names), "now": dict(now),
           "july": dict(Counter(july_status(july[n]) for n in names)),
           "transitions": {f"{a}->{b}": c for (a, b), c in trans.items() if a != b}}
json.dump(summary, open(f"data/rebuttal/requery_summary_{DATE}.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
