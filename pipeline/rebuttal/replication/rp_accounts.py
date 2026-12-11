"""Replication (rp_) step 3: strict account filter for the prospective evaluation set.

Re-queries every mover in data/positions/<split> (RP_SPLIT, default rp_query) against the Lichess users API now (raw fields
kept verbatim, as in requery_accounts.py) and writes per-shard KEEP masks with build_masks_v2.py's
rule: exclude BOT title, TOS flag, closed/disabled and missing accounts.

Inputs : data/positions/<split>/positions_NNNN.parquet
Outputs: data/rebuttal/lichess_users_rp_<date>.json       {name: raw API dict | {"missing": true}}
         data/movehead_cache/<split>_masks/<split>__positions_NNNN.npy   bool KEEP per row
         data/movehead_cache/<split>_masks/_meta.json           counts (accounts, rows kept/excluded,
                                                           titled accounts) + query date
Feeds numbers.json section `replication` (audit counts) and the titled-only slice.
Resumable: names already fetched in today's file are skipped.

  ../env/venv/bin/python rebuttal/replication/rp_accounts.py      (login node: light, needs internet)
"""
from __future__ import annotations

import datetime, glob, json, os, subprocess, time
from pathlib import Path

import numpy as np, pandas as pd

DATE = datetime.date.today().isoformat()
OUT = Path(f"data/rebuttal/lichess_users_rp_{DATE}.json")
SPLIT = os.environ.get("RP_SPLIT", "rp_query")  # rp_query = all six months (paper); rp_early = early read
MASKS = Path(f"data/movehead_cache/{SPLIT}_masks")


def fetch(batch):
    for attempt in range(12):
        r = subprocess.run(["curl", "-s", "--max-time", "60", "-X", "POST", "https://lichess.org/api/users",
                            "--data", ",".join(batch)], capture_output=True, text=True)
        try:
            return json.loads(r.stdout)
        except json.JSONDecodeError:
            print(f"  rate-limited (attempt {attempt + 1}); sleeping 65s", flush=True)
            time.sleep(65)
    raise RuntimeError("API kept rate-limiting")


def bad(u):
    return bool(u.get("missing") or u.get("title") == "BOT" or u.get("tosViolation")
                or u.get("disabled") or u.get("closed"))


def main():
    shards = sorted(glob.glob(f"data/positions/{SPLIT}/positions_*.parquet"))
    names = sorted(set().union(*(set(pd.read_parquet(f, columns=["player"]).player) for f in shards)))
    got = json.load(open(OUT)) if OUT.exists() else {}
    todo = [n for n in names if n not in got]
    print(f"{len(names):,} accounts; {len(todo):,} to fetch", flush=True)
    for i in range(0, len(todo), 300):
        batch = todo[i:i + 300]
        seen = {u["id"].lower(): u for u in fetch(batch)}
        for n in batch:
            got[n] = seen.get(n.lower(), {"missing": True})
        json.dump(got, open(OUT, "w"))
        time.sleep(2)
    MASKS.mkdir(parents=True, exist_ok=True)
    badset = {n for n in names if bad(got[n])}
    kept = excl = 0
    for f in shards:
        p = pd.read_parquet(f, columns=["player"]).player
        k = ~p.isin(badset).values
        np.save(MASKS / (f"{SPLIT}__" + Path(f).stem + ".npy"), k)
        kept += int(k.sum()); excl += int((~k).sum())
    reasons = {"bot": sum(got[n].get("title") == "BOT" for n in names),
               "tos": sum(bool(got[n].get("tosViolation")) for n in names),
               "closed": sum(bool(got[n].get("disabled") or got[n].get("closed")) for n in names),
               "missing": sum(bool(got[n].get("missing")) for n in names)}
    meta = {"description": "replication KEEP masks: BOT | TOS | closed/disabled | missing (build_masks_v2 rule)",
            "queried": DATE, "accounts": len(names), "accounts_excluded": len(badset), "reasons": reasons,
            "titled_open": sorted(n for n in names if n not in badset and got[n].get("title") not in (None, "BOT")),
            "rows_kept": kept, "rows_excluded": excl}
    json.dump(meta, open(MASKS / "_meta.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "titled_open"} | {"titled_open": len(meta["titled_open"])}, indent=1))


if __name__ == "__main__":
    main()
