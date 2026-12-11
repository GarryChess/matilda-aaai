"""Fetch engine-era professional games from the kifubara.app public API.

Pages /api/games (official `source=gogod` tournament games, newest first) to
collect ids + metadata, then pulls each game's SGF from the detail object's
public `.sgf` field (the dedicated /sgf route is 401). Polite (throttled,
single-threaded, identifying UA) and resumable (skips SGFs already on disk).

Provenance note: these are GoGoD-sourced official professional tournament
records, fetched for research. We ship this fetch script rather than
redistributing the corpus. Metadata (names, ranks, events, dates) is saved to a
parquet for auditing/filtering.

  python extract/fetch_pro.py --n 5000 --out data/pro_games --meta data/positions_pro/meta.parquet
Run from go_pipeline/.
"""
from __future__ import annotations
import argparse, json, os, sys, time, urllib.request, urllib.error
from pathlib import Path

import pandas as pd

BASE = "https://kifubara.app/api"
UA = "matilda-go-research/1.0 (academic move-prediction study; polite, throttled)"


def _get(url, retries=4):
    for a in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            if a == retries - 1:
                print(f"  ! give up {url}: {e}", file=sys.stderr); return None
            time.sleep(1.5 * (a + 1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="target games to download")
    ap.add_argument("--out", default="data/pro_games")
    ap.add_argument("--meta", default="data/positions_pro/meta.parquet")
    ap.add_argument("--source", default="gogod")
    ap.add_argument("--date-from", default="2017-01-01")
    ap.add_argument("--date-to", default="2025-12-31")
    ap.add_argument("--per-page", type=int, default=200)
    ap.add_argument("--min-moves", type=int, default=30)
    ap.add_argument("--sleep", type=float, default=0.3, help="throttle between detail calls (s)")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    Path(args.meta).parent.mkdir(parents=True, exist_ok=True)
    meta_rows = []
    got = 0; page = 1; skipped = 0
    while got < args.n:
        lurl = (f"{BASE}/games?source={args.source}&date_from={args.date_from}"
                f"&date_to={args.date_to}&per_page={args.per_page}&page={page}")
        d = _get(lurl)
        if not d or not d.get("items"):
            print(f"no more items at page {page}", file=sys.stderr); break
        for it in d["items"]:
            if got >= args.n:
                break
            gid = it["id"]
            if it.get("move_count", 0) < args.min_moves:
                continue
            sgf_path = out / f"{gid}.sgf"
            row = {"id": gid, "date": it.get("date_played"), "event": it.get("event_name"),
                   "komi": it.get("komi"), "move_count": it.get("move_count"), "result": it.get("result"),
                   "black": (it.get("black_player") or {}).get("name"), "black_rank": it.get("black_rank"),
                   "black_id": (it.get("black_player") or {}).get("id"),
                   "white": (it.get("white_player") or {}).get("name"), "white_rank": it.get("white_rank"),
                   "white_id": (it.get("white_player") or {}).get("id"),
                   "tournament": (it.get("tournament") or {}).get("name"), "source": it.get("source")}
            if sgf_path.exists():                       # resumable
                meta_rows.append(row); got += 1; skipped += 1; continue
            det = _get(f"{BASE}/games/{gid}")
            sgf = (det or {}).get("sgf")
            if not sgf:
                continue
            sgf_path.write_text(sgf, encoding="utf-8")
            meta_rows.append(row); got += 1
            if got % 200 == 0:
                print(f"  {got}/{args.n} downloaded (page {page})", flush=True)
                # checkpoint the metadata as we go: a killed fetch must not leave
                # SGFs on disk with no meta (select keys players off the meta ids)
                pd.DataFrame(meta_rows).to_parquet(args.meta, index=False)
            time.sleep(args.sleep)
        page += 1
    pd.DataFrame(meta_rows).to_parquet(args.meta, index=False)
    print(f"DONE: {got} games ({skipped} already on disk) -> {out}; meta -> {args.meta}", flush=True)


if __name__ == "__main__":
    main()
