"""Over-the-board (OTB) test, step 2: official FIDE rating lists as tables (paper: supplement
"Over-the-board games"; feeds the rating conversion and the OTB rating bands, numbers.json `otb`).

Inputs : FIDE monthly rating lists, XML archives from https://ratings.fide.com/download/
         <kind>_<mon><yy>frl_xml.zip for kind in {rapid, blitz}, 2024-01 .. 2026-12, plus the current
         combined list players_list_xml.zip (names, federation, title, birth year; fetched 2026-12-08).
Outputs: otb/fide/<kind>_<YYYY-MM>.parquet  (fideid, rating, games) per month and kind
         otb/fide/players_current.parquet    (fideid, name, fed, sex, title, birth year,
                                               standard/rapid/blitz ratings, list of 2026-12)
         otb/fide/SHA256SUMS                  (checksums of every downloaded archive)

  python otb/otb_fide.py <otb_root>
"""
from __future__ import annotations

import hashlib, io, os, subprocess, sys, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("RUN_ROOT", ".") + "/otb")
OUT = ROOT / "fide"
MON = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
BASE = "https://ratings.fide.com/download/"


def fetch(name):
    p = OUT / "zip" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists() or p.stat().st_size == 0:
        r = subprocess.run(["curl", "-s", "-f", "-m", "300", "-o", str(p), BASE + name])
        if r.returncode != 0:
            p.unlink(missing_ok=True)
            return None
    return p


def rows(zpath, fields):
    with zipfile.ZipFile(zpath) as z:
        with z.open(z.namelist()[0]) as fh:
            for _, el in ET.iterparse(fh):
                if el.tag == "player":
                    yield {f: (el.findtext(f) or "").strip() for f in fields}
                    el.clear()


def num(s):
    return int(s) if s.isdigit() else None


def one(job):
    kind, ym, name = job
    out = OUT / f"{kind}_{ym}.parquet"
    z = fetch(name)
    if z is None:
        return f"missing {name}"
    h = f"{hashlib.sha256(z.read_bytes()).hexdigest()}  zip/{name}"
    if not out.exists():
        d = pd.DataFrame(rows(z, ("fideid", "rating", "games")))
        d["fideid"] = d["fideid"].map(num); d["rating"] = d["rating"].map(num); d["games"] = d["games"].map(num)
        tmp = out.with_suffix(".part.parquet")
        d.dropna(subset=["fideid", "rating"]).astype({"fideid": "int64", "rating": "int64"}).to_parquet(tmp, index=False)
        tmp.rename(out)
    return h


def main():
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(kind, f"{y}-{i + 1:02d}", f"{kind}_{m}{str(y)[2:]}frl_xml.zip")
            for y in (2024, 2025, 2026) for i, m in enumerate(MON) for kind in ("rapid", "blitz")]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 16) as ex:
        res = list(ex.map(one, jobs))
    sums = [r for r in res if not r.startswith("missing")]
    print("\n".join(r for r in res if r.startswith("missing")), flush=True)
    z = fetch("players_list_xml.zip")
    sums.append(f"{hashlib.sha256(z.read_bytes()).hexdigest()}  zip/players_list_xml.zip")
    out = OUT / "players_current.parquet"
    if not out.exists():
        d = pd.DataFrame(rows(z, ("fideid", "name", "country", "sex", "title", "birthday",
                                  "rating", "rapid_rating", "blitz_rating")))
        for c in ("fideid", "birthday", "rating", "rapid_rating", "blitz_rating"):
            d[c] = d[c].map(num)
        d.rename(columns={"country": "fed", "birthday": "birth_year", "rating": "standard",
                          "rapid_rating": "rapid", "blitz_rating": "blitz"}).to_parquet(out, index=False)
        print("wrote players_current", len(d), flush=True)
    (OUT / "SHA256SUMS").write_text("\n".join(sums) + "\n")


if __name__ == "__main__":
    main()
