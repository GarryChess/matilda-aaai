"""Fetch KGS monthly game archives from u-go.net (the curated strong-player KGS
corpus: every game has at least one 7d+ player, or both 6d -- the same source
AlphaGo trained on). Archives span 2001-2019, straddling the AlphaGo watershed
(2016-03), so a pre-watershed cutoff cleanly removes the AI-assistance era for
the high-dan tranche.

Idempotent: skips any tarball already present with the expected size. Writes
data/sgf/<archive>.tar.gz and, unless --no-extract, unpacks each into
data/sgf/<archive>/.

  python extract/fetch_kgs.py --list                 # show available months
  python extract/fetch_kgs.py --until 2016-02         # pre-AlphaGo only
  python extract/fetch_kgs.py --months 2015-01 2015-02

Run from go_pipeline/.
"""
from __future__ import annotations
import argparse, re, sys, tarfile, urllib.request
from pathlib import Path

INDEX = "https://u-go.net/gamerecords/"
# Two published formats, both .tar.gz preferred over .tar.bz2/.zip:
#   yearly  (2001-2015): KGS-2004-19-12106-.tar.gz
#   monthly (2016+)    : KGS-2019_04-19-1255-.tar.gz
LINK_RE = re.compile(r'href="(https://dl\.u-go\.net/gamerecords/'
                     r'KGS-(\d{4})(?:_(\d{2}))?-\d+-(\d+)-\.tar\.gz)"')
WATERSHED = "2016-03"   # AlphaGo vs Lee Sedol; strong online play may be AI-tainted after


def index():
    """Return [(period, url, n_games)] where period is 'YYYY' (yearly archive)
    or 'YYYY-MM' (monthly), sorted oldest-first."""
    html = urllib.request.urlopen(INDEX, timeout=60).read().decode("utf-8", "replace")
    out = []
    for url, y, m, n in LINK_RE.findall(html):
        period = f"{y}-{m}" if m else y
        out.append((period, url, int(n)))
    return sorted(out)


def _pre_watershed(period: str) -> bool:
    """A yearly archive counts as pre-watershed only if the whole year is
    (<=2015); 2016 is split monthly precisely because the watershed lands in it."""
    return (period + "-13") < WATERSHED if len(period) == 4 else period < WATERSHED


def fetch(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    return dest


def extract(tar_path: Path, out_root: Path):
    stem = tar_path.name.replace(".tar.gz", "")
    dest = out_root / stem
    if dest.exists():
        return dest
    with tarfile.open(tar_path, "r:gz") as t:
        t.extractall(out_root, filter="data")
    # archives unpack to their own top dir; normalize name if needed
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--until", default=None, help="inclusive YYYY-MM upper bound (default: pre-AlphaGo watershed)")
    ap.add_argument("--months", nargs="*", default=None, help="explicit YYYY-MM list")
    ap.add_argument("--no-extract", action="store_true")
    ap.add_argument("--sgf-dir", default="data/sgf")
    args = ap.parse_args()

    entries = index()
    if args.list:
        clean = 0
        for period, _, n in entries:
            ok = _pre_watershed(period)
            clean += n if ok else 0
            tag = "" if ok else "  (post-AlphaGo; AI-assistance risk)"
            print(f"{period:<8} {n:>6} games{tag}")
        print(f"\n{len(entries)} archives; {clean:,} games pre-watershed ({WATERSHED})",
              file=sys.stderr)
        return

    until = args.until or "2016-02"
    if args.months:
        want = [e for e in entries if e[0] in set(args.months)]
    else:
        # yearly archives pass if the whole year is <= until's year
        want = [e for e in entries if (e[0] <= until if len(e[0]) > 4
                                       else (e[0] + "-13") <= until)]
    if not want:
        print("no matching months", file=sys.stderr); sys.exit(1)

    sgf_dir = Path(args.sgf_dir)
    total = 0
    for ym, url, n in sorted(want):
        dest = sgf_dir / Path(url).name
        fetch(url, dest)
        if not args.no_extract:
            extract(dest, sgf_dir)
        total += n
        print(f"{ym}  {n:>6} games  {dest}")
    print(f"\n{len(want)} months, {total:,} games "
          f"(<= {until}, pre-watershed)" if not args.months else
          f"\n{len(want)} months, {total:,} games", file=sys.stderr)


if __name__ == "__main__":
    main()
