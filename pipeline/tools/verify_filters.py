"""Filter-conformance checks: prove the documented filters were ACTUALLY applied
to the on-disk data, independently of row counts (tools/verify_data.py).

Offline checks (default, ~2 min):
  F1 Elo bounds per tranche (both-players floor; mover floor/ceiling)
  F2 time-class sanity: only blitz/rapid, and the stored class matches the
     Lichess duration rule (base + 40*inc < 480s  <=> blitz)
  F3 lostyle player-sampling property: every player satisfies crc32(name)%500==0
  F4 lostyle SALTED holdout property (crc32(name+"\\x00holdout")%10)
  F5 exclusions.json integrity + FUNCTIONAL loader test: a shard known to
     contain excluded pids must come back without them
  F6 eval artifacts carry the exclusion provenance stamp (once regenerated)

Online check (--online, needs network; sampled):
  F7 rated-game check: sample game_ids from the gid tranches, ask the Lichess
     API, assert every sampled game is rated

  .venv/bin/python tools/verify_filters.py [--online] [--eval-only]

--eval-only (REPRODUCE Part 0): run every check against the evaluation splits
the `eval` mirror bundle ships (F1/F5/F10 use eval shards; F9 and the
loelo_train scan need training-side data and are skipped).
"""
from __future__ import annotations
import argparse, glob, json, subprocess, time, zlib

import numpy as np
import pandas as pd

FAIL = 0


def report(name, ok, detail=""):
    global FAIL
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    FAIL += (not ok)


def scan(pattern, cols):
    fs = sorted(glob.glob(pattern))
    for f in fs:
        yield pd.read_parquet(f, columns=cols)


# ---- F11: CI bootstrap provenance (reps/seed stamped; all three sets present)
def f11():
    import json as _j, os as _os
    for name in ("cis_elite.json", "cis.json"):
        p = f"data/movehead_cache/{name}"
        if not _os.path.exists(p):
            continue
        j = _j.load(open(p))
        b = j.get("_provenance", {}).get("bootstrap")
        if b is None:
            report(f"F11 {name}", False, "no bootstrap stamp (regenerate with current compute_cis.py)")
            continue
        ok = b.get("reps") == 2000 and b.get("seed") == 23 and len(b.get("sets", [])) == 3
        report(f"F11 {name}", ok, f"reps={b.get('reps')} seed={b.get('seed')} sets={b.get('sets')}")
        # draws shift if a dump was missing when CIs ran -- require the full set list



# ---- F12: paper-quoted PLAYER COUNTS reproduce from manifests + raw parquets
def f12(eval_only=False):
    import json as _j, glob as _g
    import pandas as _pd
    sp = _j.load(open("data/positions/style_players_tc.json"))
    tr = sum(1 for e in sp["players"].values() if e["split"] == "train")
    ho = sum(1 for e in sp["players"].values() if e["split"] == "heldout")
    report("F12 pool players", (tr, ho) == (6237, 692), f"train={tr} heldout={ho} (paper: 6,237+692)")
    hi = _j.load(open("data/positions/hi2800_manifest.json"))
    report("F12 GM players", hi["n_players"] == 1458, f"{hi['n_players']} (paper: 1,458)")
    h3 = _j.load(open("data/positions/hi3k_manifest.json"))
    report("F12 3000+ selected", h3["n_players"] == 378, f"{h3['n_players']} selected of 532 raw accounts")
    lo = _j.load(open("data/positions/lostyle_manifest.json"))
    report("F12 club players", lo["n_players"] == 4500, f"{lo['n_players']} (paper: 4,500)")
    sets = (("loelo_eval", 432000, 12097),) if eval_only else \
           (("loelo_eval", 432000, 12097), ("loelo_train", 1650000, 39763))
    for name, exp_rows, exp_players in sets:
        pl = set(); n = 0
        for f in sorted(_g.glob(f"data/positions/{name}/*.parquet")):
            d = _pd.read_parquet(f, columns=["player"])
            pl.update(d.player); n += len(d)
        report(f"F12 {name} movers", (n, len(pl)) == (exp_rows, exp_players),
               f"rows={n:,} movers={len(pl):,} (paper: {exp_rows:,}/{exp_players:,})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--online", action="store_true")
    ap.add_argument("--eval-only", action="store_true",
                    help="Part 0 scope: eval splits only (see module docstring)")
    ap.add_argument("--sample-games", type=int, default=60)
    args = ap.parse_args()

    # F1: Elo bounds — same filters, checked on the support splits normally and
    # on the (shipped) query splits under --eval-only
    if args.eval_only:
        print("eval-only scope: F1/F5/F10 on eval shards; F9 + loelo_train skipped")
        BOUNDS = {  # pattern: (min elo_self, max elo_self, min elo_oppo)
            "data/positions/style_query_tc/positions_*.parquet": (2500, None, 2500),
            "data/positions/hi2800_query/positions_*.parquet": (2800, None, 2500),
            "data/positions/hi3k_query/positions_*.parquet": (3000, None, 2500),
            "data/positions/lostyle_query/positions_*.parquet": (1000, 2499, 1000),
            "data/positions/loelo_eval/*.parquet": (1000, 2499, 1000),
        }
    else:
        BOUNDS = {
            "data/positions/style_support_tc/positions_*.parquet": (2500, None, 2500),
            "data/positions/hi2800_support/positions_*.parquet": (2800, None, 2500),
            "data/positions/hi3k_support/positions_*.parquet": (3000, None, 2500),
            "data/positions/lostyle_support/positions_*.parquet": (1000, 2499, 1000),
            "data/positions/loelo_eval/*.parquet": (1000, 2499, 1000),
        }
    for pat, (lo, hi, olo) in BOUNDS.items():
        mn, mx, omn = 10_000, 0, 10_000
        for df in scan(pat, ["elo_self", "elo_oppo"]):
            mn = min(mn, int(df.elo_self.min())); mx = max(mx, int(df.elo_self.max()))
            omn = min(omn, int(df.elo_oppo.min()))
        ok = mn >= lo and (hi is None or mx <= hi) and omn >= olo
        report(f"F1 elo bounds {pat.split('/')[2]}", ok, f"mover [{mn},{mx}] oppo min {omn}")

    # F2: time-class consistency on one large tranche
    n_bad = n = 0
    for df in scan("data/positions/style_query_tc/positions_*.parquet",
                   ["time_class", "tc_base", "tc_inc"]):
        n += len(df)
        blitz_rule = (df.tc_base + 40 * df.tc_inc) < 480
        n_bad += int((df.time_class.eq("blitz") != blitz_rule).sum())
        n_bad += int((~df.time_class.isin(["blitz", "rapid"])).sum())
    report("F2 time-class rule (style_query)", n_bad == 0, f"{n_bad}/{n:,} inconsistent")

    # F3/F4: lostyle hash properties
    mf = json.load(open("data/positions/lostyle_manifest.json"))
    names = list(mf["players"].keys())
    bad3 = [p for p in names if zlib.crc32(p.encode()) % 500 != 0]
    report("F3 lostyle sampling hash (crc32%500==0)", not bad3, f"{len(bad3)}/{len(names)} violate")
    held = {p for p, v in mf["players"].items() if v["split"] == "heldout"}
    # style-pool carryover players keep their original split; test only fresh pids
    pool = set(json.load(open("data/positions/style_players_tc.json"))["players"].keys())
    fresh = [p for p in names if p not in pool]
    bad4 = [p for p in fresh
            if (zlib.crc32((p + "\x00holdout").encode()) % 10 == 0) != (p in held)]
    report("F4 lostyle SALTED holdout hash", not bad4, f"{len(bad4)}/{len(fresh)} violate")

    # F5: exclusion-mask integrity + functional loader test (name-based masks)
    meta = json.load(open("data/movehead_cache/exclusion_masks/_meta.json"))
    masks = glob.glob("data/movehead_cache/exclusion_masks/*.npy")
    report("F5a exclusion masks present", len(masks) > 4000 and meta["excluded"] > 0,
           f"{len(masks)} masks, {meta['excluded']:,}/{meta['rows']:,} rows excluded")
    import sys, os
    for d in ("lib", "train", "eval"):
        sys.path.insert(0, d)
    argv = sys.argv; sys.argv = argv[:1]
    from train_base_hi import load_all
    sys.argv = argv
    titles = json.load(open("data/movehead_cache/lichess_titles.json"))
    badn = {n for n, t in titles.items() if t.get("title") == "BOT" or t.get("tos")}
    # base_extra is the training-side shard with known excluded pids; under
    # --eval-only (Part 0 bundle) the same functional test runs on a query shard
    cache, posdir = ("style_query", "style_query_tc") if args.eval_only \
        else ("base_extra", "base_extra")
    f = sorted(glob.glob(f"data/movehead_cache/{cache}/*.npz"))[0]
    pqf = sorted(glob.glob(f"data/positions/{posdir}/positions_*.parquet"))[0]
    names = pd.read_parquet(pqf, columns=["player"]).player
    expect = int((~names.isin(badn)).sum())
    d = load_all([f])
    report(f"F5b loader applies name-masks ({cache} functional)",
           len(d["target"]) == expect, f"{len(d['target'])} vs expected {expect}")
    os.environ["INCLUDE_BOTS"] = "1"
    d2 = load_all([f])
    report("F5c INCLUDE_BOTS=1 opt-out works", len(d2["target"]) == len(names),
           f"{len(d2['target'])} vs raw {len(names)}")
    del os.environ["INCLUDE_BOTS"]

    # F6: provenance stamps in canonical eval artifacts
    for art in ("band_eval_hi.json", "cis.json"):
        try:
            j = json.load(open(f"data/movehead_cache/{art}"))
            stamped = "exclusions" in j.get("_provenance", {})
            report(f"F6 provenance stamp in {art}", stamped,
                   "" if stamped else "regenerate with the stamped eval scripts")
        except FileNotFoundError:
            report(f"F6 provenance stamp in {art}", False, "missing")

    # F8: move-tag conformance (when tags exist)
    try:
        mt = pd.read_parquet("data/movehead_cache/move_tags.parquet")
        prov = json.load(open("data/movehead_cache/move_tags_provenance.json"))
        pp8 = pd.read_parquet("data/movehead_cache/perplayer_main.parquet", columns=["elo"])
        ok = (len(mt) == len(pp8)
              and bool(mt.loc[mt.mate, "check"].all())
              and not bool((mt.quiet_pawn & mt.check).any())
              and 0.5 < float((mt.maia_rank == 1).mean()) < 0.72
              and prov.get("_provenance", {}).get("exclusions") is not None)
        report("F8 move-tags conformance", ok,
               f"{len(mt):,} rows; rank1 {float((mt.maia_rank == 1).mean()):.3f}; stamped")
    except FileNotFoundError:
        report("F8 move-tags conformance", True, "tags not built (optional stage)")

    # F10: time-class composition — EXACT rapid counts per split (extraction is
    # deterministic, so composition drift means different dumps/filters/scripts)
    RAPID = {"style_support_tc": (6935791, 395987), "style_query_tc": (1227552, 65932),
             "base_extra": (4913085, 474347), "hi2800_query": (802940, 108580),
             "hi3k_query": (350434, 85690), "lostyle_query": (861354, 301068),
             "loelo_eval": (432000, 87752)}
    if args.eval_only:
        RAPID = {k: v for k, v in RAPID.items()
                 if k not in ("style_support_tc", "base_extra")}
    for name, (en, er) in RAPID.items():
        pat = f"data/positions/{name}/positions_*.parquet"
        fs = sorted(glob.glob(pat)) or sorted(glob.glob(f"data/positions/{name}/*.parquet"))
        n = r = 0
        for f in fs:
            df = pd.read_parquet(f, columns=["time_class"])
            n += len(df); r += int((df.time_class == "rapid").sum())
        report(f"F10 rapid share {name}", (n, r) == (en, er),
               f"{r:,}/{n:,} rapid ({100*r/max(n,1):.2f}%; expect {er:,}/{en:,})")

    # F9: date-window conformance (month dirs + _DONE markers per raw tranche)
    MAIN = [f"20{y}-{m:02d}" for y, m in
            [(25, m) for m in range(6, 13)] + [(26, m) for m in range(1, 6)]]
    HI3K = [f"2023-{m:02d}" for m in range(1, 13)] + \
           [f"2024-{m:02d}" for m in range(6, 13)] + [f"2025-{m:02d}" for m in range(1, 6)]
    for tranche, expect in [] if args.eval_only else \
                           [("style_raw_tc", MAIN), ("hi2800_raw", MAIN),
                            ("lostyle_raw", MAIN), ("hi3k_raw", HI3K)]:
        got = sorted(d for d in os.listdir(f"data/positions/{tranche}")
                     if d[:2] == "20") if os.path.isdir(f"data/positions/{tranche}") else []
        done = [m for m in got if os.path.exists(f"data/positions/{tranche}/{m}/_DONE")]
        ok = got == sorted(expect) and done == got
        report(f"F9 date window {tranche}", ok,
               f"{len(got)} month dirs, {len(done)} _DONE (expect {len(expect)})")

    # F7: online rated-game sample
    if args.online:
        gids = []
        for f in sorted(glob.glob("data/positions/style_raw_gid/*/part-000.parquet"))[:3] + \
                 sorted(glob.glob("data/positions/hi2800_raw_gid/*/part-000.parquet"))[:3]:
            gids += list(pd.read_parquet(f, columns=["game_id"]).game_id.drop_duplicates()
                         .sample(args.sample_games // 6, random_state=7))
        bad_rated = checked = 0
        for i in range(0, len(gids), 30):
            r = subprocess.run(["curl", "-s", "--max-time", "60",
                                "-H", "Accept: application/x-ndjson", "-X", "POST",
                                "https://lichess.org/api/games/export/_ids",
                                "--data", ",".join(gids[i:i+30])],
                               capture_output=True, text=True)
            for line in r.stdout.strip().splitlines():
                try:
                    g = json.loads(line)
                except json.JSONDecodeError:
                    continue
                checked += 1
                bad_rated += (not g.get("rated", False))
                ts = g.get("createdAt", 0) / 1000.0
                # main-window tranches: 2025-06-01 .. 2026-06-01 UTC
                bad_rated += not (1748736000 <= ts < 1780272000)
            time.sleep(3)
        report("F7 rated + in-window sample (Lichess API)", checked > 0 and bad_rated == 0,
               f"{bad_rated}/{checked} unrated or out-of-window")

    f11()
    f12(eval_only=args.eval_only)
    print("\nRESULT:", "ALL PASS" if not FAIL else f"{FAIL} FAILURES")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
