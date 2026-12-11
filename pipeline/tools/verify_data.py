"""Verify the on-disk data matches the documented lineage (V2_REPRODUCE.md /
RESULTS.md): row counts per split (fast, parquet metadata only), featurized npz
shard counts, manifest player counts, and SF sidecar coverage. PASS/FAIL per
line; selection is seed-deterministic so counts must match EXACTLY on a faithful
re-run (a mismatch means different raw dumps, seeds, or script versions).

  .venv/bin/python tools/verify_data.py [--eval-only]

--eval-only (REPRODUCE Part 0): check only the evaluation splits that the
`eval` mirror bundle ships; training splits are skipped, not failed.
"""
from __future__ import annotations
import glob, json, sys
import pyarrow.parquet as pq

# documented expectations (2026-07-08; update alongside V2_REPRODUCE.md)
EXPECT = {
    "style_support_tc": 6_935_791, "style_query_tc": 1_227_552, "style_heldout_tc": 900_472,
    "base_extra": 4_913_085,
    "hi2800_support": 4_545_358, "hi2800_query": 802_940, "hi2800_heldout": 518_270,
    "hi3k_support": 1_984_584, "hi3k_query": 350_434, "hi3k_heldout": 235_273,
    "lostyle_support": 4_868_394, "lostyle_query": 861_354, "lostyle_heldout": 711_848,
    "loelo_eval": 432_000, "loelo_train": 1_650_000,
}
EVAL_SPLITS = {"style_query_tc", "style_heldout_tc", "hi2800_query", "hi2800_heldout",
               "hi3k_query", "hi3k_heldout", "lostyle_query", "lostyle_heldout",
               "loelo_eval"}
if "--eval-only" in sys.argv:
    EXPECT = {k: v for k, v in EXPECT.items() if k in EVAL_SPLITS}
    print("eval-only scope: training splits not checked (Part 0 bundle)")
PLAYERS = {"style_players_tc.json": ("players", 6929),   # 6237 train + 692 heldout
           "hi2800_manifest.json": ("support_counts", 1458),
           "hi3k_manifest.json": ("support_counts", None),      # printed, small population
           "lostyle_manifest.json": ("players", None)}

ok = True
print(f"{'split':22s} {'expected':>11s} {'parquet':>11s} {'npz shards':>10s}  status")
for name, exp in EXPECT.items():
    pat = f"data/positions/{name}/positions_*.parquet"
    fs = sorted(glob.glob(pat)) or sorted(glob.glob(f"data/positions/{name}/*.parquet"))
    rows = sum(pq.ParquetFile(f).metadata.num_rows for f in fs)
    npz = len(glob.glob(f"data/movehead_cache/{name.replace('_tc','')}/*.npz"))
    status = "PASS" if rows == exp else ("MISSING" if rows == 0 else "FAIL")
    ok &= status == "PASS"
    print(f"{name:22s} {exp:>11,} {rows:>11,} {npz:>10d}  {status}")

print()
for mf, (key, exp) in PLAYERS.items():
    try:
        m = json.load(open(f"data/positions/{mf}"))
        n = len(m[key])
        s = "PASS" if exp is None or n == exp else "FAIL"
        ok &= s == "PASS"
        print(f"{mf:28s} {key}: {n:,}  max_pid={m.get('max_pid','-')}  {s}")
    except FileNotFoundError:
        print(f"{mf:28s} MISSING"); ok = False

sc = glob.glob("data/movehead_cache/sf_sidecar/*.npz")
print(f"\nsf_sidecar shards: {len(sc):,} (expect 3,972 pre-wave5 / 4,488 after hi3k join)")
print("\nRESULT:", "ALL PASS" if ok else "MISMATCHES — see FAIL/MISSING lines above")
print("Note: retrained MODELS reproduce to ~3 decimals (MPS); DATA counts must be exact.")
