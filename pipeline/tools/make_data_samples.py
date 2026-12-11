"""Generate small, inspectable samples of every v2 dataset: one markdown file per
dataset with the schema (columns/dtypes or npz keys/shapes) and the first few rows,
long fields truncated. Datasets that don't exist yet are listed as absent in the
index rather than failing.

  .venv/bin/python tools/make_data_samples.py --out <dir>   # default: data_samples/
"""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path

import numpy as np
import pandas as pd

N_ROWS = 5
MAX_CELL = 72

PARQUET_SETS = [
    ("style_raw_tc", "data/positions/style_raw_tc/*.parquet", "raw 12mo extraction: rated blitz/rapid, BOTH >= 2500, cap 250/player/mo"),
    ("style_support_tc", "data/positions/style_support_tc/positions_*.parquet", "training decisions of the 6237 selected 2500+ players (first 85% per player)"),
    ("style_query_tc", "data/positions/style_query_tc/positions_*.parquet", "eval decisions (temporal last 15% per player)"),
    ("style_heldout_tc", "data/positions/style_heldout_tc/positions_*.parquet", "decisions of the 692 fully held-out players"),
    ("base_extra", "data/positions/base_extra/positions_*.parquet", "non-selected/overcap mover rows (base training only; opponent-sibling caveat)"),
    ("hi2800_raw", "data/positions/hi2800_raw/*/part-*.parquet", "GM tranche raw: mover >= 2800, cap 3000/player/mo"),
    ("hi2800_support", "data/positions/hi2800_support/positions_*.parquet", "GM support split (85% temporal, deduped vs all eval splits)"),
    ("hi2800_query", "data/positions/hi2800_query/positions_*.parquet", "GM eval split"),
    ("hi3k_raw", "data/positions/hi3k_raw/*/part-*.parquet", "3K tranche raw: mover >= 3000, cap 6000/player/mo, 24 months"),
    ("hi3k_support", "data/positions/hi3k_support/positions_*.parquet", "3K support split"),
    ("hi3k_query", "data/positions/hi3k_query/positions_*.parquet", "3K eval split"),
    ("loelo_eval", "data/positions/loelo_eval/*.parquet", "low-Elo eval: 6 bands 1000-2500, 6k/band/mo, anonymous sampling"),
    ("loelo_train", "data/positions/loelo_train/*.parquet", "low-Elo base-mix training rows (anonymous sampling)"),
    ("lostyle_raw", "data/positions/lostyle_raw/*/part-*.parquet", "low-Elo STYLE tranche: hash-sampled players (crc32%500==0), mover 1000-2500, full per-player depth"),
    ("lostyle_support", "data/positions/lostyle_support/positions_*.parquet", "low-Elo style support split (85% temporal; salted-hash 10% player holdout)"),
    ("lostyle_query", "data/positions/lostyle_query/positions_*.parquet", "low-Elo style eval split"),
    ("sf_task", "data/sf_tasks/*/task_*.parquet", "Cloud Run annotation input: (src shard, row, fen, 16 candidate UCIs, dual flag)"),
    ("sf_out", "data/sf_out/*/task_*.parquet", "Cloud Run annotation output: per-candidate cp/rank at depth_reached"),
]
NPZ_SETS = [
    ("movehead_style_support", "data/movehead_cache/style_support/*.npz", "featurized shard: Maia-3 logits/hidden/importance + top-16 candidates + target/ctx"),
    ("movehead_hi2800_support", "data/movehead_cache/hi2800_support/*.npz", "featurized GM support shard (same schema)"),
    ("movehead_loelo_eval", "data/movehead_cache/loelo_eval/*.npz", "featurized low-Elo eval shard (player_id = -1: anonymous)"),
    ("sf_sidecar", "data/movehead_cache/sf_sidecar/*.npz", "per-shard SF sidecar: sf_cp/sf_rank int per candidate, sf_depth, sf_valid"),
]
JSON_SETS = [
    ("style_players_tc.json", "data/positions/style_players_tc.json", "player manifest: pid, rating, split per selected player"),
    ("hi2800_manifest.json", "data/positions/hi2800_manifest.json", "GM tranche manifest: rows, pid extensions, per-player support counts"),
    ("hi3k_manifest.json", "data/positions/hi3k_manifest.json", "3K tranche manifest"),
    ("lostyle_manifest.json", "data/positions/lostyle_manifest.json", "low-Elo style manifest: pid, median Elo, band, split, rows per player"),
]


def trunc(v):
    s = str(v)
    return s if len(s) <= MAX_CELL else s[:MAX_CELL - 1] + "…"


def sample_parquet(name, pattern, desc, out):
    fs = sorted(glob.glob(pattern))
    if not fs:
        return False
    df = pd.read_parquet(fs[0])
    lines = [f"# {name}", "", desc, "",
             f"Sampled from `{fs[0]}` ({len(fs)} file(s) match `{pattern}`); "
             f"this file: {len(df):,} rows.", "", "## Schema", "",
             "| column | dtype |", "| --- | --- |"]
    lines += [f"| {c} | {df[c].dtype} |" for c in df.columns]
    lines += ["", f"## First {N_ROWS} rows", ""]
    head = df.head(N_ROWS)
    lines += ["| " + " | ".join(head.columns) + " |",
              "| " + " | ".join(["---"] * len(head.columns)) + " |"]
    for _, r in head.iterrows():
        lines.append("| " + " | ".join(trunc(r[c]).replace("|", "\\|").replace("\n", " ") for c in head.columns) + " |")
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")
    return True


def sample_npz(name, pattern, desc, out):
    fs = sorted(glob.glob(pattern))
    if not fs:
        return False
    z = np.load(fs[0])
    lines = [f"# {name}", "", desc, "",
             f"Sampled from `{fs[0]}` ({len(fs)} file(s) match `{pattern}`).", "",
             "## Arrays", "", "| key | shape | dtype | row 0 (truncated) |", "| --- | --- | --- | --- |"]
    for k in z.files:
        a = z[k]
        r0 = a[0] if a.ndim else a
        lines.append(f"| {k} | {a.shape} | {a.dtype} | {trunc(np.array2string(np.asarray(r0), threshold=8, precision=3))} |")
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")
    return True


def sample_json(name, path, desc, out):
    if not Path(path).exists():
        return False
    j = json.load(open(path))
    lines = [f"# {name}", "", desc, "", f"From `{path}`.", "", "## Structure", "", "```"]
    for k, v in j.items():
        if isinstance(v, dict):
            ex = dict(list(v.items())[:2])
            lines.append(f"{k}: dict[{len(v)}], e.g. {trunc(json.dumps(ex))}")
        elif isinstance(v, list):
            lines.append(f"{k}: list[{len(v)}], e.g. {trunc(json.dumps(v[:2]))}")
        else:
            lines.append(f"{k}: {trunc(json.dumps(v))}")
    lines += ["```"]
    (out / f"{name.replace('.json','')}.md").write_text("\n".join(lines) + "\n")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_samples")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    index = ["# Data samples", "",
             "Auto-generated by `make_data_samples.py` — schema + first rows of every",
             "v2 dataset (regenerate after pipeline changes; absent = not yet built).", ""]
    for kind, sets, fn in (("positions (parquet)", PARQUET_SETS, sample_parquet),
                           ("featurized (npz)", NPZ_SETS, sample_npz),
                           ("manifests (json)", JSON_SETS, sample_json)):
        index.append(f"## {kind}")
        for name, pattern, desc in sets:
            ok = fn(name, pattern, desc, out)
            stem = name.replace(".json", "")
            index.append(f"- {'[' + name + '](' + stem + '.md)' if ok else name + ' — ABSENT'} — {desc}")
        index.append("")
    (out / "README.md").write_text("\n".join(index) + "\n")
    print(f"wrote samples to {out}/")


if __name__ == "__main__":
    main()
