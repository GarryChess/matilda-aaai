"""Build Stockfish annotation task shards for all 2800+ rows in featurized npz dirs.

For every npz shard with any elo_self >= --min-elo row: join the fen from the
row-identical parquet dir, convert cand_idx (side-to-move vocab) back to real
UCIs, and emit task parquets (src, row, fen, cands, dual). `dual` marks a
deterministic ~--dual-target subsample searched at two depths (depth-sensitivity
receipt). Rerunnable: --exclude-manifest skips npz shards already tasked (wave 2
covers shards featurized after wave 1).

  .venv/bin/python annotate/build_sf_tasks.py --out data/sf_tasks/wave1
"""
from __future__ import annotations
import argparse, glob, hashlib, json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, "lib")
from move_vocab import _build_vocab, mirror_uci

VOCAB = _build_vocab()
# (npz dir, parquet dir with fen — row-identical, verified by the orchestrator)
DEFAULT_SOURCES = [("style_support", "style_support_tc"), ("style_query", "style_query_tc"),
                   ("style_heldout", "style_heldout_tc"), ("base_extra", "base_extra")]


def cands_for(row_idx, ci, cv, white):
    out = []
    for j in range(ci.shape[1]):
        if cv[row_idx, j] <= 0 or ci[row_idx, j] < 0:
            out.append("")
        else:
            u = VOCAB[int(ci[row_idx, j])]
            out.append(u if white else mirror_uci(u))
    return out


def run(args):
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.exclude_manifest:
        for m in args.exclude_manifest.split(","):
            done.update(json.load(open(m))["npz_shards"])
    buf = {k: [] for k in ("src", "row", "fen", "cands")}
    covered, part, total = [], 0, 0

    def flush(force=False):
        nonlocal buf, part
        while len(buf["src"]) >= args.rows_per_task or (force and buf["src"]):
            take = {k: v[:args.rows_per_task] for k, v in buf.items()}
            buf = {k: v[args.rows_per_task:] for k, v in buf.items()}
            df = pd.DataFrame(take)
            key = df.src + "#" + df.row.astype(str)
            df["dual"] = [int(hashlib.md5(k.encode()).hexdigest(), 16) % args.dual_mod == 0 for k in key]
            df.to_parquet(out_dir / f"task_{part:05d}.parquet", index=False)
            part += 1
            if force and not buf["src"]:
                break

    sources = ([tuple(s.split("=")) if "=" in s else (s, s) for s in args.sources.split(",")]
               if args.sources else DEFAULT_SOURCES)
    for npz_dir, pq_dir in sources:
        for npz in sorted(glob.glob(f"data/movehead_cache/{npz_dir}/*.npz")):
            stem = npz.split("__")[-1].replace(".npz", "")
            src = f"{npz_dir}//{stem}"
            if src in done:
                continue
            z = np.load(npz)
            elo = z["elo_self"]
            mask = elo >= args.min_elo
            if args.human_only:
                mf = Path("data/movehead_cache/exclusion_masks") / (Path(npz).stem + ".npy")
                if mf.exists():
                    keep = np.load(mf)
                    assert len(keep) == len(elo), f"mask misaligned {src}"
                    mask &= keep
            if args.rapid_only:
                if "tc_base" in z and z["tc_base"].any():
                    tb, ti = z["tc_base"], z["tc_inc"]
                else:
                    tdf = pd.read_parquet(f"data/positions/{pq_dir}/{stem}.parquet", columns=["tc_base", "tc_inc"])
                    tb, ti = tdf.tc_base.values, tdf.tc_inc.values
                mask = mask & ((tb + 40 * ti) >= 480)  # Lichess duration rule: rapid
            if not mask.any():
                covered.append(src); continue
            pqf = f"data/positions/{pq_dir}/{stem}.parquet"
            fen = pd.read_parquet(pqf, columns=["fen"]).fen.values
            assert len(fen) == len(elo), f"misaligned {src}"
            ci, cv = z["cand_idx"], z["cand_valid"]
            for i in np.nonzero(mask)[0]:
                white = fen[i].split()[1] == "w"
                buf["src"].append(src); buf["row"].append(int(i))
                buf["fen"].append(fen[i]); buf["cands"].append(cands_for(i, ci, cv, white))
                total += 1
            covered.append(src)
            flush()
    flush(force=True)
    json.dump({"npz_shards": covered, "rows": total, "tasks": part,
               "min_elo": args.min_elo}, open(out_dir / "manifest.json", "w"), indent=1)
    print(f"{total:,} rows >= {args.min_elo} across {len(covered)} npz shards -> {part} task files in {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-elo", type=int, default=2800, dest="min_elo")
    ap.add_argument("--rows-per-task", type=int, default=8000, dest="rows_per_task")
    ap.add_argument("--dual-mod", type=int, default=12, dest="dual_mod",
                    help="1/mod of rows get the dual-depth search (~100k at 1.2M rows)")
    ap.add_argument("--exclude-manifest", default=None, dest="exclude_manifest")
    ap.add_argument("--rapid-only", action="store_true", dest="rapid_only")
    ap.add_argument("--human-only", action="store_true", dest="human_only",
                    help="drop BOT/TOS rows via data/movehead_cache/exclusion_masks (canonical filter)")
    ap.add_argument("--sources", default=None, help="comma list of dirs where npz dir == parquet dir (e.g. hi2800_support,hi2800_query,hi2800_heldout)")
    run(ap.parse_args())
