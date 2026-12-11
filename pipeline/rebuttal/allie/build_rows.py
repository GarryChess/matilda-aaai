"""E4 step 1: pick the Allie eval rows and attach candidate Lichess game ids.

Sets (all rows pass the strict v2 KEEP masks):
  s2800  style_query, elo_self >= 2800          h2800  hi2800_query (all clean)
  s2500  style_query 2500-2800, 50k sample      h3k    hi3k_query (all clean; no gid tranche)
Game ids come from the row-identical gid re-extractions (style_raw_gid / hi2800_raw_gid),
keyed by (player, fen, target_move) as in eval/audit_siblings.py; candidates are kept
only if their ply also matches. Maia-3 NLL / top-1 per row are taken from the npz.

  python rebuttal/allie/build_rows.py [out=runs/allie/rows.parquet]
"""
import glob, hashlib, os, sys
from collections import defaultdict

import numpy as np, pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("RUN_ROOT", ".") + "/runs/allie/rows.parquet"
PDIR = {"style_query": "style_query_tc", "hi2800_query": "hi2800_query", "hi3k_query": "hi3k_query"}
COLS = ["player", "fen", "target_move", "ply", "elo_self", "elo_oppo", "time_class", "tc_base", "tc_inc", "clk_self"]
N2500, SEED = 50_000, 23


def h64(s):
    return np.fromiter((int.from_bytes(hashlib.blake2b(x.encode(), digest_size=8).digest(), "little")
                        for x in s), np.uint64, len(s))


def maia(z, idx):
    lg = z["maia_logits"][idx].astype(np.float32); lm = z["legal_mask"][idx].astype(bool)
    lg = np.where(lm, lg, -np.inf); lg -= lg.max(1, keepdims=True)
    lp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
    t = z["target"][idx]
    return -lp[np.arange(len(idx)), t], (lg.argmax(1) == t)


parts = []
for split, pdir in PDIR.items():
    for f in sorted(glob.glob(f"data/movehead_cache/{split}/*.npz")):
        base = os.path.basename(f)[:-4]
        z = np.load(f); keep = np.load(f"data/movehead_cache/exclusion_masks_v2/{base}.npy")
        e = z["elo_self"]
        if split == "style_query":
            sets = np.where(keep & (e >= 2800), "s2800", np.where(keep & (e >= 2500), "s2500", ""))
        else:
            sets = np.where(keep, "h2800" if split == "hi2800_query" else "h3k", "")
        idx = np.flatnonzero(sets != "")
        if not len(idx):
            continue
        df = pd.read_parquet(f"data/positions/{pdir}/{base.split('__')[1]}.parquet", columns=COLS)
        assert len(df) == len(e) and (df.elo_self.values == e).all(), f
        df = df.iloc[idx].reset_index(drop=True)
        df.insert(0, "set", sets[idx]); df.insert(0, "row", idx.astype(np.int32))
        df.insert(0, "shard_file", base + ".npz"); df.insert(0, "split", split)
        df["maia_nll"], df["maia_top1"] = maia(z, idx)
        parts.append(df)
    print(split, sum(len(p) for p in parts), flush=True)
rows = pd.concat(parts, ignore_index=True)
s25 = np.flatnonzero(rows.set.values == "s2500")
drop = np.setdiff1d(s25, np.random.default_rng(SEED).choice(s25, N2500, replace=False))
rows = rows.drop(index=drop).reset_index(drop=True)
print(rows.set.value_counts().to_dict(), flush=True)

# (player, fen, move) -> {(ply, game_id)} from the gid tranches, restricted to needed keys
rows["key"] = h64(rows.player + "\x00" + rows.fen + "\x00" + rows.target_move)
need = np.unique(rows.key.values); cand = defaultdict(set)
for pat in ("data/positions/style_raw_gid/*/part-*.parquet", "data/positions/hi2800_raw_gid/*/part-*.parquet"):
    for f in sorted(glob.glob(pat)):
        g = pd.read_parquet(f, columns=["player", "fen", "target_move", "ply", "game_id"])
        k = h64(g.player + "\x00" + g.fen + "\x00" + g.target_move)
        hit = np.flatnonzero(np.isin(k, need))
        for i in hit:
            cand[int(k[i])].add((int(g.ply.values[i]), g.game_id.values[i]))
    print(pat, len(cand), flush=True)
rows["game_ids"] = [" ".join(sorted({gid for p, gid in cand.get(int(k), ()) if p == ply}))
                    for k, ply in zip(rows.key.values, rows.ply.values)]
rows = rows.drop(columns="key")
n = rows.groupby("set").game_ids.apply(lambda s: ((s != "").mean().round(4), s.str.contains(" ").mean().round(4)))
print("gid coverage (any, ambiguous) by set:", n.to_dict(), flush=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
rows.to_parquet(OUT, index=False)
print("wrote", OUT, len(rows))
