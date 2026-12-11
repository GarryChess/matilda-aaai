"""E3-6 input cache for the Maia-3 fine-tune: one compact npz per movehead shard, strict
v2-clean rows only, in exactly the form the paper fed Maia-3 (lib/maia3_wrapper.py).

Per kept row: `planes` (8,64) int8 = piece code 1..12 per square for the last 8 boards
(oldest first, front-padded with the earliest, each in its own side-to-move frame, as
maia3.dataset.tokenize_board / get_historical_tokens), `legal` (packbits of the npz
legal_mask), `tgt`, `es`, `eo`, `row`, and the frozen-Maia-3 baseline from the cached
fp16 logits (`nll3`, `t13`) so evals need no second pass over the 4352-d blocks.

Train splits: hi2800_support, hi3k_support (all clean rows), style_support, base_extra
(clean rows with elo_self >= 2800). Query splits: style_query, hi2800_query, hi3k_query
(all clean rows). Resumable (existing outputs are skipped).

  WORKERS=64 python rebuttal/maia_ft/build_cache.py [split ...]
"""
import glob, os, sys
from multiprocessing import Pool

import numpy as np

CACHE = os.environ.get("CACHE", os.environ.get("RUN_ROOT", ".") + "/cache/maia_ft")
MASK_DIR = os.environ.get("MASK_DIR", "data/movehead_cache/exclusion_masks_v2")
WORKERS = int(os.environ.get("WORKERS", "16"))
LIMIT = int(os.environ.get("LIMIT", "0"))  # >0: shards per split (smoke)
MIN_ELO = {"style_support": 2800, "base_extra": 2800}
TRAIN = ("style_support", "base_extra", "hi2800_support", "hi3k_support")
QUERY = ("style_query", "hi2800_query", "hi3k_query")
PDIR = {"style_support": "style_support_tc", "style_query": "style_query_tc", "style_heldout": "style_heldout_tc"}
H = 8


def codes(board):
    import chess
    if board.turn == chess.BLACK:
        board = board.mirror()
    a = np.zeros(64, np.int8)
    for sq, p in board.piece_map().items():
        a[sq] = p.piece_type + (6 if p.color == chess.BLACK else 0)
    return a


def planes_for(fen, hist):
    """Maia3Wrapper.infer's board stack: valid history FENs + current, last H, front-padded."""
    import chess
    bs = []
    for h in (hist or "").split("|"):
        if not h:
            continue
        try:
            bs.append(codes(chess.Board(h)))
        except ValueError:
            continue
    bs.append(codes(chess.Board(fen)))
    bs = bs[-H:]
    return np.stack([bs[0]] * (H - len(bs)) + bs)


def do_shard(f):
    import pandas as pd
    split, base = f.split("/")[-2], os.path.basename(f)
    dst = f"{CACHE}/{split}/{base}"
    if os.path.exists(dst):
        return base, -1, 0
    z = np.load(f)
    tgt, es = z["target"], z["elo_self"]
    keep = np.load(f"{MASK_DIR}/{base[:-4]}.npy") & (tgt >= 0)
    if split in MIN_ELO:
        keep &= es >= MIN_ELO[split]
    rows = np.nonzero(keep)[0].astype(np.int32)
    out = dict(row=rows, tgt=tgt[rows].astype(np.int16), es=es[rows].astype(np.int16),
               eo=z["elo_oppo"][rows].astype(np.int16))
    nbad = 0
    if len(rows):
        lm = z["legal_mask"][rows].astype(bool)
        nbad = int((~lm[np.arange(len(rows)), out["tgt"]]).sum())  # target not legal (should be 0)
        df = pd.read_parquet(f"data/positions/{PDIR.get(split, split)}/{base.split('__')[1][:-4]}.parquet",
                             columns=["fen", "board_history", "elo_self", "elo_oppo"])
        assert len(df) == len(tgt) and (df.elo_self.values[rows] == es[rows]).all(), f"misaligned {f}"
        out["planes"] = np.stack([planes_for(df.fen.values[r], df.board_history.values[r]) for r in rows])
        out["legal"] = np.packbits(lm, axis=1)
        if split in QUERY:
            ml = z["maia_logits"][rows].astype(np.float32)
            ml[~lm] = -np.inf
            mx = ml.max(1, keepdims=True)
            lse = mx[:, 0] + np.log(np.exp(ml - mx).sum(1))
            out["nll3"] = (lse - ml[np.arange(len(rows)), out["tgt"]]).astype(np.float32)
            out["t13"] = ml.argmax(1) == out["tgt"]
    else:
        out["planes"] = np.zeros((0, H, 64), np.int8); out["legal"] = np.zeros((0, 544), np.uint8)
        if split in QUERY:
            out["nll3"] = np.zeros(0, np.float32); out["t13"] = np.zeros(0, bool)
    os.makedirs(f"{CACHE}/{split}", exist_ok=True)
    np.savez(dst[:-4] + ".tmp.npz", **out)
    os.replace(dst[:-4] + ".tmp.npz", dst)
    return base, len(rows), nbad


def main():
    splits = sys.argv[1:] or list(TRAIN + QUERY)
    fs = []
    for s in splits:
        g = sorted(glob.glob(f"data/movehead_cache/{s}/*.npz"))
        fs += g[:LIMIT] if LIMIT else g
    tot = bad = 0
    with Pool(WORKERS) as p:
        for i, (b, n, nb) in enumerate(p.imap_unordered(do_shard, fs, chunksize=1)):
            tot += max(n, 0); bad += nb
            if i % 50 == 0 or nb:
                print(f"{i + 1}/{len(fs)} {b} rows={n} illegal_tgt={nb} total_new={tot}", flush=True)
    print(f"done: {len(fs)} shards, {tot} new rows, illegal targets {bad}", flush=True)


if __name__ == "__main__":
    main()
