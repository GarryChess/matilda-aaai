"""Maia-3 79M featurization of one positions shard (item 3 of the camera-ready audit: Matilda
with a stronger frozen prior). Identical per-row code to rebuttal/featurize_fix.py (the 23M
re-featurization), with the model set by MAIA_MODEL (default 79m) and the hidden width taken
from the model. Only rows kept by the strict v2 mask are run; excluded rows get zero
placeholders (target -1) so row indices stay aligned with masks and engine sidecars.

Inputs : <positions parquet> (data/positions/...), <mask npy> (exclusion_masks_v2; absent = keep all)
Output : <out npz> with the same keys as the 23M caches (data/movehead_cache/<split>/...);
         written atomically, so a finished shard is skipped on requeue.
Feeds  : m79 training/eval caches -> numbers.json section `m79` (supplement table, draft text).

  python rebuttal/m79/featurize_m79.py <positions parquet> <out npz> <mask npy> [--limit N]
  ... [--part i --of k]: only the i-th of k contiguous row blocks, written to <out>.p<i>of<k>.npz
  (large monthly shards, e.g. loelo_train); merge_parts_m79.py assembles <out npz>.
"""
import os, sys, time

import numpy as np, pandas as pd, chess

sys.path.insert(0, "lib")
from maia3_wrapper import Maia3Wrapper
from phase import game_phase
from move_vocab import legal_mask, move_index

args = [a for a in sys.argv[1:] if not a.startswith("--")]
src, dst, mask = args[:3]
LIMIT = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0
PART = (int(sys.argv[sys.argv.index("--part") + 1]), int(sys.argv[sys.argv.index("--of") + 1])) if "--part" in sys.argv else None
if PART:
    dst = f"{dst[:-4]}.p{PART[0]}of{PART[1]}.npz"
if os.path.exists(dst) and not LIMIT:
    sys.exit(0)
K = 16
PHASE = {"opening": 0, "middlegame": 1, "endgame": 2}
m3 = Maia3Wrapper(model=os.environ.get("MAIA_MODEL", "79m"), device="cpu", top_k=K,
                  capture_hidden=True, capture_importance=True)
df = pd.read_parquet(src)
keep = np.load(mask) if os.path.exists(mask) else np.ones(len(df), bool)
assert len(keep) == len(df), (len(keep), len(df))
if LIMIT:
    keep = keep & (np.cumsum(keep) <= LIMIT)
if PART:
    lo, hi = len(df) * PART[0] // PART[1], len(df) * (PART[0] + 1) // PART[1]
    blk = np.zeros(len(df), bool); blk[lo:hi] = True
    keep = keep & blk
n = len(df)
c = None
t0 = time.time()
for i in np.nonzero(keep)[0]:
    row = df.iloc[i]
    board = chess.Board(row.fen); white = board.turn == chess.WHITE
    hist = [h for h in (row.board_history or "").split("|") if h] or None
    r = m3.infer(board, elo_self=int(row.elo_self), elo_oppo=int(row.elo_oppo), board_history=hist)
    if c is None:  # allocate once the hidden width is known
        hd = int(np.asarray(r.hidden).size)
        c = dict(maia_logits=np.zeros((n, 4352), np.float16), maia_hidden=np.zeros((n, hd), np.float16),
                 maia_importance=np.zeros((n, 8, 8), np.float16), legal_mask=np.zeros((n, 4352), np.int8),
                 cand_idx=np.full((n, K), -1, np.int64), cand_logit=np.zeros((n, K), np.float32),
                 cand_valid=np.zeros((n, K), np.float32), target=np.full(n, -1, np.int64),
                 elo_self=df.elo_self.values.astype(np.int32), elo_oppo=df.elo_oppo.values.astype(np.int32),
                 ply=df.ply.values.astype(np.int32), phase=np.ones(n, np.int8), win_prob=np.zeros(n, np.float32),
                 player_id=(df.player_id.values if "player_id" in df else np.full(n, -1)).astype(np.int32),
                 tc_base=(df.tc_base.values if "tc_base" in df else np.zeros(n)).astype(np.int32),
                 tc_inc=(df.tc_inc.values if "tc_inc" in df else np.zeros(n)).astype(np.int32))
    for j, u in enumerate([u for u, _ in r.top_moves[:K]]):
        vi = move_index(u, white)
        if vi is not None:
            c["cand_idx"][i, j] = vi; c["cand_logit"][i, j] = r.logit(u); c["cand_valid"][i, j] = 1.0
    t = move_index(row.target_move, white)
    c["target"][i] = t if t is not None else -1
    c["maia_logits"][i] = np.asarray(r.logits, np.float16).reshape(-1)[:4352]
    c["maia_hidden"][i] = np.asarray(r.hidden, np.float16).reshape(-1)
    if r.importance is not None:
        c["maia_importance"][i] = np.asarray(r.importance, np.float16).reshape(8, 8)
    c["legal_mask"][i] = legal_mask(board)
    c["phase"][i] = PHASE.get(game_phase(board), 1); c["win_prob"][i] = r.win_prob
if LIMIT:
    k = int(keep.sum())
    print(f"timing: {k} rows in {time.time() - t0:.1f}s = {(time.time() - t0) / max(k, 1):.3f} s/row; hidden={c['maia_hidden'].shape[1]}", flush=True)
    sys.exit(0)
if c is None:  # no kept rows: an all-placeholder shard (hidden width from the 23M cache is irrelevant)
    c = dict(target=np.full(n, -1, np.int64))
os.makedirs(os.path.dirname(dst), exist_ok=True)
np.savez_compressed(dst + ".part.npz", **c)
os.replace(dst + ".part.npz", dst)
print(f"{dst}: {int(keep.sum())}/{n} rows", flush=True)
