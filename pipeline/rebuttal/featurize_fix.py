"""Re-featurize one positions shard with Maia-3 23M (the July featurizer's per-row code,
extract/featurize_maia3_only.py), for the splits whose July cache does not match Maia-3
(hi3k_*, lostyle_*). Only rows kept by the strict v2 mask are run; excluded rows get
zero placeholders (target -1) so row indices stay aligned with masks and sidecars.

  python rebuttal/featurize_fix.py <positions parquet> <out npz> <mask npy>
"""
import os, sys

import numpy as np, pandas as pd, chess

sys.path.insert(0, "lib")
from maia3_wrapper import Maia3Wrapper
from phase import game_phase
from move_vocab import legal_mask, move_index

src, dst, mask = sys.argv[1:4]
if os.path.exists(dst):
    sys.exit(0)
K = 16
PHASE = {"opening": 0, "middlegame": 1, "endgame": 2}
m3 = Maia3Wrapper(model="23m", device="cpu", top_k=K, capture_hidden=True, capture_importance=True)
df = pd.read_parquet(src)
keep = np.load(mask) if os.path.exists(mask) else np.ones(len(df), bool)
assert len(keep) == len(df), (len(keep), len(df))
n = len(df)
c = dict(maia_logits=np.zeros((n, 4352), np.float16), maia_hidden=np.zeros((n, 512), np.float16),
         maia_importance=np.zeros((n, 8, 8), np.float16), legal_mask=np.zeros((n, 4352), np.int8),
         cand_idx=np.full((n, K), -1, np.int64), cand_logit=np.zeros((n, K), np.float32),
         cand_valid=np.zeros((n, K), np.float32), target=np.full(n, -1, np.int64),
         elo_self=df.elo_self.values.astype(np.int32), elo_oppo=df.elo_oppo.values.astype(np.int32),
         ply=df.ply.values.astype(np.int32), phase=np.ones(n, np.int8), win_prob=np.zeros(n, np.float32),
         player_id=(df.player_id.values if "player_id" in df else np.full(n, -1)).astype(np.int32),
         tc_base=(df.tc_base.values if "tc_base" in df else np.zeros(n)).astype(np.int32),
         tc_inc=(df.tc_inc.values if "tc_inc" in df else np.zeros(n)).astype(np.int32))
for i in np.nonzero(keep)[0]:
    row = df.iloc[i]
    board = chess.Board(row.fen); white = board.turn == chess.WHITE
    hist = [h for h in (row.board_history or "").split("|") if h] or None
    r = m3.infer(board, elo_self=int(row.elo_self), elo_oppo=int(row.elo_oppo), board_history=hist)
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
os.makedirs(os.path.dirname(dst), exist_ok=True)
np.savez_compressed(dst + ".part.npz", **c)
os.replace(dst + ".part.npz", dst)
print(f"{dst}: {int(keep.sum())}/{n} rows", flush=True)
