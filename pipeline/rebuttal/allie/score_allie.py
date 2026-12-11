"""E4 step 4: Allie (ICLR 2025, medium/best.pt) policy-only scores on the matched rows.

Allie's input is [white Elo, black Elo, time-control token, moves from the start] (Elos
clamped to [500, 3000] inside the model; time controls outside its 24 blitz tokens map to
<UNK>; no clocks in the input). One causal forward per game scores every row of that game:
the logits at position 2+k are Allie's prediction for move k. P(move) is the softmax over
legal moves (as in Allie's Policy decoder); legal_mass is the softmax mass on legal moves
over all 1968 move tokens. Writes out/chunk_XXXX.npz (row_id, allie_nll, allie_top1,
allie_legal_mass, allie_tc_known); rows already in a chunk are skipped, so preemption (or a
later matched.parquet with more rows) is harmless.
--check first compares against Allie's own per-prefix scoring path on a few rows.

  python rebuttal/allie/score_allie.py [--check]
"""
import glob, os, sys

import chess, numpy as np, pandas as pd, torch
from omegaconf import OmegaConf

ENV = os.environ.get("RUN_ROOT", ".") + "/env"
RUN = os.environ.get("ALLIE_RUN", os.environ.get("RUN_ROOT", ".") + "/runs/allie")
sys.path.insert(0, f"{ENV}/allie_src/allie_v1/src")
from modeling.data import Game, UCITokenizer  # noqa: E402
from modeling.model import initialize_model  # noqa: E402
from modeling.moves import NUM_CHESS_MOVES  # noqa: E402

CHUNK, BATCH = 2000, 32
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
cfg = OmegaConf.load(f"{ENV}/allie_src/allie_v1/pretrain_config/medium.yaml")
cfg.model_config.use_pretrained = False  # weights come from the checkpoint
tok = UCITokenizer(**cfg.data_config.tokenizer_config)
model = initialize_model(tok, **cfg.model_config).eval()
# model_only.pt = best.pt["model"] (the optimizer state dropped; same tensors)
model.load_state_dict(torch.load(f"{ENV}/allie_weights/medium/model_only.pt", map_location="cpu", mmap=True))
model = model.to(dev)
L = tok.max_length

m = pd.read_parquet(f"{RUN}/matched.parquet")
rows = pd.read_parquet(f"{RUN}/rows.parquet", columns=["fen", "target_move"])
games = pd.read_parquet(f"{RUN}/games_uci.parquet").set_index("game_id")
m = m[m.ply + 3 <= L].sort_values(["game_id", "ply"]).reset_index(drop=True)
done = glob.glob(f"{RUN}/out/chunk_*.npz")  # rows already scored (survives preemption and new matches)
if done:
    m = m[~m.row_id.isin(np.concatenate([np.load(f)["row_id"] for f in done]))].reset_index(drop=True)
gids = m.game_id.unique()[:int(os.environ.get("ALLIE_MAX_GAMES", 10**9))]
print(f"{len(m):,} rows in {len(gids):,} games left on {dev} ({len(done)} chunks done)", flush=True)


def game_of(gid, k=None):
    g = games.loc[gid]; mv = g.uci.split()
    mv = mv if k is None else mv[:k]
    return Game(g.tc, int(g.welo), int(g.belo), None, False, mv, [0] * len(mv))


@torch.no_grad()
def logits_for(batch_gids, need):
    """Last-dim move logits for every (game, ply) in need[gid], one forward per game."""
    seqs = [tok.tokenize(game_of(g), add_termination=False, add_value=False).astype(np.int64)[:max(need[g]) + 3]
            for g in batch_gids]
    T = max(map(len, seqs))
    ids = torch.full((len(seqs), T), tok.pad_token_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.from_numpy(s & 0x3FFF)
    att = (ids != tok.pad_token_id)
    pos = (att.long().cumsum(-1) - 1).clamp(0)
    out = model(input_ids=ids.to(dev), attention_mask=att.float().to(dev), position_ids=pos.to(dev))
    lg = out["logits"].float()
    return {g: lg[i, [2 + k for k in need[g]]].cpu() for i, g in enumerate(batch_gids)}


def score(lg, fen, target):
    legal = [mv.uci() for mv in chess.Board(fen).legal_moves]
    li = torch.tensor([tok.token_to_id[u] for u in legal])
    lp = torch.log_softmax(lg[li], 0)
    t = legal.index(target)
    mass = torch.softmax(lg[:NUM_CHESS_MOVES], 0)[li].sum().item()
    return -lp[t].item(), int(lp.argmax().item() == t), mass


if "--check" in sys.argv:  # Allie's Policy.score_full path: pad_and_collate([prefix]) -> logits[0, -1]
    worst = 0.0
    for gid in gids[:8]:
        ks = m.ply[m.game_id == gid].tolist()[:3]
        lg = logits_for([gid], {gid: ks})[gid]
        for j, k in enumerate(ks):
            gm = game_of(gid, k)
            batch = {a: v.to(dev) for a, v in tok.pad_and_collate([gm]).items()}
            with torch.no_grad():
                ref_lg = model(**batch)["logits"][0, -1].float().cpu()
            li = torch.tensor([tok.token_to_id[u] for u in gm.legal_moves])
            worst = max(worst, (torch.softmax(lg[j][li], 0) - torch.softmax(ref_lg[li], 0)).abs().max().item())
    print(f"check vs Allie Policy.score_full path: max |dp| = {worst:.2e}", flush=True)

os.makedirs(f"{RUN}/out", exist_ok=True)
fen, tgt = rows.fen.values, rows.target_move.values
for c0 in range(0, len(gids), CHUNK):
    path = f"{RUN}/out/chunk_{len(done) + c0 // CHUNK:04d}.npz"
    cg = gids[c0:c0 + CHUNK]; sub = m[m.game_id.isin(cg)]
    need = sub.groupby("game_id").ply.apply(list).to_dict()
    cg = sorted(cg, key=lambda g: max(need[g]))  # length-bucketed batches
    res = {}
    for b in range(0, len(cg), BATCH):
        res.update(logits_for(cg[b:b + BATCH], need))
    o = []
    for g, grp in sub.groupby("game_id"):
        for j, (rid, k) in enumerate(zip(grp.row_id.values, grp.ply.values)):
            o.append((rid, *score(res[g][need[g].index(k)], fen[rid], tgt[rid])))
    o = np.array(o, dtype=np.float64)
    tc_known = sub.set_index("row_id").loc[o[:, 0].astype(int)].tc.map(lambda s: s in tok.token_to_id).values
    np.savez(path + ".tmp.npz", row_id=o[:, 0].astype(np.int64), allie_nll=o[:, 1].astype(np.float32),
             allie_top1=o[:, 2].astype(bool), allie_legal_mass=o[:, 3].astype(np.float32), allie_tc_known=tc_known)
    os.replace(path + ".tmp.npz", path)
    print(f"{os.path.basename(path)} done: {len(o)} rows, mean nll {o[:, 1].mean():.4f}", flush=True)
print("done", len(glob.glob(f"{RUN}/out/chunk_*.npz")), "chunks", flush=True)
