"""Famous-players appendix: Allie (ICLR 2025, medium/best.pt) policy-only scores on the champions'
decisions, with the protocol of rebuttal/allie/score_allie.py (one causal forward per game; P(move) =
softmax over legal moves; Elo inputs clamped to [500, 3000] inside the model).

Inputs per game (famous/fm_games.parquet, private): moves from the start, both players' ratings on
the Lichess scale (offset 0 of famous/fm_positions.py: recorded FIDE standard -> Lichess blitz via
fm_conversion_standard.json, or the assigned FIDE-2700 / FIDE-2500 equivalents), and a time-control
token: "180+2" for blitz-type games; rapid, classical, simul and blindfold games have no Allie token
(its vocabulary holds blitz controls only) and get <UNK>, as in the rebuttal evaluation. Allie's
context (512 tokens in the medium configuration) covers every champion decision; any beyond it would
be skipped and counted.

Output (private, cluster only): famous/log/allie/allie.parquet keyed by (player, game_key, ply):
allie_nll, allie_top1, allie_played_p, allie_legal_mass, allie_tc_known, and Allie's top-16 legal
moves (UCI) with probabilities.

  ../env/venv/bin/python famous/fm_allie.py       (from code/ on the cluster; CPU)
"""
import glob, os, sys

import chess, numpy as np, pandas as pd, torch
from omegaconf import OmegaConf

R = os.environ["RUN_ROOT"]
ENV = f"{R}/env"
sys.path.insert(0, f"{ENV}/allie_src/allie_v1/src")
from modeling.data import Game, UCITokenizer  # noqa: E402
from modeling.model import initialize_model  # noqa: E402
from modeling.moves import NUM_CHESS_MOVES  # noqa: E402

OUT = f"{R}/famous/log/allie"; os.makedirs(OUT, exist_ok=True)
torch.set_grad_enabled(False)
cfg = OmegaConf.load(f"{ENV}/allie_src/allie_v1/pretrain_config/medium.yaml")
cfg.model_config.use_pretrained = False
tok = UCITokenizer(**cfg.data_config.tokenizer_config)
model = initialize_model(tok, **cfg.model_config).eval()
model.load_state_dict(torch.load(f"{ENV}/allie_weights/medium/model_only.pt", map_location="cpu", mmap=True))
L = tok.max_length
conv = __import__("json").load(open(f"{R}/famous/fm_conversion_standard.json"))
lich = lambda f: int(round(conv["slope"] * f + conv["intercept"]))
G = pd.read_parquet(f"{R}/famous/fm_games.parquet").drop_duplicates(["game_key", "champion"]).set_index(["game_key", "champion"])
rows = pd.concat([pd.read_parquet(p, columns=["champion", "game_key", "ply", "fen", "target_move"])
                  for d in ("fast_0", "classical_0", "simul_0", "blindfold_0")
                  for p in sorted(glob.glob(f"{R}/code/data/positions/fm_{d}/positions_*.parquet"))], ignore_index=True)
print(f"{len(rows):,} decisions; {int((rows.ply + 3 > L).sum()):,} beyond Allie's context", flush=True)
rows = rows[rows.ply + 3 <= L]
TCTOK = {"blitz": "180+2", "rapid": "900+10", "classical": "5400+30", "simul": "5400+30", "blindfold": "5400+30"}

recs = []
for n, ((gk, ck), grp) in enumerate(rows.groupby(["game_key", "champion"])):
    g = G.loc[(gk, ck)]
    tc = TCTOK[g.time_class]  # strings outside Allie's blitz tokens map to <UNK> in its tokenizer
    mv = g.uci.split()
    game = Game(tc, lich(g.fide_white), lich(g.fide_black), None, False, mv, [0] * len(mv))
    need = grp.ply.tolist()
    s = tok.tokenize(game, add_termination=False, add_value=False).astype(np.int64)[:max(need) + 3]
    ids = torch.from_numpy(s & 0x3FFF)[None]
    att = torch.ones_like(ids).float(); pos = torch.arange(ids.shape[1])[None]
    lg = model(input_ids=ids, attention_mask=att, position_ids=pos)["logits"][0].float()
    for _, r in grp.iterrows():
        x = lg[2 + int(r.ply)]
        legal = [m.uci() for m in chess.Board(r.fen).legal_moves]
        li = torch.tensor([tok.token_to_id[u] for u in legal])
        lp = torch.log_softmax(x[li], 0)
        t = legal.index(r.target_move)
        top = torch.topk(lp, min(16, len(legal)))
        recs.append({"player": ck, "game_key": gk, "ply": int(r.ply), "allie_nll": float(-lp[t]),
                     "allie_top1": bool(lp.argmax() == t), "allie_played_p": float(lp[t].exp()),
                     "allie_legal_mass": float(torch.softmax(x[:NUM_CHESS_MOVES], 0)[li].sum()),
                     "allie_tc_known": tc in tok.token_to_id,
                     "allie_top16_uci": [legal[i] for i in top.indices.tolist()],
                     "allie_top16_p": top.values.exp().numpy().astype(np.float32)})
    if (n + 1) % 1000 == 0:
        print(f"{n+1} games", flush=True)
pd.DataFrame(recs).to_parquet(f"{OUT}/allie.parquet.part", index=False)
os.replace(f"{OUT}/allie.parquet.part", f"{OUT}/allie.parquet")
print("done", len(recs), flush=True)
