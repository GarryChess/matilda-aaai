"""E4b step 2 (GPU): Allie-Adaptive-Search on the sampled rows, with Allie's own code.

Uses evaluation.decode.AdaptiveMCTS exactly as Allie's evaluate.py does for
`--decode adaptive-mcts` (defaults: 50 rollouts on average, the budget set per position from
Allie's predicted think time, c_puct 1.25 scaled by sqrt(50/n), KL-regularized policy
improvement over the root, fp32), under torch.inference_mode. Search is deterministic (no
sampling; the top move is the argmax, as Allie's decode()). Per row we keep: search top-1,
the improved-policy probability of the human move (-> "search NLL", not a calibrated
likelihood), the number of rollouts, and the plain-policy top-1 recomputed in the same pass.

Worker W of N takes sample_id % N == W, in chunks of 50 rows (out/w{W}_c{k}.npz); finished
chunks are skipped, so preemption is harmless. N workers share one GPU to keep it busy.
REPEAT=1 re-scores the first 200 sample ids into repeat/ (stability check).
--check: Allie's decode() on a few rows must return the recorded search top move.

  python rebuttal/allie/search_allie.py W N [--check]
"""
import os, sys, time, types

import chess, numpy as np, pandas as pd, torch
from omegaconf import OmegaConf

ENV = os.environ.get("RUN_ROOT", ".") + "/env"
RUN = os.environ.get("ALLIE_RUN", os.environ.get("RUN_ROOT", ".") + "/runs/allie_search")
sys.path.insert(0, f"{ENV}/allie_src/allie_v1/src")
from modeling.data import Game, UCITokenizer  # noqa: E402
from modeling.model import initialize_model  # noqa: E402 (imports transformers before the stubs below)
for name in ("openai", "openai_api_cache"):  # only the GPT-3.5 baseline in decode.py needs these
    sys.modules[name] = types.SimpleNamespace(OpenAIAPICache=object)
from evaluation.decode import AdaptiveMCTS  # noqa: E402

W, N = int(sys.argv[1]), int(sys.argv[2])
REPEAT, CH = os.environ.get("REPEAT") == "1", 50
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(42)
cfg = OmegaConf.load(f"{ENV}/allie_src/allie_v1/pretrain_config/medium.yaml")
cfg.model_config.use_pretrained = False
tok = UCITokenizer(**cfg.data_config.tokenizer_config)
model = initialize_model(tok, **cfg.model_config).eval()
model.load_state_dict(torch.load(f"{ENV}/allie_weights/medium/model_only.pt", map_location="cpu", mmap=True))
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(dev)
mcts = AdaptiveMCTS(model, tok, sample=False, device=dev, precision="float32")

s = pd.read_parquet(f"{RUN}/sample.parquet")
s = s[s.sample_id < 200] if REPEAT else s
s = s[s.sample_id % N == W].reset_index(drop=True)
if os.environ.get("MAX_ROWS"):
    s = s.iloc[:int(os.environ["MAX_ROWS"])]
odir = f"{RUN}/{'repeat' if REPEAT else 'out'}"
os.makedirs(odir, exist_ok=True)


def game_of(r):
    mv = r.prefix.split()
    return Game(r.tc, int(r.welo), int(r.belo), None, False, mv, [0] * len(mv))


@torch.inference_mode()
def run(r):
    g = game_of(r); legal = g.legal_moves
    n0 = mcts.total_rollouts
    p = mcts.score_full(g, legal).legal_move_probabilities.float()
    n = mcts.total_rollouts - n0
    lg = mcts.model(**{k: v.to(dev) for k, v in tok.pad_and_collate([g]).items()})["logits"][0, -1].float().cpu()
    li = torch.tensor([tok.token_to_id[u] for u in legal])
    t = legal.index(r.target_move)
    return (int(p.argmax().item() == t), -float(torch.log(p[t].clamp_min(1e-12))), n,
            int(lg[li].argmax().item() == t), legal[int(p.argmax())])


if "--check" in sys.argv:
    with torch.inference_mode():
        for r in s.head(3).itertuples():
            a = run(r)[4]; b = mcts.decode(game_of(r))
            print(f"check sample {r.sample_id}: recorded {a} decode() {b} {'OK' if a == b else 'MISMATCH'}", flush=True)

for k in range(0, len(s), CH):
    path = f"{odir}/w{W}_c{k // CH:04d}.npz"
    if os.path.exists(path):
        continue
    t0, o = time.time(), []
    for r in s.iloc[k:k + CH].itertuples():
        o.append((r.sample_id, *run(r)[:4]))
    o = np.array(o)
    np.savez(path + ".tmp.npz", sample_id=o[:, 0].astype(np.int64), search_top1=o[:, 1].astype(bool),
             search_nll=o[:, 2].astype(np.float32), n_sims=o[:, 3].astype(np.int32), policy_top1=o[:, 4].astype(bool))
    os.replace(path + ".tmp.npz", path)
    print(f"w{W} {os.path.basename(path)}: {len(o)} rows, {(time.time() - t0) / len(o):.2f} s/row, "
          f"mean sims {o[:, 3].mean():.1f}, top1 search {o[:, 1].mean():.3f} policy {o[:, 4].mean():.3f}", flush=True)
print(f"w{W} done", flush=True)
