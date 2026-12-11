"""Lean LOCAL Maia-3-only featurizer (no Stockfish — depth is flat and SF adds ~+0.4%,
so this resolves the architecture-scaling question for free). Processes a range of
position shards -> npz with maia_logits/hidden/importance + candidate + target/elo/ctx.
Run several in parallel over disjoint --shard-start/--shard-count ranges.
"""
from __future__ import annotations
import argparse, os, glob
from pathlib import Path
import numpy as np


def run(args):
    import chess
    import pandas as pd
    from maia3_wrapper import Maia3Wrapper
    from phase import game_phase
    from move_vocab import legal_mask, move_index

    if args.manifest:
        shards = [l.strip() for l in open(args.manifest) if l.strip()]
    else:
        shards = sorted(glob.glob(f"{args.positions.rstrip('/')}/positions_*.parquet"))
        shards = shards[args.shard_start:args.shard_start + args.shard_count] if args.shard_count else shards[args.shard_start:]
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    K = args.top_k
    phase_id = {"opening": 0, "middlegame": 1, "endgame": 2}
    m3 = Maia3Wrapper(model=args.maia_model, device=args.device, top_k=K,
                      capture_hidden=True, capture_importance=True)

    for sp in shards:
        tag = f"{Path(sp).parent.name}__{Path(sp).stem}"   # unique across sources
        dst = out_dir / f"{tag}.npz"
        if dst.exists():
            print(f"[{tag}] done", flush=True); continue
        df = pd.read_parquet(sp)
        cols = {k: [] for k in ("maia_logits", "maia_hidden", "maia_importance", "legal_mask",
                                "cand_idx", "cand_logit", "cand_valid", "target", "elo_self",
                                "elo_oppo", "ply", "phase", "win_prob", "player_id", "tc_base", "tc_inc")}
        for row in df.itertuples(index=False):
            board = chess.Board(row.fen); white = board.turn == chess.WHITE
            hist = [h for h in (getattr(row, "board_history", "") or "").split("|") if h] or None
            r = m3.infer(board, elo_self=int(row.elo_self), elo_oppo=int(row.elo_oppo), board_history=hist)
            if r.hidden is None:
                continue
            cand = [u for u, _ in r.top_moves[:K]]
            idx = np.full(K, -1, np.int64); lg = np.zeros(K, np.float32); valid = np.zeros(K, np.float32)
            for j, u in enumerate(cand):
                vi = move_index(u, white)
                if vi is None:
                    continue
                idx[j] = vi; lg[j] = r.logit(u); valid[j] = 1.0
            if valid.sum() == 0:
                continue
            tgt = move_index(row.target_move, white)
            imp = (np.asarray(r.importance, np.float32).reshape(8, 8) if r.importance is not None
                   else np.zeros((8, 8), np.float32))
            cols["maia_logits"].append(np.asarray(r.logits, np.float16).reshape(-1)[:4352])  # fp16: halve disk
            cols["maia_hidden"].append(np.asarray(r.hidden, np.float16).reshape(-1))
            cols["maia_importance"].append(imp.astype(np.float16))
            cols["legal_mask"].append(legal_mask(board).astype(np.int8))
            cols["cand_idx"].append(idx); cols["cand_logit"].append(lg); cols["cand_valid"].append(valid)
            cols["target"].append(int(tgt) if tgt is not None else -1)
            cols["elo_self"].append(int(row.elo_self)); cols["elo_oppo"].append(int(row.elo_oppo))
            cols["ply"].append(int(getattr(row, "ply", 0)))
            cols["phase"].append(phase_id.get(game_phase(board), 1))
            cols["win_prob"].append(float(r.win_prob))
            cols["player_id"].append(int(getattr(row, "player_id", -1)))  # -1 = no identity (base data)
            cols["tc_base"].append(int(getattr(row, "tc_base", 0)))  # TimeControl seconds (0 = unrecorded)
            cols["tc_inc"].append(int(getattr(row, "tc_inc", 0)))
            if len(cols["target"]) % 500 == 0:
                print(f"[{tag}] {len(cols['target'])}/{len(df)}", flush=True)
        np.savez_compressed(
            dst, maia_logits=np.stack(cols["maia_logits"]), maia_hidden=np.stack(cols["maia_hidden"]),
            maia_importance=np.stack(cols["maia_importance"]), legal_mask=np.stack(cols["legal_mask"]),
            cand_idx=np.stack(cols["cand_idx"]), cand_logit=np.stack(cols["cand_logit"]),
            cand_valid=np.stack(cols["cand_valid"]), target=np.asarray(cols["target"], np.int64),
            elo_self=np.asarray(cols["elo_self"], np.int32), elo_oppo=np.asarray(cols["elo_oppo"], np.int32),
            ply=np.asarray(cols["ply"], np.int32), phase=np.asarray(cols["phase"], np.int8),
            win_prob=np.asarray(cols["win_prob"], np.float32),
            player_id=np.asarray(cols["player_id"], np.int32),
            tc_base=np.asarray(cols["tc_base"], np.int32), tc_inc=np.asarray(cols["tc_inc"], np.int32))
        print(f"[{tag}] wrote {len(cols['target'])} -> {dst}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--positions", default="data/positions/train_1M")
    p.add_argument("--manifest", default=None, help="txt file of parquet paths (overrides --positions)")
    p.add_argument("--out", default="data/movehead_cache/train_1M_maia3")
    p.add_argument("--shard-start", type=int, default=0, dest="shard_start")
    p.add_argument("--shard-count", type=int, default=0, dest="shard_count")
    p.add_argument("--maia-model", default="23m", dest="maia_model")
    p.add_argument("--device", default="cpu")
    p.add_argument("--top-k", type=int, default=16, dest="top_k")
    run(p.parse_args())


if __name__ == "__main__":
    main()
