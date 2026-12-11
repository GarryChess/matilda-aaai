"""Famous-players appendix: assemble the PRIVATE per-decision context table (cluster scratch only,
chmod 700, never released) that sits next to the per-model logs written by famous/fm_score.py, for
mechanism figures made later with the authors' approval. Only aggregates ever leave the cluster.

famous/log/context.parquet, one row per champion decision at offset 0, keyed by (player, game_key, ply):
  context  opponent, colour, date, era, event, site, game type (time_class: blitz/rapid/classical/
           simul/blindfold; gtype: fast/classical/simul/blindfold), result, rating flags (recorded vs
           assigned, both players), converted Lichess-scale ratings, ply, phase, side to move,
           material balance (pawns=1, minors=3, rook=5, queen=9; mover's view), FEN, played move;
           clocks: none (these PGNs carry no move times; models condition on the time control only)
  prior 79M  Maia-3 79M's top-16 candidates (UCI) and full-softmax probabilities, the played move's
           probability, rank, entropy and top-1 hit (from data/movehead_cache/m79_fm_*)
  engine   Stockfish 17.1 depth 14: depth reached, nodes, time per search (raw search outputs
           data/sf_out/fm/...), eval of the played move (when it is a candidate) and of the best
           candidate, and the swing of the best eval vs the champion's previous decision in the game
  allie    famous/log/allie/allie.parquet (top-16 distribution, played-move probability, NLL)
  style    famous/log/fm_style/summary_rows.parquet (late half: personal vs generic, per seed)
  alloc    famous/log/fm_alloc/alloc.parquet (pre-search policy predictions and choices)
  depth    famous/log/fm_depth/*.parquet when the depth-aware model has been scored (per depth:
           played-move probability); absent otherwise
Per model/seed (Matilda e1w_W_s0-2, no-engine e1w_N_s0-2): famous/log/fm_<W|N>_s<k>/<dir>/part_*.parquet
(fm_score.py): prior 23M top-16 and probabilities, nudges, final probabilities, NLL, KL, attention.

  ../env/venv/bin/python famous/fm_assemble.py      (from code/ on the cluster)
"""
from __future__ import annotations

import glob, os
from pathlib import Path

import chess, numpy as np, pandas as pd

R = Path(os.environ["RUN_ROOT"])
CODE, LOG = R / "code", R / "famous" / "log"
KEY = ["player", "game_key", "ply"]
VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
ERA = lambda y: "<1900" if y < 1900 else "1900-49" if y < 1950 else "1950-69" if y < 1970 else "1970-99" if y < 2000 else "2000+"


def material(fen):
    b = chess.Board(fen); me = b.turn
    return sum(v * (len(b.pieces(p, me)) - len(b.pieces(p, not me))) for p, v in VAL.items())


def main():
    pos = []
    for p in sorted(glob.glob(str(CODE / "data/positions/fm_*_0/positions_*.parquet"))):
        x = pd.read_parquet(p); x["dir"] = Path(p).parent.name; x["stem"] = Path(p).stem; x["row_in_shard"] = np.arange(len(x))
        pos.append(x)
    C = pd.concat(pos, ignore_index=True).drop(columns=["player"], errors="ignore").rename(columns={"champion": "player"})
    C["side_to_move"] = C.fen.str.split().str[1].map({"w": "white", "b": "black"})
    C["material"] = C.fen.map(material)
    C["era"] = C.date.str[:4].astype(int).map(ERA)
    C["clock_available"] = False
    # Maia-3 79M prior
    rec = []
    from move_vocab_shim import vocab_uci  # noqa: E402  (lib/move_vocab via sys.path below)
    for (d, stem), g in C.groupby(["dir", "stem"]):
        f = CODE / f"data/movehead_cache/m79_{d}/m79_{d}__{stem}.npz"
        if not f.exists():
            continue
        z = np.load(f); t = z["target"]
        lg = np.where(z["legal_mask"].astype(bool), z["maia_logits"].astype(np.float32), -1e9)
        lg = lg - lg.max(1, keepdims=True); lp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
        for i, r in enumerate(g.itertuples()):
            j = r.row_in_shard
            if t[j] < 0:
                continue
            ci = z["cand_idx"][j]; cv = z["cand_valid"][j] > 0
            white = r.side_to_move == "white"
            rec.append({"player": r.player, "game_key": r.game_key, "ply": r.ply,
                        "m79_cand_uci": [vocab_uci(int(c), white) if v else "" for c, v in zip(ci, cv)],
                        "m79_p": np.exp(lp[j, np.maximum(ci, 0)]).astype(np.float32) * cv,
                        "m79_played_p": float(np.exp(lp[j, t[j]])), "m79_played_rank": int((lp[j] > lp[j, t[j]]).sum() + 1),
                        "m79_entropy": float(-(np.exp(lp[j]) * np.where(np.isfinite(lp[j]), lp[j], 0)).sum()),
                        "m79_top1": bool(lp[j].argmax() == t[j])})
    if rec:
        C = C.merge(pd.DataFrame(rec), on=KEY, how="left")
    # engine extras from the raw searches (offset-0 dirs) + candidate evals from the seed-0 log
    raw = []
    for f in glob.glob(str(CODE / "data/sf_out/fm/fm_*_0/task_*.parquet")):
        x = pd.read_parquet(f, columns=["src", "row", "depth_reached", "nodes", "time_s"])
        raw.append(x)
    if raw:
        E = pd.concat(raw); E["dir"] = E.src.str.split("//").str[0]; E["stem"] = E.src.str.split("//").str[1]
        C = C.merge(E.rename(columns={"row": "row_in_shard"}).drop(columns=["src"]), on=["dir", "stem", "row_in_shard"], how="left")
    w0 = pd.concat([pd.read_parquet(f, columns=KEY + ["played", "cand_uci", "sf_cp", "sf_valid"])
                    for f in glob.glob(str(LOG / "fm_W_s0/fm_*_0/part_*.parquet"))], ignore_index=True)
    best, played = [], []
    for r in w0.itertuples():
        cp = np.where(np.asarray(r.sf_cp) > -32001, np.asarray(r.sf_cp), np.nan) if r.sf_valid else np.full(16, np.nan)
        best.append(np.nanmax(cp) if np.isfinite(cp).any() else np.nan)
        u = list(r.cand_uci); played.append(cp[u.index(r.played)] if r.played in u else np.nan)
    w0["eval_best_cp"], w0["eval_played_cp"] = best, played
    C = C.merge(w0[KEY + ["eval_best_cp", "eval_played_cp"]], on=KEY, how="left")
    C = C.sort_values(["player", "game_key", "ply"])
    C["eval_swing_vs_prev_decision"] = C.groupby(["player", "game_key"]).eval_best_cp.diff()
    for name, path in (("allie", LOG / "allie/allie.parquet"), ("style", LOG / "fm_style/summary_rows.parquet"),
                       ("alloc", LOG / "fm_alloc/alloc.parquet")):
        if path.exists():
            C = C.merge(pd.read_parquet(path), on=KEY, how="left")
    for f in sorted(glob.glob(str(LOG / "fm_depth/*.parquet"))):
        C = C.merge(pd.read_parquet(f), on=KEY, how="left")
    C.drop(columns=["stem", "row_in_shard"]).to_parquet(LOG / "context.parquet", index=False)
    os.chmod(LOG / "context.parquet", 0o600)
    print("context rows", len(C), "columns", len(C.columns), flush=True)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(CODE / "lib")); sys.path.insert(0, str(CODE / "famous"))
    main()
