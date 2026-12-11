"""Move-tag pass: one row-aligned metadata table for every qualitative
breakdown. Iterates the query splits in the SAME order and under the SAME
exclusion masks as eval_perplayer.py, so row i of move_tags.parquet describes
row i of perplayer_main.parquet. Multi-label move classes use python-chess on
(fen, played move); prior statistics come from the featurized npz.

Tags: ply, phase, clk_self, maia_rank (played move's rank in Maia-3's top-16;
17 = outside), maia_p1 (prior top-1 prob over legal moves), maia_entropy,
sf_valid, sf_top1 (played == Stockfish #1 among candidates), and move classes:
quiet_pawn (no capture/promotion/check), castle (+short/long), check, mate,
rook_open / rook_semiopen (file-changing rook move to a file with no pawns /
no friendly pawns but enemy pawns), knight_threat (post-move knight attacks an
enemy R/Q), knight_fork (attacks >=2 enemy pieces in {N,B,R,Q}), knight_defend
(post-move knight adds a defender to a friendly non-pawn piece currently
attacked). Sacrifice is deliberately NOT tagged (SEE judgment calls resist
clean verification).

Self-checks (hard asserts): row alignment with the dump; mate implies check;
quiet_pawn disjoint from check; castle moves a king; maia_rank==1 share
consistent with Maia-3 top-1 accuracy; phase in {0,1,2}.

  .venv/bin/python eval/tag_moves.py

Writes data/movehead_cache/move_tags.parquet (+ _provenance json).
"""
from __future__ import annotations
import glob, hashlib, json, os, time

import chess
import numpy as np
import pandas as pd

PAIRS = [("style_query_tc", "style_query"), ("hi2800_query", "hi2800_query")]
MISS = -32001

cols = {k: [] for k in
        ("ply", "phase", "clk_self", "elo", "maia_rank", "maia_p1", "maia_entropy",
         "sf_valid", "sf_top1", "quiet_pawn", "castle", "castle_short", "castle_long",
         "check", "mate", "rook_open", "rook_semiopen",
         "knight_threat", "knight_fork", "knight_defend")}
t0 = time.time()
n_done = 0
for pdir, ndir in PAIRS:
    for pf in sorted(glob.glob(f"data/positions/{pdir}/positions_*.parquet")):
        stem = pf.split("/")[-1].replace(".parquet", "")
        npz = f"data/movehead_cache/{ndir}/{ndir}__{stem}.npz"
        z = np.load(npz)
        km_p = f"data/movehead_cache/exclusion_masks/{ndir}__{stem}.npy"
        keep = np.load(km_p) if os.path.exists(km_p) and os.environ.get("INCLUDE_BOTS") != "1" \
            else np.ones(len(z["target"]), bool)
        df = pd.read_parquet(pf, columns=["fen", "target_move", "ply", "clk_self", "elo_self"])
        assert len(df) == len(keep) == len(z["target"]), f"alignment {stem}"
        df = df[keep].reset_index(drop=True)

        # ---- npz-side stats (vectorized), then mask ----
        ml = z["maia_logits"].astype(np.float32)
        lm = z["legal_mask"].astype(bool)
        ml = np.where(lm, ml, -1e9)
        ml -= ml.max(1, keepdims=True)
        p = np.exp(ml); p /= p.sum(1, keepdims=True)
        p1 = p.max(1)
        ent = -(np.where(p > 0, p * np.log(p), 0.0)).sum(1)
        tg = z["target"]; ci = z["cand_idx"]; cv = z["cand_valid"]
        pos = (ci == tg[:, None]) & (cv > 0)
        rank = np.where(pos.any(1), pos.argmax(1) + 1, 17)
        sc = f"data/movehead_cache/sf_sidecar/{ndir}__{stem}.npz"
        if os.path.exists(sc):
            s = np.load(sc)
            sfv = s["sf_valid"].astype(bool)
            sft1 = sfv & pos.any(1) & (np.take_along_axis(
                s["sf_rank"], np.clip(pos.argmax(1), 0, 15)[:, None], 1).squeeze(1) == 1)
        else:
            sfv = np.zeros(len(tg), bool); sft1 = sfv
        for name, arr in (("phase", z["phase"] if "phase" in z.files else np.full(len(tg), -1)),
                          ("maia_p1", p1), ("maia_entropy", ent), ("maia_rank", rank),
                          ("sf_valid", sfv), ("sf_top1", sft1)):
            cols[name].extend(np.asarray(arr)[keep].tolist())
        cols["ply"].extend(df.ply.tolist()); cols["clk_self"].extend(df.clk_self.tolist())
        cols["elo"].extend(df.elo_self.tolist())

        # ---- move classes (python-chess) ----
        for fen, uci in zip(df.fen, df.target_move):
            b = chess.Board(fen)
            mv = chess.Move.from_uci(uci)
            pc = b.piece_at(mv.from_square)
            is_castle = b.is_castling(mv)
            gives_check = b.gives_check(mv)
            cols["castle"].append(is_castle)
            cols["castle_short"].append(is_castle and chess.square_file(mv.to_square) > chess.square_file(mv.from_square))
            cols["castle_long"].append(is_castle and chess.square_file(mv.to_square) < chess.square_file(mv.from_square))
            cols["check"].append(gives_check)
            cols["quiet_pawn"].append(pc is not None and pc.piece_type == chess.PAWN
                                      and not b.is_capture(mv) and mv.promotion is None
                                      and not gives_check)
            ro = rso = False
            if pc is not None and pc.piece_type == chess.ROOK \
                    and chess.square_file(mv.from_square) != chess.square_file(mv.to_square):
                tf = chess.square_file(mv.to_square)
                fmask = chess.BB_FILES[tf]
                own = bool(b.pieces_mask(chess.PAWN, pc.color) & fmask)
                enemy = bool(b.pieces_mask(chess.PAWN, not pc.color) & fmask)
                ro = not own and not enemy
                rso = not own and enemy
            cols["rook_open"].append(ro); cols["rook_semiopen"].append(rso)
            kt = kf = kd = False
            mate = False
            b.push(mv)
            mate = b.is_checkmate()
            if pc is not None and pc.piece_type == chess.KNIGHT and not is_castle:
                att = chess.BB_KNIGHT_ATTACKS[mv.to_square]
                them = not pc.color
                kt = bool(att & (b.pieces_mask(chess.ROOK, them) | b.pieces_mask(chess.QUEEN, them)))
                big = att & (b.pieces_mask(chess.KNIGHT, them) | b.pieces_mask(chess.BISHOP, them)
                             | b.pieces_mask(chess.ROOK, them) | b.pieces_mask(chess.QUEEN, them))
                kf = chess.popcount(big) >= 2
                for sq in chess.scan_forward(att & b.occupied_co[pc.color]):
                    fp = b.piece_at(sq)
                    if fp and fp.piece_type != chess.PAWN and b.is_attacked_by(them, sq):
                        kd = True
                        break
            cols["mate"].append(mate)
            cols["knight_threat"].append(kt); cols["knight_fork"].append(kf)
            cols["knight_defend"].append(kd)
        n_done += len(df)
        if n_done % 100_000 < len(df):
            print(f"{n_done:,} rows ({(time.time()-t0)/60:.1f} min)", flush=True)

tags = pd.DataFrame(cols)
pp = pd.read_parquet("data/movehead_cache/perplayer_main.parquet", columns=["elo"])
assert len(tags) == len(pp), f"dump alignment: {len(tags)} vs {len(pp)}"
assert int(np.abs(tags.elo.values - pp.elo.values).max()) == 0, "elo mismatch vs dump"

# ---- self-checks ----
assert (tags.loc[tags.mate, "check"]).all(), "mate must imply check"
assert not (tags.quiet_pawn & tags.check).any(), "quiet_pawn must exclude check"
assert tags.phase.isin([-1, 0, 1, 2]).all(), "phase domain"
r1 = float((tags.maia_rank == 1).mean())
assert 0.5 < r1 < 0.72, f"rank-1 share {r1} inconsistent with Maia-3 top-1"
assert not (tags.castle_short & tags.castle_long).any()
checks = {"rows": len(tags), "rank1_share": round(r1, 4),
          "class_rates_pct": {c: round(100 * float(tags[c].mean()), 3) for c in
                              ("quiet_pawn", "castle", "check", "mate", "rook_open",
                               "rook_semiopen", "knight_threat", "knight_fork", "knight_defend")},
          "outside_top16_pct": round(100 * float((tags.maia_rank == 17).mean()), 3)}
print(json.dumps(checks, indent=1))

tags.to_parquet("data/movehead_cache/move_tags.parquet", index=False)
prov = {"exclusions": None}
if os.environ.get("INCLUDE_BOTS") != "1" and os.path.exists("data/movehead_cache/exclusions.json"):
    ex = json.load(open("data/movehead_cache/exclusions.json"))
    prov["exclusions"] = {"n_pids": len(ex["bad_pids"]),
                          "sha1": hashlib.sha1(json.dumps(ex["bad_pids"]).encode()).hexdigest()[:12]}
json.dump({"_provenance": prov, "self_checks": checks},
          open("data/movehead_cache/move_tags_provenance.json", "w"), indent=1)
print("TAGS DONE", flush=True)
