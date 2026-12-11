"""Stage 2: featurize the frozen KataGo human prior over selected decisions.

For every selected decision we need the human prior's read of that position:
  - policy   (362 probs over the move vocabulary; the re-ranker's logits input
              and the NLL baseline)
  - ownership (361; the GAB board-attention analog)
  - value summary (winrate/scoreLead/scoreStdev/...; pooled-hidden-state analog)
all conditioned on the MOVER's rank at that game (humanSLProfile).

The board at ply t needs the full move history (including unselected kyu/opponent
moves), so we read the FULL per-year parquets for move sequences and only STORE
features for plies present in the selection. One analysis query per (game, color):
the human profile is per-color (both KGS ranks are fixed per game), analyzeTurns
restricted to that color's selected plies.

Output: npz shards mirroring the chess movehead cache, one per input select-shard:
  policy (n,362) f16, ownership (n,361) f16, value (n,6) f32,
  target (n) int16 (played-move vocab index), rank (n) int8, ply (n) int16,
  game_row (n) int32 -> row in the select parquet (join key). Resumable: an
  existing .npz for a shard is skipped.

  python featurize/featurize_human.py --select data/positions/select/claim_eval \
      --full data/positions/kgs2005 ... --model /path/humanv0.bin.gz --out data/feat/claim_eval
Run from go_pipeline/. Requires the KataGo analysis engine on PATH.
"""
from __future__ import annotations
import argparse, glob, json, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd

GTP_COLS = "ABCDEFGHJKLMNOPQRST"   # KataGo/GTP column letters (no 'I')
PASS_IDX = 361                      # vocab index for pass


def rc_to_gtp(mv: str):
    """'row,col' (sgfmill, row 0 = bottom) -> GTP vertex; '' -> pass."""
    if mv == "":
        return "pass"
    r, c = (int(x) for x in mv.split(","))
    return f"{GTP_COLS[c]}{r + 1}"


def rc_to_vocab(mv: str):
    """KataGo policy vocab index. KataGo's policy array is row-major from the
    TOP (y=0 top row); sgfmill (row,col) has row 0 at the BOTTOM, so the row is
    flipped: index = (18-row)*19 + col. pass=361. Verified empirically: without
    the flip, played-move top-1 vs the human prior is ~3%; with it, ~56%
    (matching the SL net's known accuracy)."""
    if mv == "":
        return PASS_IDX
    r, c = (int(x) for x in mv.split(","))
    return (18 - r) * 19 + c


def gtp_to_vocab(vertex: str):
    if vertex.lower() == "pass":
        return PASS_IDX
    c = GTP_COLS.index(vertex[0].upper())
    r = int(vertex[1:]) - 1
    return (18 - r) * 19 + c


def profile_for_rank(rank: int) -> str:
    """rank int (31=1d..39=9d) -> KataGo humanSLProfile string. Dan only here."""
    d = max(1, min(9, rank - 30))
    return f"rank_{d}d"


class Engine:
    def __init__(self, model, config):
        self.p = subprocess.Popen(
            ["katago", "analysis", "-config", config, "-model", model],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            bufsize=1, text=True)

    def query(self, q: dict) -> list[dict]:
        """The analysis engine emits one JSON line per analyzeTurn (same id,
        distinct turnNumber) on success, or a SINGLE error line on failure.
        Read up to n lines but stop early on an error line -- otherwise a
        rejected query would block readline() forever (one bad game must never
        hang the whole run)."""
        n = len(q.get("analyzeTurns", [1]))
        self.p.stdin.write(json.dumps(q) + "\n"); self.p.stdin.flush()
        objs = []
        for _ in range(n):
            line = self.p.stdout.readline()
            if not line:
                break
            o = json.loads(line)
            if "error" in o:
                break                      # whole query rejected; no turn data coming
            objs.append(o)
            if len(objs) >= n:
                break
        return objs

    def close(self):
        try:
            self.p.stdin.close(); self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


VALUE_KEYS = ["rawWinrate", "rawLead", "rawScoreSelfplay", "rawScoreSelfplayStdev",
              "rawStWrError", "rawStScoreError"]


def featurize_shard(select_df, full_moves, komi_by_game, eng, out_path):
    """select_df: rows from one select shard (game_id, ply, color, move, rank).
    full_moves[gid] = ordered [(color,'row,col'|''), ...] full game."""
    pol, own, val, tgt, rnk, plys, grow, tlp, gid_arr = [], [], [], [], [], [], [], [], []
    # group selected plies by (game, color) -> one query each
    select_df = select_df.reset_index(drop=True)
    # optional per-game humanSLProfile override (e.g. proyear_2023 for the pro
    # experiment); falls back to rank-derived profile when the column is absent.
    prof_by_gid = (dict(zip(select_df.game_id.astype(str), select_df.profile))
                   if "profile" in select_df.columns else None)
    by_gc = {}
    for i, r in select_df.iterrows():
        by_gc.setdefault((r.game_id, r.color), []).append((int(r.ply), int(r["rank"]), r.move, i))

    for (gid, color), items in by_gc.items():
        seq = full_moves.get(gid)
        if seq is None:
            continue
        gtp_moves = [[("B" if c == "b" else "W"), rc_to_gtp(m)] for c, m in seq]
        # valid analyzeTurns are 0..len(moves); drop any ply beyond the game as
        # reconstructed here (rare game-length mismatches would else be rejected
        # by the engine and stall the query)
        nmoves = len(gtp_moves)
        items = [it for it in items if it[0] <= nmoves]
        if not items:
            continue
        turns = [ply for ply, _, _, _ in items]
        rank = items[0][1]
        profile = prof_by_gid.get(str(gid)) if prof_by_gid else None
        if not profile:
            profile = profile_for_rank(rank)
        q = {"id": f"{gid}_{color}", "moves": gtp_moves,
             "rules": "japanese", "komi": float(komi_by_game.get(gid, 6.5)),
             "boardXSize": 19, "boardYSize": 19,
             "analyzeTurns": turns, "includePolicy": True, "includeOwnership": True,
             "overrideSettings": {"humanSLProfile": profile, "maxVisits": 1}}
        turn_objs = eng.query(q)
        by_turn = {o.get("turnNumber"): o for o in turn_objs if "policy" in o}
        for ply, rk, move, row_i in items:
            o = by_turn.get(ply)
            if o is None:
                continue
            p = np.asarray(o["policy"], np.float32)
            p = np.where(p < 0, 0.0, p)              # illegal = -1 -> 0
            ow = np.asarray(o.get("ownership", np.zeros(361)), np.float32)
            ri = o.get("rootInfo", {})
            v = np.asarray([ri.get(k, 0.0) for k in VALUE_KEYS], np.float32)
            ti = rc_to_vocab(move)
            # exact played-move prob at float32 BEFORE float16 policy storage, so
            # the baseline NLL (the number the re-ranker must beat) never loses
            # precision on rare moves.
            tlp.append(float(np.log(max(p[ti], 1e-12))))
            pol.append(p.astype(np.float16)); own.append(ow.astype(np.float16))
            val.append(v); tgt.append(ti); rnk.append(rk)
            plys.append(ply); grow.append(row_i); gid_arr.append(str(gid))

    # keep 2-D shapes even when empty, so shards concatenate cleanly downstream
    P = np.asarray(pol, np.float16).reshape(-1, 362)
    O = np.asarray(own, np.float16).reshape(-1, 361)
    V = np.asarray(val, np.float32).reshape(-1, len(VALUE_KEYS))
    np.savez_compressed(out_path, policy=P, ownership=O, value=V,
        target=np.asarray(tgt, np.int16), rank=np.asarray(rnk, np.int8),
        ply=np.asarray(plys, np.int16), game_row=np.asarray(grow, np.int32),
        target_logp=np.asarray(tlp, np.float32),
        game_id=np.asarray(gid_arr))   # string array -> downstream join key, no select re-read
    return len(tgt)


def load_full_moves(full_dirs, needed=None):
    """Build game_id -> ordered move list, komi. If `needed` (a set of game_ids)
    is given, keep only those games -- reading all years but materializing move
    lists only for the games we will featurize (huge memory/time saving vs
    building all ~130k games to use a few thousand)."""
    moves, komi = {}, {}
    for d in full_dirs:
        for f in sorted(glob.glob(f"{d}/positions_*.parquet")):
            df = pd.read_parquet(f, columns=["game_id", "ply", "color", "move", "komi"])
            if needed is not None:
                df = df[df.game_id.isin(needed)]
            if not len(df):
                continue
            for gid, g in df.groupby("game_id", sort=False):
                g = g.sort_values("ply")
                moves[gid] = list(zip(g.color, g.move))
                komi[gid] = g.komi.iloc[0]
    return moves, komi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", nargs="+", required=True,
                    help="one or more select tranche dirs; all share one full-moves load")
    ap.add_argument("--full", nargs="+", required=True, help="full per-year parquet dirs")
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default="featurize/human_feat.cfg")
    ap.add_argument("--out", nargs="+", required=True,
                    help="output dir per --select (same order, same count)")
    ap.add_argument("--limit-games", type=int, default=0, help="sample N games (validation)")
    args = ap.parse_args()
    assert len(args.out) == len(args.select), "--out count must match --select count"

    # collect the game_ids we actually need across all tranches, then load only those
    shards = []  # (select_shard_path, out_dir)
    needed = set()
    for sel_dir, out_dir in zip(args.select, args.out):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        for sf in sorted(glob.glob(f"{sel_dir}/positions_*.parquet")):
            shards.append((sf, Path(out_dir)))
            needed.update(pd.read_parquet(sf, columns=["game_id"]).game_id.unique())
    full_dirs = [d for entry in args.full for tok in entry.split()
                 for d in (glob.glob(tok) if ('*' in tok or '?' in tok) else [tok])]
    print(f"loading full move sequences for {len(needed):,} needed games from "
          f"{len(full_dirs)} dirs...", file=sys.stderr)
    full_moves, komi = load_full_moves(full_dirs, needed=needed)
    print(f"  {len(full_moves):,} games loaded", file=sys.stderr)

    eng = Engine(args.model, args.config)
    total = 0
    for sf, out_dir in shards:
        op = out_dir / (Path(sf).stem + ".npz")
        if op.exists():
            continue
        sdf = pd.read_parquet(sf, columns=["game_id", "ply", "color", "move", "rank"])
        if args.limit_games:
            keep = set(list(sdf.game_id.unique())[:args.limit_games])
            sdf = sdf[sdf.game_id.isin(keep)]
        n = featurize_shard(sdf, full_moves, komi, eng, op)
        total += n
        print(f"  {op.parent.name}/{op.name}: {n:,} decisions", file=sys.stderr)
    eng.close()
    print(f"featurized {total:,} decisions across {len(args.out)} tranches", file=sys.stderr)


if __name__ == "__main__":
    main()
