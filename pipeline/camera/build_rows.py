"""Camera-ready per-row attribute table for the benchmark splits.

One row per npz row (BEFORE any mask) of every covered split, keyed by
(split, shard, row): split = movehead_cache directory name, shard = npz basename,
row = index inside that npz. Per-row model dumps from train_rb.py carry the same
key (shard index into their sorted `shard_files`, row = pre-mask npz index), so
every paper number is a join of a dump with this table.

Covered splits
  main benchmark  style_query, hi2800_query: all columns, move-class tags, July
                  row-flag artifacts (seen_key, game_overlap) and the July dump index
  basic           hi3k_query, loelo_eval, lostyle_query: identity, masks, Elo/TC/clock,
                  Maia-3 rank, engine columns (no move-class tags, no July row flags)

Sources and alignment (every one is a hard assert)
  npz           data/movehead_cache/<split>/*.npz (sorted glob = dump shard order)
  positions     data/positions/<split>/<stem>.parquet: same length, same elo_self,
                elo_oppo, ply (and player_id where present) per row; target equals the
                Maia-3 vocabulary index of target_move (side-to-move frame)
  style TC/clk  data/positions/style_query_tc/<stem>.parquet: identical fen, move,
                player, Elo, ply, player_id; TC via train_base_tc.tc_lookup
  masks         exclusion_masks_v2/<shard>.npy -> keep_v2 (strict camera mask),
                exclusion_masks/<shard>.npy -> keep_july; v2 must be a subset of July.
                A split without mask files (loelo_eval) is kept whole, exactly as the
                loaders do (mask_present=False records it)
  engine        sf_sidecar_v8/<shard> if present, else sf_sidecar/<shard> (sf_source)
  move tags     recomputed with eval/tag_moves.py's logic for every main row, then
                checked against data/movehead_cache/move_tags.parquet over July's row
                universe (style_query then hi2800_query, July masks; row i of the
                July dumps = the i-th July-kept main row = column july_idx)
  July flags    seen_key_mask_style_query_tc.npy + seen_key_mask_hi2800_query.npy and
                sibling_mask.npy / reference_mask.npy live in the raw (all-rows) main
                universe; exclusion_bridge_main.npy must equal the concatenated July
                masks, and each raw mask bridged by it must equal its *_human twin
  accounts      data/rebuttal/lichess_users_2026-10-25.json: mover_status, mover_title,
                titled (title other than BOT, account open)
  game_id       unique (player, fen, move, ply, Elos, clock, TC) match in the gid
                re-extractions (style_raw_gid / hi2800_raw_gid); null if 0 or >1 games

  cd pipeline && .venv/bin/python camera/build_rows.py

Writes data/camera/benchmark/rows.parquet and data/camera/benchmark/benchmark.json.
"""
from __future__ import annotations

import glob, hashlib, json, os, subprocess, sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd

for _d in ("lib", "train"):
    sys.path.insert(0, _d)

MC = "data/movehead_cache/"
OUT_DIR = "data/camera/benchmark/"
MAIN = ("style_query", "hi2800_query")
BASIC = ("hi3k_query", "loelo_eval", "lostyle_query")
SPLITS = MAIN + BASIC
PDIR_TC = {"style_query": "style_query_tc"}          # clock/TC parquets for style_* splits
MAIA_CACHE_OFF = ("hi3k_query", "lostyle_query")      # npz Maia-3 logits != Maia-3 23M
USERS_JSON = "data/rebuttal/lichess_users_2026-10-25.json"
MISS = -32001
TAGS = ("quiet_pawn", "castle", "castle_short", "castle_long", "check", "mate", "rook_open",
        "rook_semiopen", "knight_threat", "knight_fork", "knight_defend")
BANDS = [(2500, 2600), (2600, 2700), (2700, 2800), (2800, 2900), (2900, 3000), (3000, 10_000)]


def sha1_file(p, chunk=1 << 24):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def move_tags(fens, ucis):
    """eval/tag_moves.py's move-class logic, verbatim."""
    import chess
    out = {k: [] for k in TAGS}
    for fen, uci in zip(fens, ucis):
        b = chess.Board(fen)
        mv = chess.Move.from_uci(uci)
        pc = b.piece_at(mv.from_square)
        is_castle = b.is_castling(mv)
        gives_check = b.gives_check(mv)
        out["castle"].append(is_castle)
        out["castle_short"].append(is_castle and chess.square_file(mv.to_square) > chess.square_file(mv.from_square))
        out["castle_long"].append(is_castle and chess.square_file(mv.to_square) < chess.square_file(mv.from_square))
        out["check"].append(gives_check)
        out["quiet_pawn"].append(pc is not None and pc.piece_type == chess.PAWN
                                 and not b.is_capture(mv) and mv.promotion is None and not gives_check)
        ro = rso = False
        if pc is not None and pc.piece_type == chess.ROOK \
                and chess.square_file(mv.from_square) != chess.square_file(mv.to_square):
            fmask = chess.BB_FILES[chess.square_file(mv.to_square)]
            own = bool(b.pieces_mask(chess.PAWN, pc.color) & fmask)
            enemy = bool(b.pieces_mask(chess.PAWN, not pc.color) & fmask)
            ro = not own and not enemy
            rso = not own and enemy
        out["rook_open"].append(ro); out["rook_semiopen"].append(rso)
        kt = kf = kd = False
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
        out["mate"].append(mate)
        out["knight_threat"].append(kt); out["knight_fork"].append(kf); out["knight_defend"].append(kd)
    return {k: np.array(v, bool) for k, v in out.items()}


def shard(args):
    """All per-row columns of one npz shard + its alignment checks and source hashes."""
    split, npz = args
    from train_base_tc import tc_lookup
    from move_vocab import move_index
    base = os.path.basename(npz)
    stem = base[:-4].split("__")[-1]
    z = np.load(npz)
    n = len(z["target"])
    chk = {}
    src = {npz: sha1_file(npz)}

    pq = f"data/positions/{split}/{stem}.parquet"
    src[pq] = sha1_file(pq)
    want = ["fen", "target_move", "player", "player_id", "elo_self", "elo_oppo", "ply", "clk_self",
            "tc_base", "tc_inc"]
    import pyarrow.parquet as papq
    have = papq.ParquetFile(pq).schema_arrow.names
    df = pd.read_parquet(pq, columns=[c for c in want if c in have])
    assert len(df) == n, f"{base}: parquet {len(df)} vs npz {n}"
    for c in ("elo_self", "elo_oppo", "ply"):
        assert (df[c].values == z[c]).all(), f"{base}: {c} mismatch parquet vs npz"
    if "player_id" in df:
        assert (df.player_id.values == z["player_id"]).all(), f"{base}: player_id mismatch"
    if split in PDIR_TC:
        tq = f"data/positions/{PDIR_TC[split]}/{stem}.parquet"
        src[tq] = sha1_file(tq)
        dt = pd.read_parquet(tq)
        assert len(dt) == n, f"{base}: tc parquet length"
        for c in ("fen", "target_move", "player", "player_id", "elo_self", "elo_oppo", "ply"):
            assert (dt[c].values == df[c].values).all(), f"{base}: {c} mismatch {split} vs {PDIR_TC[split]}"
        df["clk_self"] = dt.clk_self.values
        df["tc_base_pq"], df["tc_inc_pq"] = dt.tc_base.values, dt.tc_inc.values
    elif "tc_base" in df:
        df["tc_base_pq"], df["tc_inc_pq"] = df.tc_base.values, df.tc_inc.values
    tb, ti = tc_lookup(npz)
    tb, ti = np.asarray(tb), np.asarray(ti)
    assert len(tb) == n and len(ti) == n
    chk["tc_lookup_eq_parquet"] = bool((tb == df.tc_base_pq.values).all() and (ti == df.tc_inc_pq.values).all())
    assert chk["tc_lookup_eq_parquet"], f"{base}: tc_lookup disagrees with the parquet TC"

    # played move == npz target (Maia-3 vocab, side-to-move frame)
    stm_white = df.fen.str.split(" ").str[1].values == "w"
    vidx = np.array([move_index(u, w) for u, w in zip(df.target_move.values, stm_white)], dtype=np.int64)
    assert (vidx == z["target"]).all(), f"{base}: target != vocab index of target_move"

    # masks
    mp2, mpj = f"{MC}exclusion_masks_v2/{base[:-4]}.npy", f"{MC}exclusion_masks/{base[:-4]}.npy"
    assert os.path.exists(mp2) == os.path.exists(mpj), f"{base}: v2/July mask presence differs"
    present = os.path.exists(mp2)
    if present:
        k2, kj = np.load(mp2), np.load(mpj)
        src[mp2], src[mpj] = sha1_file(mp2), sha1_file(mpj)
        assert k2.dtype == bool and kj.dtype == bool and len(k2) == n and len(kj) == n, f"{base}: mask shape"
    else:
        k2 = kj = np.ones(n, bool)
    assert not (k2 & ~kj).any(), f"{base}: v2 mask is not a subset of the July mask"

    # Maia-3 rank of the played move among the top-16 candidates
    ci, cl, cv, tg = z["cand_idx"], z["cand_logit"], z["cand_valid"] > 0, z["target"]
    # candidates are stored in descending Maia-3 logit order: slot+1 == logit rank
    d = np.diff(np.where(cv, cl, -np.inf), axis=1)
    assert ((d <= 0) | np.isnan(d)).all(), f"{base}: candidate slots not sorted by Maia-3 logit"
    assert (cv[:, :-1] | ~cv[:, 1:]).all(), f"{base}: valid candidates not a prefix"
    pos = (ci == tg[:, None]) & cv
    assert (pos.sum(1) <= 1).all(), f"{base}: played move appears twice among candidates"
    inc = pos.any(1)
    slot = pos.argmax(1)
    rank = np.where(inc, slot + 1, 17).astype(np.int8)

    # engine sidecar
    sf_valid = np.zeros(n, bool); sf_top1 = np.zeros(n, bool)
    sf_cploss = np.full(n, np.nan, np.float32); sf_depth = np.full(n, -1, np.int16)
    sf_source = "none"
    for sd in ("sf_sidecar_v8", "sf_sidecar"):
        sp = f"{MC}{sd}/{base}"
        if os.path.exists(sp):
            s = np.load(sp)
            src[sp] = sha1_file(sp)
            assert len(s["sf_valid"]) == n and s["sf_cp"].shape == (n, 16), f"{base}: sidecar shape"
            sf_source = sd
            sf_valid = s["sf_valid"].astype(bool)
            srk = s["sf_rank"]; scp = s["sf_cp"].astype(np.int64)
            sf_top1 = sf_valid & inc & (np.take_along_axis(srk, np.clip(slot, 0, 15)[:, None], 1).squeeze(1) == 1)
            scored = (scp > MISS) & sf_valid[:, None]
            best = np.where(scored, scp, np.iinfo(np.int64).min).max(1)
            pcp = np.take_along_axis(scp, slot[:, None], 1).squeeze(1)
            psc = inc & np.take_along_axis(scored, slot[:, None], 1).squeeze(1)
            sf_cploss = np.where(psc, best - pcp, np.nan).astype(np.float32)
            sf_depth = s["sf_depth"].astype(np.int16)
            assert (sf_cploss[psc] >= 0).all(), f"{base}: negative cp loss"
            # engine rank 1 is the best-scored candidate wherever ranks exist
            r1 = (srk == 1) & scored
            has = r1.any(1)
            chk["sf_rank1_is_max_cp"] = int((np.take_along_axis(scp, r1.argmax(1)[:, None], 1).squeeze(1)[has]
                                             == best[has]).sum())
            chk["sf_rows_with_rank1"] = int(has.sum())
            break

    cols = dict(
        split=np.full(n, split, object), shard=np.full(n, base, object), row=np.arange(n, dtype=np.int32),
        keep_v2=k2, keep_july=kj, mask_present=np.full(n, present),
        player=df.player.values.astype(object),
        player_id=z["player_id"].astype(np.int32),
        elo_self=z["elo_self"].astype(np.int16), elo_oppo=z["elo_oppo"].astype(np.int16),
        ply=z["ply"].astype(np.int16), phase=z["phase"].astype(np.int8),
        tc_base=tb.astype(np.int32), tc_inc=ti.astype(np.int32),
        blitz=(tb + 40 * ti) < 480,
        clk_self=(df.clk_self.values.astype(np.float32) if "clk_self" in df else np.full(n, np.nan, np.float32)),
        target=tg.astype(np.int16), maia_rank=rank, maia_cache_ok=np.full(n, split not in MAIA_CACHE_OFF),
        sf_source=np.full(n, sf_source, object), sf_valid=sf_valid, sf_top1=sf_top1,
        sf_cploss=sf_cploss, sf_depth=sf_depth,
    )
    if split in MAIN:
        ml = z["maia_logits"].astype(np.float32)
        lm = z["legal_mask"].astype(bool)
        ml = np.where(lm, ml, -1e9)
        ml -= ml.max(1, keepdims=True)
        p = np.exp(ml); p /= p.sum(1, keepdims=True)
        cols["maia_p1"] = p.max(1).astype(np.float32)
        cols["maia_entropy"] = (-(np.where(p > 0, p * np.log(p), 0.0)).sum(1)).astype(np.float32)
        cols.update(move_tags(df.fen.values, df.target_move.values))
        cols["_fen"] = df.fen.values.astype(object); cols["_move"] = df.target_move.values.astype(object)
    return split, base, pd.DataFrame(cols), chk, src


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    jobs = [(s, f) for s in SPLITS for f in sorted(glob.glob(f"{MC}{s}/*.npz"))]
    for s in SPLITS:
        npzs = sorted(glob.glob(f"{MC}{s}/*.npz"))
        pqs = sorted(glob.glob(f"data/positions/{s}/*.parquet"))
        assert [os.path.basename(f)[:-4].split("__")[-1] for f in npzs] == \
               [os.path.basename(f)[:-8] for f in pqs], f"{s}: npz and parquet stems differ"
        if s in PDIR_TC:
            tq = sorted(glob.glob(f"data/positions/{PDIR_TC[s]}/*.parquet"))
            assert [os.path.basename(f) for f in tq] == [os.path.basename(f) for f in pqs], f"{s}: _tc stems differ"
    print(f"{len(jobs)} shards", flush=True)
    parts, checks, sources = [], {}, {}
    with Pool(int(os.environ.get("WORKERS", "14"))) as pool:
        for i, (split, base, df, chk, src) in enumerate(pool.imap(shard, jobs, chunksize=1)):
            parts.append(df); checks[base] = chk; sources.update(src)
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)} shards ({(time.time()-t0)/60:.1f} min)", flush=True)
    rows = pd.concat(parts, ignore_index=True)
    del parts
    for c in ("maia_p1", "maia_entropy"):
        rows[c] = rows[c].astype(np.float32)
    rep = {"alignment": {}}
    A = rep["alignment"]
    A["positions_vs_npz"] = "PASS: every shard same length; elo_self, elo_oppo, ply, player_id equal per row"
    A["style_query_vs_style_query_tc"] = "PASS: fen, target_move, player, player_id, Elos, ply identical per row"
    A["target_vs_target_move"] = "PASS: npz target == Maia-3 vocab index of target_move for every row"
    A["tc_lookup_vs_parquet_tc"] = "PASS: train_base_tc.tc_lookup == parquet tc_base/tc_inc for every row"
    A["candidate_slots_sorted_by_maia3_logit"] = "PASS: maia_rank = slot+1 = Maia-3 logit rank"
    A["v2_subset_of_july"] = "PASS: no row has keep_v2 & ~keep_july"
    sr1 = sum(c.get("sf_rank1_is_max_cp", 0) for c in checks.values())
    srn = sum(c.get("sf_rows_with_rank1", 0) for c in checks.values())
    A["sf_rank1_is_max_cp"] = f"{sr1}/{srn} rows with an engine rank-1 candidate"

    # ---------------------------------------------------------------- main-universe July artifacts
    mu = rows.split.isin(MAIN).values
    M = rows[mu]
    assert (M.split.values[:1] == "style_query").all()
    assert list(dict.fromkeys(M.split)) == list(MAIN), "main universe order must be style_query, hi2800_query"
    nmain = int(mu.sum())
    bridge = np.load(f"{MC}exclusion_bridge_main.npy")
    assert len(bridge) == nmain, (len(bridge), nmain)
    assert (bridge == M.keep_july.values).all(), "July bridge != concatenated July masks"
    A["july_bridge_eq_july_masks"] = f"PASS: exclusion_bridge_main.npy == concat July masks ({nmain} rows, {int(bridge.sum())} kept)"
    for f in ("exclusion_bridge_main.npy", "seen_key_mask_style_query_tc.npy", "seen_key_mask_hi2800_query.npy",
              "seen_key_mask_main_human.npy", "sibling_mask.npy", "sibling_mask_human.npy", "reference_mask.npy",
              "reference_mask_human.npy", "move_tags.parquet", "perplayer_main.parquet",
              "perplayer_main_elite.parquet", "move_tags_provenance.json"):
        sources[MC + f] = sha1_file(MC + f)
    sk_s, sk_h = np.load(f"{MC}seen_key_mask_style_query_tc.npy"), np.load(f"{MC}seen_key_mask_hi2800_query.npy")
    assert len(sk_s) == int((M.split == "style_query").sum()) and len(sk_h) == int((M.split == "hi2800_query").sum())
    seen = np.concatenate([sk_s, sk_h])
    assert (seen[bridge] == np.load(f"{MC}seen_key_mask_main_human.npy")).all()
    sib = np.load(f"{MC}sibling_mask.npy"); ref = np.load(f"{MC}reference_mask.npy")
    assert len(sib) == nmain and len(ref) == nmain
    assert (sib[bridge] == np.load(f"{MC}sibling_mask_human.npy")).all()
    assert (ref[bridge] == np.load(f"{MC}reference_mask_human.npy")).all()
    A["seen_key_raw_vs_human"] = "PASS: concat(raw seen_key masks)[bridge] == seen_key_mask_main_human.npy"
    A["sibling_raw_vs_human"] = "PASS: sibling_mask.npy[bridge] == sibling_mask_human.npy"
    mp = (M.ply.values >= 10) & (M.clk_self.values >= 30)
    assert (mp == ref).all(), "matched_protocol != reference_mask.npy"
    A["matched_protocol_vs_reference_mask"] = "PASS: (ply>=10 & clk_self>=30) == reference_mask.npy for every main row"

    # July dump index and the July move-tag table
    july_idx = np.full(nmain, -1, np.int32)
    july_idx[bridge] = np.arange(int(bridge.sum()), dtype=np.int32)
    J = M[bridge].reset_index(drop=True)
    mt = pd.read_parquet(f"{MC}move_tags.parquet")
    assert len(mt) == len(J), (len(mt), len(J))
    for dump in ("perplayer_main.parquet", "perplayer_main_elite.parquet"):
        pp = pd.read_parquet(MC + dump, columns=["pid", "elo"])
        assert len(pp) == len(J) and (pp.elo.values == J.elo_self.values).all(), f"{dump}: elo mismatch"
        assert (pp.pid.values == np.abs(J.player_id.values)).all(), f"{dump}: pid mismatch"
    A["july_dumps_vs_july_rows"] = (f"PASS: perplayer_main(.parquet, _elite.parquet) {len(J)} rows; elo and pid "
                                    "equal per row to the July-kept main rows in style_query->hi2800_query order")
    tagcmp = {}
    assert (mt.elo.values == J.elo_self.values).all(), "move_tags elo mismatch"
    for c in ("ply", "phase", "maia_rank", "sf_valid", "sf_top1") + TAGS:
        tagcmp[c] = int((mt[c].values.astype(np.int64) != J[c].values.astype(np.int64)).sum())
    a, b = mt.clk_self.values.astype(np.float64), J.clk_self.values.astype(np.float64)
    tagcmp["clk_self"] = int((a != b).sum())
    for c in ("maia_p1", "maia_entropy"):
        tagcmp[c + "_maxabsdiff"] = float(np.abs(mt[c].values - J[c].values).max())
    A["move_tags_recomputed_vs_july"] = {"rows": len(J), "mismatching_rows_per_column": tagcmp}
    assert all(v == 0 for k, v in tagcmp.items() if not k.endswith("maxabsdiff")), tagcmp
    assert tagcmp["maia_p1_maxabsdiff"] < 1e-4 and tagcmp["maia_entropy_maxabsdiff"] < 1e-3, tagcmp

    # ---------------------------------------------------------------- game ids from the gid tranches
    K = ["player", "fen", "target_move", "ply", "elo_self", "elo_oppo", "clk_self", "tc_base", "tc_inc"]
    gid = np.full(nmain, None, object); ngc = np.zeros(nmain, np.int16)
    both_sides = np.zeros(nmain, bool)
    Mk = pd.DataFrame({"player": M.player.values, "fen": M._fen.values, "target_move": M._move.values,
                       "ply": M.ply.values.astype(np.int64), "elo_self": M.elo_self.values.astype(np.int64),
                       "elo_oppo": M.elo_oppo.values.astype(np.int64), "clk_self": M.clk_self.values.astype(np.int64),
                       "tc_base": M.tc_base.values.astype(np.int64), "tc_inc": M.tc_inc.values.astype(np.int64)})
    for tr, sp in (("style_raw_gid", "style_query"), ("hi2800_raw_gid", "hi2800_query")):
        fs = sorted(glob.glob(f"data/positions/{tr}/*/part-*.parquet"))
        for f in fs:
            sources[f] = sha1_file(f)
        raw = pd.concat([pd.read_parquet(f, columns=K + ["game_id"]) for f in fs], ignore_index=True)
        raw["h"] = pd.util.hash_pandas_object(raw[K], index=False).values
        g = raw.groupby("h").game_id.agg(["nunique", "first"])
        nsides = raw.groupby("game_id").player.nunique()
        sel = (M.split == sp).values
        q = Mk[sel].astype({c: raw[c].dtype for c in K})
        hq = pd.util.hash_pandas_object(q, index=False).values
        cnt = pd.Series(hq).map(g["nunique"]).fillna(0).astype(int).values
        first = pd.Series(hq).map(g["first"]).values
        # verify the hash join on the real key columns (no 64-bit collision)
        firstrow = raw.drop_duplicates("h").set_index("h")
        hit = cnt > 0
        chkd = firstrow.loc[hq[hit], K].reset_index(drop=True)
        for c in K:
            assert (chkd[c].values == q[c].values[hit]).all(), f"{tr}: hash join collision on {c}"
        u = cnt == 1
        idx = np.nonzero(sel)[0]
        ngc[idx] = cnt
        gid[idx[u]] = first[u]
        both_sides[idx[u]] = pd.Series(first[u]).map(nsides).values >= 2
        A[f"game_id_{sp}"] = {"rows": int(sel.sum()), "unique_game": int(u.sum()), "no_match": int((cnt == 0).sum()),
                              "ambiguous": int((cnt > 1).sum())}
        del raw, g, firstrow

    # ---------------------------------------------------------------- assemble main-only columns
    def put(name, vals, dtype):
        full = pd.Series(pd.array([pd.NA] * len(rows), dtype=dtype))
        full[np.nonzero(mu)[0]] = vals
        rows[name] = full.values
    put("seen_key", seen, "boolean"); put("game_overlap", sib, "boolean"); put("matched_protocol", mp, "boolean")
    put("july_idx", july_idx, "Int32"); put("game_id", gid, "string"); put("game_candidates", ngc, "Int16")
    put("game_both_sides_local", both_sides, "boolean")
    for c in TAGS:
        rows[c] = rows[c].astype("boolean")
    rows = rows.drop(columns=["_fen", "_move"])

    # ---------------------------------------------------------------- accounts / titled
    users = json.load(open(USERS_JSON))
    sources[USERS_JSON] = sha1_file(USERS_JSON)

    def status(u):
        if u is None:
            return "not_in_snapshot"
        if u.get("missing"):
            return "missing"
        if u.get("title") == "BOT":
            return "bot"
        if u.get("tosViolation"):
            return "tos"
        if u.get("disabled") or u.get("closed"):
            return "closed"
        return "open"
    names = pd.Series(rows.player.unique())
    st, ti_, exact = {}, {}, 0
    for nm in names:            # exact-name lookup, as build_masks_v2.py and analyze_runs.py do
        u = users.get(nm)
        exact += u is not None
        st[nm] = status(u)
        ti_[nm] = (u or {}).get("title")
    rows["mover_status"] = rows.player.map(st).astype("category")
    rows["mover_title"] = rows.player.map(ti_).astype("string")
    rows["titled"] = (rows.mover_title.notna() & (rows.mover_title != "BOT") & (rows.mover_status == "open")).astype(bool)
    A["users_lookup"] = {"names": len(names), "exact_key": int(exact),
                         "status_rows": rows.mover_status.value_counts().to_dict()}
    mk = rows.mask_present.values & (rows.mover_status != "not_in_snapshot").values
    agree = rows.keep_v2.values[mk] == (rows.mover_status.values[mk] == "open")
    A["keep_v2_vs_snapshot_status"] = {"rows_checked": int(mk.sum()), "disagree": int((~agree).sum())}
    assert agree.all(), "keep_v2 disagrees with the users snapshot status"
    nis = rows.mask_present.values & (rows.mover_status == "not_in_snapshot").values
    A["keep_v2_vs_snapshot_status"]["not_in_snapshot_rows_kept_by_v2"] = int(rows.keep_v2.values[nis].sum())

    # ---------------------------------------------------------------- write
    rows["split"] = rows.split.astype("category"); rows["sf_source"] = rows.sf_source.astype("category")
    out_pq = OUT_DIR + "rows.parquet"
    rows.to_parquet(out_pq, index=False)

    v2meta = MC + "exclusion_masks_v2/_meta.json"
    bench = {"description": "Per-row attribute table for the camera-ready benchmark; key (split, shard, row) = "
                            "npz basename + pre-mask npz row, as in train_rb.py per-row dumps.",
             "rows_parquet": out_pq, "rows_parquet_sha1": sha1_file(out_pq), "n_rows": len(rows),
             "columns": list(rows.columns),
             "v2_mask_meta": {"path": v2meta, "file_sha1": sha1_file(v2meta),
                              "excluded_names_sha1": json.load(open(v2meta))["sha1"]},
             "july_mask_meta_sha1": sha1_file(MC + "exclusion_masks/_meta.json"),
             "per_split": {}, "bands_keep_v2": {}, "checks": rep["alignment"]}
    for s in SPLITS:
        d = rows[rows.split == s]
        bench["per_split"][s] = {"rows": len(d), "keep_v2": int(d.keep_v2.sum()), "keep_july": int(d.keep_july.sum()),
                                 "mask_present": bool(d.mask_present.all()), "sf_source": str(d.sf_source.iloc[0]),
                                 "sf_valid_rows": int(d.sf_valid.sum()), "maia_cache_ok": bool(d.maia_cache_ok.all())}
    groups = {"main": rows.split.isin(MAIN).values, **{s: (rows.split == s).values for s in MAIN}}
    for gname, gm in groups.items():
        d = rows[gm & rows.keep_v2.values]
        bt = {}
        for lo, hi in BANDS:
            b = d[(d.elo_self >= lo) & (d.elo_self < hi)]
            bt[f"{lo}-{hi}" if hi < 10_000 else f"{lo}+"] = {
                "rows": len(b), "players": int(b.player.nunique()), "titled_rows": int(b.titled.sum()),
                "titled_players": int(b.player[b.titled].nunique()), "sf_valid_rows": int(b.sf_valid.sum())}
        bt["all"] = {"rows": len(d), "players": int(d.player.nunique())}
        bench["bands_keep_v2"][gname] = bt
    m2 = rows[groups["main"] & rows.keep_v2.values]
    bench["opp_clean"] = {
        "produced": False,
        "why": ("opponent names are not reproducible locally: opp_filter.py reads runs/allie/allie_rows.parquet "
                "(split, shard_file, row, player, game_id) and runs/allie/games.ndjson from "
                "$RUN_ROOT on the cluster, neither of which is in the local pull; the gid "
                "tranches carry game ids but name both sides only for games where both players were extracted"),
        "keep_v2_main_rows": len(m2),
        "unique_game_id": int(m2.game_id.notna().sum()),
        "unique_game_with_both_sides_local": int(m2.game_both_sides_local.fillna(False).sum())}
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "camera"], capture_output=True, text=True).stdout.strip()
    bench["code"] = {"path": "pipeline/camera/build_rows.py", "sha1": sha1_file(__file__),
                     "git_head": git, "uncommitted": bool(dirty),
                     "run": "cd pipeline && .venv/bin/python camera/build_rows.py"}
    bench["source_sha1"] = dict(sorted(sources.items()))
    bench["source_sha1_aggregate"] = hashlib.sha1(
        "\n".join(f"{k} {v}" for k, v in sorted(sources.items())).encode()).hexdigest()
    json.dump(bench, open(OUT_DIR + "benchmark.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in bench.items() if k not in ("source_sha1", "columns")}, indent=1, default=str))
    print(f"BUILD_ROWS DONE {len(rows):,} rows ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
