"""Opponent-sibling audit + reference-convention slice.

Game identity comes from the gid re-extraction (style_raw_gid / hi2800_raw_gid:
same extractor, filters, caps, and streaming order as the original tranches,
plus a game_id column). Every eval row is keyed by (player, fen, move) ->
game_id(s); a row is EXPOSED if any of its games contributed ANY training row
(style_support_tc, base_extra, hi2800_support) -- from either side, covering
both the boundary-straddle and the opponent-sibling channel (we also report the
opponent-only decomposition). Band deltas recompute directly from the row-
aligned per-player NLL dump (perplayer_main.parquet), so no model re-runs.

The reference-convention slice (Maia-3's published protocol: ply >= 10 and
mover clock >= 30 s) is computed the same way.

  .venv/bin/python eval/audit_siblings.py

Writes data/movehead_cache/sibling_audit.json (+ sibling/reference masks .npy).
"""
from __future__ import annotations
import glob, hashlib, json
from collections import defaultdict

import numpy as np
import pandas as pd


def h64(s: pd.Series) -> np.ndarray:
    return np.fromiter((int.from_bytes(hashlib.blake2b(x.encode(), digest_size=8).digest(), "little")
                        for x in s), np.uint64, len(s))


def key_series(df):
    return df.player + "\x00" + df.fen + "\x00" + df.target_move


print("=== 1. key -> game_id map from the gid tranches", flush=True)
key2games: dict[int, list] = defaultdict(list)
for pat in ("data/positions/style_raw_gid/*/part-*.parquet",
            "data/positions/hi2800_raw_gid/*/part-*.parquet"):
    for f in sorted(glob.glob(pat)):
        df = pd.read_parquet(f, columns=["player", "fen", "target_move", "game_id"])
        ks = h64(key_series(df)); gs = h64(df.game_id)
        for k, g in zip(ks, gs):
            key2games[int(k)].append(int(g))
print(f"    {len(key2games):,} unique keys", flush=True)

print("=== 2. training exposure: game -> (side seen)", flush=True)
train_game_players: dict[int, set] = defaultdict(set)
for name in ("style_support_tc", "base_extra", "hi2800_support"):
    for f in sorted(glob.glob(f"data/positions/{name}/positions_*.parquet")):
        df = pd.read_parquet(f, columns=["player", "fen", "target_move"])
        ks = h64(key_series(df)); ps = h64(df.player)
        for k, p in zip(ks, ps):
            for g in key2games.get(int(k), ()):
                train_game_players[g].add(int(p))
print(f"    {len(train_game_players):,} training games", flush=True)

print("=== 3. eval masks (row-aligned to perplayer_main)", flush=True)
exposed, opp_only, ref_ok, plys = [], [], [], []
for name in ("style_query_tc", "hi2800_query"):
    for f in sorted(glob.glob(f"data/positions/{name}/positions_*.parquet")):
        df = pd.read_parquet(f, columns=["player", "fen", "target_move", "ply", "clk_self"])
        ks = h64(key_series(df)); ps = h64(df.player)
        ex = np.zeros(len(df), bool); op = np.zeros(len(df), bool)
        for i, (k, p) in enumerate(zip(ks, ps)):
            for g in key2games.get(int(k), ()):
                sides = train_game_players.get(g)
                if sides:
                    ex[i] = True
                    if int(p) not in sides:
                        op[i] = True
        exposed.append(ex); opp_only.append(op)
        ref_ok.append((df.ply.values >= 10) & (df.clk_self.values >= 30))
        plys.append(df.ply.values)
exposed = np.concatenate(exposed); opp_only = np.concatenate(opp_only)
ref_ok = np.concatenate(ref_ok); plys = np.concatenate(plys)
np.save("data/movehead_cache/sibling_mask.npy", exposed)
np.save("data/movehead_cache/reference_mask.npy", ref_ok)

print("=== 4. band tables from the per-row NLL dump", flush=True)
pp = pd.read_parquet("data/movehead_cache/perplayer_main.parquet")
# The masks above live in the raw (pre-exclusion) parquet universe and are
# saved that way for downstream consumers (robustness_slices.py bridges them
# itself); the per-player dump is human-only, so bridge before the band tables.
if len(pp) != len(exposed):
    bridge = np.load("data/movehead_cache/exclusion_bridge_main.npy")
    assert len(bridge) == len(exposed) and int(bridge.sum()) == len(pp), \
        (len(bridge), len(exposed), int(bridge.sum()), len(pp))
    exposed, opp_only, ref_ok = exposed[bridge], opp_only[bridge], ref_ok[bridge]
assert len(pp) == len(exposed), (len(pp), len(exposed))
out = {"masks": {"n": int(len(pp)),
                 "exposed_any_pct": round(100 * exposed.mean(), 2),
                 "exposed_opponent_only_pct": round(100 * opp_only.mean(), 2),
                 "reference_slice_pct": round(100 * ref_ok.mean(), 2)}}


def bands_for(mask, tag):
    r = {}
    for lo, hi in [(2500, 2800), (2800, 2900), (2900, 3000), (3000, 4000), (2500, 4000)]:
        mk = mask & (pp.elo.values >= lo) & (pp.elo.values < hi)
        if mk.sum() < 500:
            continue
        sub = pp[mk]
        g = lambda c: round(float(100 * (sub.nll_m3.sum() - sub[c].sum()) / sub.nll_m3.sum()), 3)
        r[f"{lo}-{hi}"] = {"n": int(mk.sum()), "base": g("nll_base"), "personal": g("nll_personal"),
                           "identity": round(float(100 * (sub.nll_generic.sum() - sub.nll_personal.sum())
                                                   / sub.nll_generic.sum()), 3)}
    out[tag] = r


bands_for(np.ones(len(pp), bool), "all_rows")
bands_for(~exposed, "sibling_free")
bands_for(~opp_only, "opponent_clean")
bands_for(ref_ok, "reference_convention")
json.dump(out, open("data/movehead_cache/sibling_audit.json", "w"), indent=1)
print(json.dumps(out, indent=1))
print("SIBLING AUDIT DONE", flush=True)
