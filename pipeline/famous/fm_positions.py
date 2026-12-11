"""Famous-players appendix (arXiv only), step 1: clean the chessgames.com PGN collections and write
the champions' decisions in the featurizer's row schema (paper: arXiv appendix "Ten champions";
numbers.json `famous`).

The PGNs are the authors' paid chessgames.com download and are NOT redistributed; this script reads
them on the cluster's scratch space (chmod 700) and every output it writes stays there except the aggregate
summaries (fm_clean_summary.json, fm_conversion_standard.json, fm_alias_table.json).

Cleaning rules (agreed with the authors, from the format audit famous/pgn_audit.py):
  - standard starting position only: games with SetUp/FEN tags, a non-standard Variant tag, or an
    odds event are dropped; consultation/allied games (several players on one side) are dropped;
  - mainline moves only (comments, variations and NAGs ignored); games that fail to parse, contain
    an illegal move, end in '*', or have fewer than 10 moves (20 plies) are dropped;
  - duplicates within a file (same players, year and moves) are dropped; a game shared by two
    champions' files is kept in each (only that file's champion's moves are scored) and flagged
    `xdup` so pooled totals count it once;
  - only the champion's own moves are rows: the champion's side is the one whose name matches the
    file's alias pattern (ALIASES); games where neither or both sides match are dropped;
  - game type from Event/Site hints: simul and blindfold games are counted and dropped; blitz,
    bullet, speed, armageddon, online -> "fast" (time-control input 180+2), rapid/active ->
    "fast" (900+10); everything else -> "classical" (5400+30). No game has move clocks (clk -1).
Ratings (Maia-3 and Matilda condition on Lichess-scale ratings of both players):
  - a recorded Elo in these PGNs is a FIDE standard rating, so it is mapped with a linear fit of
    Lichess blitz on FIDE standard, refit here on the linked (Lichess, FIDE) pairs of the
    over-the-board test (otb/linkage/pairs.parquet; same filters: >= 100 Lichess blitz games, not
    provisional, RD <= 90; FIDE standard 2400-2900);
  - an unrecorded rating is assigned: the champion the FIDE-2700 equivalent, the opponent the
    FIDE-2500 equivalent (same map);
  - sensitivity: both players shifted by -200 / +200 Lichess points on a fixed 25% of games
    (md5(game key) % 4 == 0); offset 0 keeps every game.
Chronological split (for the personal style vector): each champion's kept decisions are ordered by
game date (unknown month/day -> 01) and the first half of games is `early` (fit), the rest `late`.

Outputs (cluster): code/data/positions/fm_<type>_<off>/positions_NNNN.parquet (5,000 rows each),
type in {fast, classical}, off in {m200, 0, p200}; columns as extract_style_players.py (fen,
target_move, elo_self, elo_oppo, ply, board_history, player, player_id, time_class, tc_base,
tc_inc, clk_self) plus champion, game_key, date, half, xdup, elo_recorded_self/oppo, sens.
famous/fm_clean_summary.json (counts per champion and drop reason), fm_conversion_standard.json,
fm_alias_table.json, and the private famous/fm_games.parquet (move lists, for Allie).

  python famous/fm_positions.py <pgn_dir> <famous_root> <code_root>
"""
from __future__ import annotations

import collections, hashlib, io, json, os, re, sys
from pathlib import Path

import chess, chess.pgn
import numpy as np, pandas as pd

PGN, ROOT, CODE = (Path(a) for a in sys.argv[1:4])
OTB = Path(os.environ["RUN_ROOT"]) / "otb"
HIST, SHARD, MIN_PLIES = 8, 5000, 20
OFFSETS = {"m200": -200, "0": 0, "p200": 200}
TC = {"blitz": (180, 2), "rapid": (900, 10), "classical": (5400, 30), "simul": (5400, 30), "blindfold": (5400, 30)}
CHAMPS = {  # file -> (champion key, display name, pattern matching that champion's name variants)
    "alexander_alekhine.pgn": ("alekhine", "Alexander Alekhine", r"\bAlekhine\b|\bAljechin\b|\bAlechin\b"),
    "anatoly_karpov_chessgames.pgn": ("karpov", "Anatoly Karpov", r"\bKarpov,?\s*(A\b|Anatoly)|Anatoly\s+(Evgenyevich\s+)?Karpov"),
    "bobby_fischer_chessgames_new.pgn": ("fischer", "Bobby Fischer", r"(Robert|Bobby)\s+(James\s+)?Fischer|\bFischer,\s*R"),
    "emanual_lasker.pgn": ("lasker", "Emanuel Lasker", r"Emanuel\s+Lasker|\bLasker,\s*E"),
    "garry_kasparov.pgn": ("kasparov", "Garry Kasparov", r"Garry\s+(Kimovich\s+)?Kasparov|\bKasparov,\s*G"),
    "jose_capablanca.pgn": ("capablanca", "Jose Raul Capablanca", r"\bCapablanca\b"),
    "magnus_carlsen.pgn": ("carlsen", "Magnus Carlsen", r"Magnus\s+Carlsen|\bCarlsen,\s*M"),
    "mikhail_botvinnik.pgn": ("botvinnik", "Mikhail Botvinnik", r"Mikhail\s+(Moiseyevich\s+)?Botvinnik|\bBotvinnik,\s*M"),
    "mikhail_tal_games_chessgames.pgn": ("tal", "Mikhail Tal", r"Mikhail\s+(Nekhemievich\s+)?Tal\b|\bTal,\s*M"),
    "vladimir_kramnik.pgn": ("kramnik", "Vladimir Kramnik", r"Vladimir\s+(Borisovich\s+)?Kramnik|\bKramnik,\s*V"),
}
H = {k: re.compile(v, re.I) for k, v in {
    "simul": r"simul|exhib", "blindfold": r"blind", "odds": r"odds", "consultation": r"consult|allies",
    "blitz": r"blitz|lightning|speed|bullet|armageddon|banter|titled tuesday",
    "online": r"online|chess\.com|lichess|\bicc\b|internet|playchess|titled",
    "rapid": r"rapid|\bactive\b|quick|tie.?break"}.items()}
MULTI = re.compile(r"/|\ballies\b|\bconsult|&| and ", re.I)


def fit_standard():
    p = pd.read_parquet(OTB / "linkage" / "pairs.parquet")
    p = p[(p.lichess_blitz_games >= 100) & (~p.lichess_blitz_prov.astype(bool)) & (p.lichess_blitz_rd <= 90)
          & p.fide_standard.between(2400, 2900)]
    a, b = np.polyfit(p.fide_standard.astype(float), p.lichess_blitz.astype(float), 1)
    resid = p.lichess_blitz - (a * p.fide_standard + b)
    out = {"n": int(len(p)), "slope": round(float(a), 4), "intercept": round(float(b), 1),
           "resid_sd": round(float(resid.std(ddof=2)), 1), "fide_range": [int(p.fide_standard.min()), int(p.fide_standard.max())],
           "pred_at": {str(x): int(round(a * x + b)) for x in (2400, 2500, 2600, 2700, 2800)},
           "source": "otb/linkage/pairs.parquet (Lichess 2026-12-08, FIDE list 2026-12); filters as the OTB fits"}
    return out


def gtype(ev):
    for k in ("simul", "blindfold", "odds", "consultation"):
        if H[k].search(ev):
            return k
    if H["rapid"].search(ev):
        return "rapid"
    if H["blitz"].search(ev) or H["online"].search(ev):
        return "blitz"
    return "classical"


def main():
    conv = fit_standard()
    json.dump(conv, open(ROOT / "fm_conversion_standard.json", "w"), indent=1)
    lich = lambda fide: conv["slope"] * fide + conv["intercept"]
    summ, aliases, rows, games = {}, {}, [], []
    seen_global = collections.defaultdict(list)
    for fname, (ck, disp, pat) in CHAMPS.items():
        rx = re.compile(pat, re.I)
        text = open(PGN / fname, encoding="utf-8", errors="replace").read()
        raws = [g for g in re.split(r"\n(?=\[Event )", text) if g.strip().startswith("[Event ")]
        drop, kept_type = collections.Counter(), collections.Counter()
        names, keys_here = collections.Counter(), set()
        for raw in raws:
            h = dict(re.findall(r'^\[(\w+) "([^"]*)"\]', raw, re.M))
            if "FEN" in h or h.get("SetUp") == "1" or (h.get("Variant", "standard").lower() not in ("standard", "")):
                drop["nonstandard_start"] += 1; continue
            if MULTI.search(h.get("White", "")) or MULTI.search(h.get("Black", "")):
                drop["multi_player_side"] += 1; continue
            t = gtype(h.get("Event", "") + " " + h.get("Site", ""))
            if t in ("odds", "consultation"):
                drop[t] += 1; continue
            if t in ("simul", "blindfold"):
                drop[t] += 1  # excluded from the headline; still written (offset 0 only) for the private log
            if h.get("Result", "*") not in ("1-0", "0-1", "1/2-1/2"):
                drop["unfinished_result"] += 1; continue
            wm, bm = bool(rx.search(h.get("White", ""))), bool(rx.search(h.get("Black", "")))
            if wm == bm:
                drop["champion_side_unclear"] += 1; continue
            names[h["White"] if wm else h["Black"]] += 1
            g = chess.pgn.read_game(io.StringIO(raw))
            if g is None or g.errors:
                drop["parse_error"] += 1; continue
            moves = list(g.mainline_moves())
            if len(moves) < MIN_PLIES:
                drop["under_10_moves"] += 1; continue
            d = h.get("Date", "????.??.??"); y = d[:4]
            key = hashlib.sha1((h.get("White", "") + "|" + h.get("Black", "") + "|" + y + "|" + " ".join(m.uci() for m in moves)).encode()).hexdigest()
            if key in keys_here:
                drop["duplicate_in_file"] += 1; continue
            keys_here.add(key); seen_global[key].append(ck)
            date = (y if y.isdigit() else "0000") + "-" + (d[5:7] if d[5:7].isdigit() else "01") + "-" + (d[8:10] if d[8:10].isdigit() else "01")
            we, be = h.get("WhiteElo", "?"), h.get("BlackElo", "?")
            champ_white = wm
            rec_self = int(we) if (we.isdigit() and champ_white) else int(be) if (be.isdigit() and not champ_white) else None
            rec_oppo = int(be) if (be.isdigit() and champ_white) else int(we) if (we.isdigit() and not champ_white) else None
            fide_self = rec_self if rec_self else 2700
            fide_oppo = rec_oppo if rec_oppo else 2500
            kept_type[t] += 1
            games.append({"game_key": key, "champion": ck, "colour": "white" if wm else "black", "time_class": t,
                          "uci": " ".join(mv.uci() for mv in moves), "fide_white": (fide_self if wm else fide_oppo),
                          "fide_black": (fide_oppo if wm else fide_self), "date": date})
            board, hist = chess.Board(), []
            for i, mv in enumerate(moves):
                if (board.turn == chess.WHITE) == champ_white and i >= 2:
                    rows.append({"fen": board.fen(), "target_move": mv.uci(), "ply": i, "board_history": "|".join(hist[-HIST:]),
                                 "champion": ck, "time_class": t, "tc_base": TC[t][0], "tc_inc": TC[t][1], "clk_self": -1,
                                 "fide_self": fide_self, "fide_oppo": fide_oppo,
                                 "elo_recorded_self": rec_self is not None, "elo_recorded_oppo": rec_oppo is not None,
                                 "game_key": key, "date": date, "colour": "white" if champ_white else "black",
                                 "opponent": h.get("Black" if champ_white else "White", ""), "result": h["Result"],
                                 "event": h.get("Event", ""), "site": h.get("Site", "")})
                hist.append(board.fen()); board.push(mv)
        summ[ck] = {"display": disp, "games_in_file": len(raws), "dropped": dict(drop),
                    "kept_games_by_type": dict(kept_type), "kept_games": int(sum(kept_type.values()))}
        aliases[ck] = names.most_common()
    D = pd.DataFrame(rows)
    D["xdup"] = D["game_key"].map(lambda k: len(seen_global[k]) > 1)
    D["gtype"] = np.select([D["time_class"].isin(["simul", "blindfold"]), D["time_class"] == "classical"],
                           [D["time_class"], "classical"], "fast")
    # chronological halves per champion, by game
    half = {}
    for ck, g in D.groupby("champion"):
        order = g.drop_duplicates("game_key").sort_values(["date", "game_key"])["game_key"].tolist()
        cut = len(order) // 2
        half.update({k: ("early" if i < cut else "late") for i, k in enumerate(order)})
    D["half"] = D["game_key"].map(half)
    D["sens"] = [int(hashlib.md5(k.encode()).hexdigest(), 16) % 4 == 0 for k in D["game_key"]]
    ids = {ck: i + 1 for i, ck in enumerate(sorted(CHAMPS[f][0] for f in CHAMPS))}
    D["player"] = D["champion"]; D["player_id"] = D["champion"].map(ids)
    for ck in summ:
        g = D[D.champion == ck]
        summ[ck]["decisions"] = {gt: int((g.gtype == gt).sum()) for gt in ("fast", "classical", "simul", "blindfold")}
        summ[ck]["decisions_by_half"] = {f"{gt}_{hf}": int(((g.gtype == gt) & (g.half == hf)).sum()) for gt in ("fast", "classical") for hf in ("early", "late")}
        summ[ck]["elo_recorded_share"] = round(float(g.elo_recorded_self.mean()), 3) if len(g) else None
        summ[ck]["years"] = [g.date.min()[:4], g.date.max()[:4]] if len(g) else None
    summ["_pooled"] = {"games": int(D.game_key.nunique()), "decisions": int(len(D)),
                       "cross_file_games": int(D.loc[D.xdup, "game_key"].nunique()), "player_ids": ids}
    pd.DataFrame(games).to_parquet(ROOT / "fm_games.parquet", index=False)  # private (move lists), for Allie
    if os.environ.get("FM_GAMES_ONLY") == "1":
        print("games table only:", len(games)); return
    for gt in ("fast", "classical", "simul", "blindfold"):
        for tag, off in (OFFSETS.items() if gt in ("fast", "classical") else [("0", 0)]):
            E = D[(D.gtype == gt) & (D.sens if off else True)].copy().reset_index(drop=True)
            E["elo_self"] = np.round(lich(E.fide_self) + off).astype(int)
            E["elo_oppo"] = np.round(lich(E.fide_oppo) + off).astype(int)
            out = CODE / "data" / "positions" / f"fm_{gt}_{tag}"
            out.mkdir(parents=True, exist_ok=True)
            for k in range(0, len(E), SHARD):
                E.iloc[k:k + SHARD].reset_index(drop=True).to_parquet(out / f"positions_{k // SHARD:04d}.parquet", index=False)
            summ["_pooled"][f"rows_{gt}_{tag}"] = int(len(E))
    json.dump(summ, open(ROOT / "fm_clean_summary.json", "w"), indent=1)
    json.dump(aliases, open(ROOT / "fm_alias_table.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items()}, indent=1)[:4000])


if __name__ == "__main__":
    main()
