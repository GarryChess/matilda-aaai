"""Format audit of the chessgames.com PGN collections (famous-players appendix, arXiv only).

Per file and per era (<1900, 1900-49, 1950-69, 1970-99, 2000+), reports how the PGN format varies:
tag sets and how often each tag is present/unknown; Date precision; Elo presence; result codes;
non-standard starts (SetUp/FEN tags: odds games, Chess960); movetext features (comments {},
variations (), NAGs $n, "..." continuations, clock/eval annotations, 0-0 vs O-O castling);
python-chess parse errors and illegal moves; PlyCount vs parsed plies; games that are not one
player vs one player (consultation "X / Y", "Allies", simul/blindfold/odds/exhibition events);
event-name time-control hints (blitz/rapid/bullet/simul/blindfold/online/odds/consultation);
the player's own colour/name variants; and duplicate games within and across files
(the same game appears in both players' collections when two champions met).

Input: a folder of .pgn files (the user's paid chessgames.com download -- NOT redistributed).
Output: JSON on stdout (aggregate counts only; no game records).

  ../env/venv/bin/python famous/pgn_audit.py $RUN_ROOT/famous/pgn > pgn_audit.json   (cluster)
"""
from __future__ import annotations

import collections, glob, hashlib, io, json, os, re, sys

import chess.pgn

HINTS = {k: re.compile(v, re.I) for k, v in {
    "blitz": r"blitz|lightning|speed|bullet|armageddon|titled tuesday|banter",
    "rapid": r"rapid|active|quick|25 ?min|tie.?break",
    "simul": r"simul|exhib",
    "blindfold": r"blind",
    "online": r"online|chess\.com|lichess|icc|internet|playchess|titled",
    "odds": r"odds",
    "consultation": r"consult|allies",
    "casual": r"casual|offhand|friendly|training|match game|thematic",
}.items()}
ERA = lambda y: "unknown" if y is None else "<1900" if y < 1900 else "1900-49" if y < 1950 else "1950-69" if y < 1970 else "1970-99" if y < 2000 else "2000+"


def movetext_features(raw):
    body = raw.split("\n\n", 1)[1] if "\n\n" in raw else raw
    return {"comments": "{" in body, "variations": "(" in body, "nags": bool(re.search(r"\$\d+", body)),
            "clock": "%clk" in body, "eval": "%eval" in body, "castle_zero": bool(re.search(r"\b0-0(-0)?\b", body)),
            "black_continuation": bool(re.search(r"\d+\.\.\.", body))}


def main(folder):
    out, seen_global = {}, collections.defaultdict(set)
    for path in sorted(glob.glob(os.path.join(folder, "*.pgn"))):
        name = os.path.basename(path)
        text = open(path, encoding="utf-8", errors="replace").read()
        raws = [g for g in re.split(r"\n(?=\[Event )", text) if g.strip().startswith("[Event ")]
        r = collections.defaultdict(collections.Counter)
        tagsets, players = collections.Counter(), collections.Counter()
        for raw in raws:
            h = dict(re.findall(r'^\[(\w+) "([^"]*)"\]', raw, re.M))
            d = h.get("Date", "????.??.??"); y = int(d[:4]) if d[:4].isdigit() else None; e = ERA(y)
            r["era"][e] += 1
            tagsets[tuple(sorted(h))] += 1
            for t, v in h.items():
                r["tag_present"][t] += 1
                if v in ("?", "??", "", "????.??.??", "-"):
                    r["tag_unknown"][t] += 1
            r["date_precision"]["year" if re.match(r"\d{4}\.\?\?\.\?\?", d) else "month" if re.match(r"\d{4}\.\d\d\.\?\?", d) else "day" if re.match(r"\d{4}\.\d\d\.\d\d", d) else "none"] += 1
            for side in ("WhiteElo", "BlackElo"):
                v = h.get(side, "?"); r["elo_" + e]["known" if v.isdigit() else "unknown"] += 1
            r["result"][h.get("Result", "missing")] += 1
            if "FEN" in h or h.get("SetUp") == "1":
                r["nonstandard_start"][e] += 1
            if h.get("Variant") and h.get("Variant").lower() not in ("standard",):
                r["variant"][h["Variant"]] += 1
            ev = h.get("Event", "")
            for k, rx in HINTS.items():
                if rx.search(ev) or rx.search(h.get("Site", "")):
                    r["event_hint_" + e][k] += 1
            for side in ("White", "Black"):
                v = h.get(side, "")
                if re.search(r"/|\ballies\b|\bconsult|&| and ", v, re.I):
                    r["multi_player_side"][e] += 1
                players[v] += 1
            if "TimeControl" in h:
                r["timecontrol_tag"][h["TimeControl"]] += 1
            for k, v in movetext_features(raw).items():
                if v:
                    r["movetext_" + k][e] += 1
            g = chess.pgn.read_game(io.StringIO(raw))
            if g is None:
                r["parse"]["none"] += 1; continue
            if g.errors:
                r["parse"]["errors"] += 1
            plies = sum(1 for _ in g.mainline_moves())
            pc = h.get("PlyCount")
            if pc and pc.isdigit() and int(pc) != plies:
                r["plycount_mismatch"][e] += 1
            if plies == 0:
                r["zero_ply"][e] += 1
            r["plies_" + e]["sum"] += plies
            key = hashlib.sha1((h.get("White", "") + h.get("Black", "") + d[:4] + " ".join(m.uci() for m in g.mainline_moves())).encode()).hexdigest()
            if key in seen_global and name in seen_global[key]:
                r["dup_within_file"][e] += 1
            seen_global[key].add(name)
        out[name] = {"games": len(raws), **{k: dict(v) for k, v in r.items()},
                     "distinct_tag_sets": len(tagsets), "top_tag_sets": [[list(t), n] for t, n in tagsets.most_common(4)],
                     "top_player_names": players.most_common(6)}
    cross = collections.Counter()
    for files in seen_global.values():
        if len(files) > 1:
            cross[" & ".join(sorted(files))] += 1
    out["_cross_file_duplicates"] = dict(cross.most_common(40))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
