"""Over-the-board (OTB) test, step 1: select rapid/blitz games with move clocks from the Lichess
broadcast database (paper: supplement "Over-the-board games"; numbers.json section `otb`).

Inputs : otb/raw/lichess_db_broadcast_YYYY-MM.pgn.zst  (https://database.lichess.org/broadcast/,
         fetched 2026-12-08; sha256 recorded in otb/raw/SHA256SUMS by the fetch step)
Outputs: otb/filt/games.parquet  -- one row per kept game: month, event/broadcast, round, game URL,
         white/black names, FIDE IDs, header ratings and titles, TimeControl text, estimated base
         time (s) and increment (s) from the clocks, time-control class, number of clocked plies,
         and the full PGN text (for featurization).
         otb/filt/filter_summary.json -- counts at every filter step.

Kept: standard chess from the initial position, both FIDE IDs present, every ply clocked (%clk),
>= 20 plies, and a rapid or blitz time control. The TimeControl header is free text and often
missing, so the base time is estimated from each side's first clock reading (rounded up to the
minute) and the increment from the median clock gain over the first moves; the class uses the
paper's convention base + 40 * increment: blitz < 480 s, rapid 480-1800 s. Classical and
unclocked games are dropped. Ratings are resolved later against the official FIDE lists
(otb_fide.py), not from these headers.

  python otb/otb_filter.py <otb_root>
"""
from __future__ import annotations

import io, json, os, re, subprocess, sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("RUN_ROOT", ".") + "/otb")
HDR = re.compile(r'^\[(\w+) "(.*)"\]\s*$')
CLK = re.compile(r"\[%clk (\d+):(\d\d):(\d\d(?:\.\d+)?)\]")


def games(path):
    p = subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE)
    buf, hdr, body = [], {}, []
    for raw in io.TextIOWrapper(p.stdout, encoding="utf-8", errors="replace"):
        line = raw.rstrip("\n")
        m = HDR.match(line)
        if m:
            if body:
                yield hdr, "\n".join(buf)
                buf, hdr, body = [], {}, []
            hdr[m.group(1)] = m.group(2)
            buf.append(line)
        else:
            buf.append(line)
            if line.strip():
                body.append(line)
    if hdr:
        yield hdr, "\n".join(buf)


def clock_stats(text):
    movetext = text.split("\n\n", 1)[1] if "\n\n" in text else text
    secs = [int(h) * 3600 + int(m) * 60 + float(s) for h, m, s in CLK.findall(movetext)]
    return secs, movetext


def classify(secs):
    w, b = secs[0::2], secs[1::2]
    if len(w) < 6 or len(b) < 6:
        return None
    base = 60 * -(-max(w[0], b[0]) // 60)  # first reading, rounded up to the minute
    gains = [w[i + 1] - w[i] for i in range(min(8, len(w) - 1))] + [b[i + 1] - b[i] for i in range(min(8, len(b) - 1))]
    gains = sorted(g for g in gains if g > -600)
    inc = max(0.0, round(gains[len(gains) * 3 // 4]) if gains else 0.0)  # upper quartile: moves made fast gain ~inc
    tot = base + 40 * inc
    cls = "blitz" if tot < 480 else ("rapid" if tot <= 1800 else "classical")
    return base, inc, cls


def main():
    raw = sorted((ROOT / "raw").glob("lichess_db_broadcast_*.pgn.zst"))
    c, rows = Counter(), []
    for f in raw:
        month = f.name.split("_")[-1][:7]
        for h, text in games(f):
            c["games"] += 1
            if h.get("Variant", "Standard") != "Standard" or "FEN" in h:
                c["drop_variant_or_setup"] += 1; continue
            wid, bid = h.get("WhiteFideId", "").strip(), h.get("BlackFideId", "").strip()
            if not (wid.isdigit() and bid.isdigit() and int(wid) > 0 and int(bid) > 0):
                c["drop_no_fide_id"] += 1; continue
            secs, movetext = clock_stats(text)
            plies = len(re.findall(r"\{[^}]*\[%clk", movetext))
            if plies < 20:
                c["drop_short_or_unclocked"] += 1; continue
            k = classify(secs)
            if k is None:
                c["drop_clock_parse"] += 1; continue
            base, inc, cls = k
            c[f"class_{cls}"] += 1
            if cls == "classical":
                continue
            rows.append({"month": month, "event": h.get("Event", ""), "broadcast": h.get("BroadcastName", ""),
                         "round": h.get("Round", ""), "game_url": h.get("GameURL", ""),
                         "date": h.get("UTCDate", h.get("Date", "")),
                         "white": h.get("White", ""), "black": h.get("Black", ""),
                         "white_fide": int(h["WhiteFideId"]), "black_fide": int(h["BlackFideId"]),
                         "white_elo_hdr": int(h["WhiteElo"]) if h.get("WhiteElo", "").isdigit() else None,
                         "black_elo_hdr": int(h["BlackElo"]) if h.get("BlackElo", "").isdigit() else None,
                         "white_title": h.get("WhiteTitle", ""), "black_title": h.get("BlackTitle", ""),
                         "tc_text": h.get("TimeControl", ""), "base_s": base, "inc_s": inc, "tc_class": cls,
                         "plies_clocked": plies, "result": h.get("Result", ""), "pgn": text})
    df = pd.DataFrame(rows)
    # the same game can be broadcast twice (mirror broadcasts): keep the first copy
    n0 = len(df)
    df["key"] = df["white_fide"].astype(str) + "-" + df["black_fide"].astype(str) + "-" + df["date"] + "-" + df["pgn"].str.extract(r"\n\n(.{0,200})", expand=False).fillna("")
    df = df.drop_duplicates("key").drop(columns="key")
    c["dropped_duplicate_broadcasts"] = n0 - len(df)
    c["kept"] = len(df)
    (ROOT / "filt").mkdir(exist_ok=True)
    df.to_parquet(ROOT / "filt" / "games.parquet", index=False)
    json.dump({"counts": dict(c), "by_class": df["tc_class"].value_counts().to_dict(),
               "months": sorted(df["month"].unique().tolist())}, open(ROOT / "filt" / "filter_summary.json", "w"), indent=1)
    print(json.dumps(dict(c)))


if __name__ == "__main__":
    main()
