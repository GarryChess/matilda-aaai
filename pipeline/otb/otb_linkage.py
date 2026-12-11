"""Over-the-board (OTB) test, step 3: pairs of (FIDE rating, Lichess rating) for the same player,
used to put OTB players on the Lichess rating scale Maia-3 and Matilda condition on (paper:
supplement "Over-the-board games", rating conversion; numbers.json `otb.conversion`).

Lichess does not publish which account belongs to which FIDE ID, so the link is built from what the
account holder states publicly and checked against FIDE's own record:
  source "profile": the Lichess profile's real-name field matches a FIDE name (same tokens, any
          order, accents folded), the Lichess title (verified by Lichess against FIDE) equals the FIDE
          title, and -- when the profile also states a FIDE rating -- it is within 100 points of the
          FIDE standard rating. Ambiguous names (more than one FIDE candidate) are dropped.
Only FIDE-titled Lichess accounts are candidates (GM, IM, FM, CM, WGM, WIM, WFM, WCM), taken from
the camera-ready account re-query (data/rebuttal/lichess_users_2026-10-25.json, copied to
otb/linkage/) plus the Lichess blitz and bullet top-200 leaderboards.

Inputs : otb/linkage/lichess_users_2026-10-25.json; Lichess API (/api/users bulk, /api/player/top);
         otb/fide/players_current.parquet (2026-12 list).
Outputs: otb/linkage/profiles.json        (raw API profile snapshot, fetch date recorded)
         otb/linkage/pairs.parquet        (username, fideid, source, lichess blitz rating/games/rd,
                                           FIDE standard/rapid/blitz, title, birth year)
         otb/linkage/conversion.json      (linear and isotonic fits Lichess_blitz ~ FIDE_blitz and
                                           ~ FIDE_rapid; n, residual SD, per-band summaries)
Minors (birth year >= 2009) are kept for the fit but never named in any output: their rows carry
fideid only (no username, no FIDE name).

  python otb/otb_linkage.py <otb_root>
"""
from __future__ import annotations

import datetime, json, os, subprocess, sys, time, unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("RUN_ROOT", ".") + "/otb")
L = ROOT / "linkage"
TITLES = {"GM", "IM", "FM", "CM", "WGM", "WIM", "WFM", "WCM"}
FIDE_T = {"GM": "GM", "IM": "IM", "FM": "FM", "CM": "CM", "WGM": "WGM", "WIM": "WIM", "WFM": "WFM", "WCM": "WCM"}
MINOR_YEAR = 2009
FIT_LO, FIT_HI = 2400, 2900


def api(args):
    out = subprocess.run(["curl", "-s", "-m", "60", "-A", "research-script"] + args, capture_output=True, text=True).stdout
    return out


def fold(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return frozenset(t for t in "".join(ch if ch.isalpha() else " " for ch in s).split() if len(t) > 1)


def profiles():
    p = L / "profiles.json"
    if p.exists():
        return json.load(open(p))
    U = json.load(open(L / "lichess_users_2026-10-25.json"))
    names = {u["username"] for u in U.values() if u.get("title") in TITLES and not u.get("closed") and not u.get("disabled") and not u.get("tosViolation")}
    for perf in ("blitz", "bullet"):
        top = json.loads(api([f"https://lichess.org/api/player/top/200/{perf}", "-H", "Accept: application/vnd.lichess.v3+json"]) or "{}")
        names |= {u["username"] for u in top.get("users", []) if u.get("title") in TITLES}
    names = sorted(names)
    got = []
    for i in range(0, len(names), 300):
        r = api(["-X", "POST", "https://lichess.org/api/users", "-H", "Content-Type: text/plain", "--data", ",".join(names[i:i + 300])])
        got += json.loads(r or "[]")
        time.sleep(2)
    snap = {"fetched": datetime.date.today().isoformat(), "n_requested": len(names), "users": [
        {"username": u["username"], "title": u.get("title"), "profile": {k: v for k, v in (u.get("profile") or {}).items() if k in ("realName", "fideRating", "flag")},
         "blitz": (u.get("perfs") or {}).get("blitz", {}), "tos": u.get("tosViolation"), "disabled": u.get("disabled")} for u in got]}
    json.dump(snap, open(p, "w"), indent=1)
    return snap


def fits(x, y):
    from sklearn.isotonic import IsotonicRegression
    A = np.vstack([x, np.ones_like(x)]).T
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - (a * x + b)
    iso = IsotonicRegression(out_of_bounds="clip").fit(x, y)
    rng = np.random.default_rng(23)
    boots = []
    for _ in range(2000):
        i = rng.integers(0, len(x), len(x))
        (ab, bb), *_ = np.linalg.lstsq(A[i], y[i], rcond=None)
        boots.append([ab * f + bb for f in (2400, 2500, 2600, 2700, 2800, 2900)])
    boots = np.array(boots)
    grid = [2400, 2500, 2600, 2700, 2800, 2900]
    return {"n": int(len(x)), "linear": {"slope": round(float(a), 3), "intercept": round(float(b), 1),
                                          "resid_sd": round(float(res.std(ddof=2)), 1)},
            "linear_at": {str(g): {"pred": round(float(a * g + b)), "ci": [round(float(np.percentile(boots[:, k], 2.5))), round(float(np.percentile(boots[:, k], 97.5)))]}
                          for k, g in enumerate(grid)},
            "isotonic_at": {str(g): round(float(iso.predict([g])[0])) for g in grid},
            "by_band": {f"{lo}-{lo + 100}": {"n": int(((x >= lo) & (x < lo + 100)).sum()),
                                              "mean_offset": round(float((y - x)[(x >= lo) & (x < lo + 100)].mean()), 1) if ((x >= lo) & (x < lo + 100)).sum() else None,
                                              "sd_offset": round(float((y - x)[(x >= lo) & (x < lo + 100)].std()), 1) if ((x >= lo) & (x < lo + 100)).sum() > 1 else None}
                        for lo in range(2200, 3000, 100)}}


def main():
    snap = profiles()
    F = pd.read_parquet(ROOT / "fide" / "players_current.parquet")
    F = F[F["title"].isin(list(FIDE_T.values()))].copy()
    F["key"] = F["name"].map(fold)
    by_key = F.groupby("key")
    pairs = []
    for u in snap["users"]:
        rn = (u["profile"] or {}).get("realName")
        if not rn or u.get("tos") or u.get("disabled"):
            continue
        k = fold(rn)
        if len(k) < 2 or k not in by_key.groups:
            continue
        cand = F.loc[by_key.groups[k]]
        cand = cand[cand["title"] == FIDE_T.get(u["title"])]
        fr = (u["profile"] or {}).get("fideRating")
        if fr:
            cand = cand[(cand["standard"].fillna(-999) - fr).abs() <= 100]
        if len(cand) != 1:
            continue
        c = cand.iloc[0]
        b = u.get("blitz") or {}
        minor = bool(c["birth_year"] and c["birth_year"] >= MINOR_YEAR)
        pairs.append({"username": None if minor else u["username"], "fideid": int(c["fideid"]), "source": "profile",
                      "title": c["title"], "birth_year": c["birth_year"], "minor": minor,
                      "lichess_blitz": b.get("rating"), "lichess_blitz_games": b.get("games"), "lichess_blitz_rd": b.get("rd"),
                      "lichess_blitz_prov": bool(b.get("prov")),
                      "fide_standard": c["standard"], "fide_rapid": c["rapid"], "fide_blitz": c["blitz"]})
    P = pd.DataFrame(pairs)
    P.to_parquet(L / "pairs.parquet", index=False)
    for c in ("fide_standard", "fide_rapid", "fide_blitz"):  # FIDE lists write 0 for "no rating"
        P[c] = P[c].where(P[c] > 0)
    ok = P[(P["lichess_blitz_games"].fillna(0) >= 100) & ~P["lichess_blitz_prov"] & (P["lichess_blitz_rd"].fillna(999) <= 90)]
    out = {"fetched": snap["fetched"], "fide_list": "2026-12", "candidates": snap["n_requested"], "profiles": len(snap["users"]),
           "linked": int(len(P)), "usable": int(len(ok)),
           "filter": "Lichess blitz >= 100 games, not provisional, RD <= 90"}
    for kind in ("blitz", "rapid"):  # fit range FIDE 2400-2900 (the approved plan)
        q = ok.dropna(subset=[f"fide_{kind}"])
        q = q[(q[f"fide_{kind}"] >= FIT_LO) & (q[f"fide_{kind}"] <= FIT_HI)]
        out[f"lichess_blitz_vs_fide_{kind}"] = fits(q[f"fide_{kind}"].to_numpy(float), q["lichess_blitz"].to_numpy(float))
        out[f"lichess_blitz_vs_fide_{kind}"]["fide_max"] = int(q[f"fide_{kind}"].max())
        out[f"lichess_blitz_vs_fide_{kind}"]["n_ge_2600"] = int((q[f"fide_{kind}"] >= 2600).sum())
    json.dump(out, open(L / "conversion.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}))
    for kind in ("blitz", "rapid"):
        print(kind, json.dumps(out[f"lichess_blitz_vs_fide_{kind}"]["linear"]), json.dumps(out[f"lichess_blitz_vs_fide_{kind}"]["linear_at"]))


if __name__ == "__main__":
    main()
