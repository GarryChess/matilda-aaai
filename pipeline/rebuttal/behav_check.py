"""E0g: per-account engine-behaviour check on 2800+ rows (no masks: every account, kept or
excluded). For each account: rows, mean Elo, Stockfish top-1 agreement of the played move,
and mean centipawn loss (best - played, capped at 1000; played move among the scored
candidates). Accounts are classed from the Oct users snapshot so excluded accounts can be
compared with FIDE-titled humans at the same rating (the Regan-Haworth-style check).

  MASK_DIR=none OUT_DIR=... python rebuttal/behav_check.py [users json]
"""
import json, os, sys

import numpy as np, pandas as pd

os.environ.setdefault("MASK_DIR", "none")
sys.path.insert(0, "rebuttal")
from train_rb import Loader, files, log, OUT, SIDECAR

USERS = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "data/rebuttal/lichess_users_2026-10-25.json"))
PDIR = {"style_support": "style_support_tc", "style_query": "style_query_tc", "style_heldout": "style_heldout_tc"}
SPLITS = ("style_support", "style_query", "style_heldout", "base_extra", "hi2800_support", "hi2800_query",
          "hi2800_heldout", "hi3k_support", "hi3k_query", "hi3k_heldout")


def klass(n):
    u = USERS.get(n)
    if u is None or u.get("missing"):
        return "missing"
    if u.get("title") == "BOT":
        return "bot"
    if u.get("tosViolation"):
        return "tos"
    if u.get("closed") or u.get("disabled"):
        return "closed"
    return "titled_open" if u.get("title") else "untitled_open"


def main():
    L = Loader(); acc = []
    for split in SPLITS:
        fs = files(split)
        for D in L.groups(fs, SIDECAR, 2800):
            names = np.empty(len(D["row"]), object)
            for i in np.unique(D["shard"]):
                ndir, stem = fs[i].split("/")[-1].replace(".npz", "").split("__")
                pl = pd.read_parquet(f"data/positions/{PDIR.get(ndir, ndir)}/{stem}.parquet", columns=["player"]).player.values
                mk = D["shard"] == i
                names[mk] = pl[D["row"][mk]]
            cp, rk = D["sf_cp"].astype(np.float64), D["sf_rank"]
            scored = (cp > -32001) & (D["sf_valid"][:, None] > 0) & (D["cand_valid"] > 0)
            slot = (D["cand_idx"] == D["target"][:, None]) & scored
            ok = slot.any(1)
            best = np.where(scored, cp, -1e9).max(1)
            played = np.where(slot, cp, 0).sum(1)
            acc.append(pd.DataFrame({"player": names[ok], "elo": D["elo_self"][ok],
                                     "agree": (np.where(slot, rk, 0).sum(1) == 1)[ok],
                                     "cploss": np.minimum(best - played, 1000)[ok]}))
        log({"split": split, "rows": int(sum(len(a) for a in acc))})
    df = pd.concat(acc, ignore_index=True)
    per = df.groupby("player").agg(rows=("elo", "size"), elo=("elo", "mean"), agree=("agree", "mean"),
                                   cploss=("cploss", "mean")).reset_index()
    per["class"] = per.player.map(klass)
    per.to_csv(f"{OUT}/accounts.csv", index=False)
    out = {}
    for lo, hi in ((2800, 2900), (2900, 3000), (3000, 4000), (2800, 4000)):
        p = per[(per.elo >= lo) & (per.elo < hi) & (per.rows >= 50)]
        out[f"{lo}-{hi}"] = {c: {"accounts": int(len(g)), "rows": int(g.rows.sum()),
                                 "agree_median": round(float(g.agree.median()), 4),
                                 "agree_rowmean": round(float(np.average(g.agree, weights=g.rows)), 4),
                                 "cploss_median": round(float(g.cploss.median()), 1)}
                             for c, g in p.groupby("class")}
    json.dump(out, open(f"{OUT}/summary.json", "w"), indent=1)
    log({"summary": out}); log({"done": True})


if __name__ == "__main__":
    main()
