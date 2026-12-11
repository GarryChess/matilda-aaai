"""HUMAN-ONLY re-slice of every band table: exclude all rows whose mover is a
Lichess BOT account or TOS-flagged (marked cheater), using the title map from
eval/check_bots.py. Band deltas recompute from the per-row NLL dumps -- no
model re-runs. This is the paper's honest human benchmark.

  .venv/bin/python eval/eval_human_only.py

Writes data/movehead_cache/human_only.json (+ human masks per eval set).
"""
from __future__ import annotations
import glob, json
import numpy as np
import pandas as pd

titles = json.load(open("data/movehead_cache/lichess_titles.json"))
bad = {n for n, t in titles.items() if t.get("title") == "BOT" or t.get("tos")}
print(f"excluding {len(bad):,} accounts (BOT or TOS)", flush=True)

# ---- human mask aligned to perplayer_main row order (style_query_tc then hi2800_query) ----
# Two eras: pre-exclusion dumps contain every row (mask separates bots);
# post-exclusion dumps are ALREADY human-only (loaders filter), so the
# parquet-side rows must be filtered the same way before aligning.
human, elo_chk = [], []
for name in ("style_query_tc", "hi2800_query"):
    for f in sorted(glob.glob(f"data/positions/{name}/positions_*.parquet")):
        df = pd.read_parquet(f, columns=["player", "elo_self"])
        human.append(~df.player.isin(bad).values)
        elo_chk.append(df.elo_self.values)
human = np.concatenate(human); elo_chk = np.concatenate(elo_chk)

pp = pd.read_parquet("data/movehead_cache/perplayer_main.parquet")
if len(pp) == len(human):
    canonical_is_human = False
elif len(pp) == int(human.sum()):
    # dumps are post-exclusion: align by dropping excluded parquet rows
    elo_chk = elo_chk[human]
    human = np.ones(len(pp), bool)
    canonical_is_human = True
    print("dumps are exclusion-filtered: canonical == human-only", flush=True)
else:
    raise AssertionError(f"row alignment broken: dumps {len(pp):,} vs parquets "
                         f"{len(human):,} full / {int(human.sum()):,} human")
np.save("data/movehead_cache/human_mask_main.npy", human)
assert int(np.abs(pp.elo.values - elo_chk).max()) == 0, "elo mismatch after alignment"

out = {"excluded_accounts": len(bad), "canonical_is_human_only": canonical_is_human, "main": {}}
for lo, hi in [(2500, 2600), (2600, 2700), (2700, 2800), (2800, 2900), (2900, 3000), (3000, 4200), (2500, 4200)]:
    for tag, mask in (("all", np.ones(len(pp), bool)), ("human", human)):
        mk = mask & (pp.elo.values >= lo) & (pp.elo.values < hi)
        if mk.sum() < 200:
            continue
        sub = pp[mk]
        g = lambda c: round(float(100 * (sub.nll_m3.sum() - sub[c].sum()) / sub.nll_m3.sum()), 3)
        # player-bootstrap CI on the human slice (players resampled, 2000 reps, seed 23)
        ci = None
        if tag == "human":
            gpl = sub.groupby("pid").agg(s_ref=("nll_m3", "sum"), s_col=("nll_base", "sum"))
            rng = np.random.default_rng(23)
            idx = rng.integers(0, len(gpl), size=(2000, len(gpl)))
            sr, sc = gpl.s_ref.values, gpl.s_col.values
            boots = 100 * (sr[idx].sum(1) - sc[idx].sum(1)) / sr[idx].sum(1)
            ci = [round(float(x), 2) for x in np.percentile(boots, [2.5, 97.5])]
        key = f"{lo}-{hi}"
        out["main"].setdefault(key, {})[tag] = {
            "n": int(mk.sum()), "n_players": int(sub.pid.nunique()),
            "base": g("nll_base"), "personal": g("nll_personal"),
            "identity": round(float(100 * (sub.nll_generic.sum() - sub.nll_personal.sum())
                                    / sub.nll_generic.sum()), 3),
            **({"base_ci95": ci} if ci else {})}

# ---- elite tranche (hi3k_query + perplayer_hi3k) ----
h3, e3 = [], []
for f in sorted(glob.glob("data/positions/hi3k_query/positions_*.parquet")):
    df = pd.read_parquet(f, columns=["player", "elo_self"])
    h3.append(~df.player.isin(bad).values); e3.append(df.elo_self.values)
h3 = np.concatenate(h3); e3 = np.concatenate(e3)
p3 = pd.read_parquet("data/movehead_cache/perplayer_hi3k.parquet")
if len(p3) == int(h3.sum()):
    h3 = np.ones(len(p3), bool)
elif len(p3) != len(h3):
    raise AssertionError(f"hi3k alignment: {len(p3):,} vs {len(h3):,}")
out["hi3k"] = {}
for tag, mask in (("all", np.ones(len(p3), bool)), ("human", h3)):
    mk = mask & (p3.elo.values >= 3000)
    if mk.sum() < 200:
        continue
    sub = p3[mk]
    g = lambda c: round(float(100 * (sub.nll_m3.sum() - sub[c].sum()) / sub.nll_m3.sum()), 3)
    out["hi3k"][tag] = {"n": int(mk.sum()), "n_players": int(sub.pid.nunique()),
                        "base_hi": g("nll_base_hi"), "base_3k": g("nll_base_3k")}

json.dump(out, open("data/movehead_cache/human_only.json", "w"), indent=1)
print(json.dumps(out, indent=1))
print("HUMAN-ONLY DONE", flush=True)
