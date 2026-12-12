"""Famous-players appendix: aggregates for Matilda on the Maia-3 79M prior (famous/fm79_score.py logs
fm79_W_s{0,1,2}), with the same conventions as famous/fm_summarize.py (whose functions it uses):
relative NLL gain over Maia-3 23M on identical decisions (the 23M Matilda logs give the reference rows
and Maia-3 23M's NLL), per-row NLL averaged over seeds 0-2, 95% game-bootstrap CIs (2,000 draws,
seed 23), cells under 300 decisions report n only; top-1 accuracy. Per player x game type and pooled
over players, for fast and classical games. Also pooled Maia-3 79M and 23M Matilda on the same rows,
and a consistency check that the 23M Matilda cells reproduce fm_summary.json.

Output: $RUN_ROOT/famous/fm79_summary.json (aggregates only) -> pipeline/data/camera/analysis/famous_m79.json
  ../env/venv/bin/python famous/fm79_summarize.py      (from code/ on the cluster)
"""
from __future__ import annotations

import glob, json, sys
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, "famous")
from fm_summarize import CODE, KEY, LOG, R, gain, load_run, nll79  # noqa: E402

DIRS = ["fm_fast_0", "fm_classical_0"]


def seeds(prefix, dirs):
    S = [load_run(f"{prefix}_s{s}", dirs) for s in range(3)]
    assert all(s is not None for s in S), f"{prefix}: missing seed logs"
    for s in S[1:]:
        assert (s[KEY].values == S[0][KEY].values).all(), f"{prefix}: seeds not row-aligned"
    return S


def main():
    pos = pd.concat([pd.read_parquet(p, columns=["champion", "game_key", "ply", "gtype"])
                     for d in DIRS for p in glob.glob(str(CODE / f"data/positions/{d}/positions_*.parquet"))])
    pos = pos.rename(columns={"champion": "player"})
    W = seeds("fm_W", DIRS)
    D = W[0][KEY + ["nll_prior", "prior_top1"]].copy()
    D["nll_matilda"] = np.mean([w["nll_model"].values for w in W], 0)
    D["top1_matilda"] = np.mean([w["model_top1"].values for w in W], 0)
    M = seeds("fm79_W", [f"m79_{d}" for d in DIRS])
    E = M[0][KEY + ["nll_prior", "prior_top1"]].rename(columns={"nll_prior": "nll_79_cache", "prior_top1": "top1_79_cache"})
    E["nll_matilda79"] = np.mean([m["nll_model"].values for m in M], 0)
    E["top1_matilda79"] = np.mean([m["model_top1"].values for m in M], 0)
    n0 = len(D)
    D = D.merge(E, on=KEY, how="inner", validate="one_to_one")
    assert len(D) == n0 == len(E), f"decision sets differ: 23M {n0}, 79M {len(E)}, both {len(D)}"
    D = D.merge(nll79(DIRS), on=KEY, how="left", validate="one_to_one")
    # the 79M Matilda log's prior NLL is Maia-3 79M's own full-softmax NLL: must equal fm_summarize's nll_79
    gap = float(np.abs(D.nll_79_cache - D.nll_79).max())
    assert gap < 2e-3, f"79M prior NLL mismatch {gap}"
    D = D.merge(pos, on=KEY, how="left", validate="one_to_one")
    assert D.gtype.notna().all()
    ref = json.load(open(R / "famous" / "fm_summary.json"))
    out, check = {}, []
    for (pl, gt), x in D.groupby(["player", "gtype"]):
        cell = {"n": int(len(x)), "games": int(x.game_key.nunique()),
                "matilda79": gain(x, "nll_prior", "nll_matilda79"),
                "top1_matilda79": round(100 * float(x.top1_matilda79.mean()), 1)}
        out.setdefault(pl, {})[gt] = cell
        a, b = gain(x, "nll_prior", "nll_matilda"), ref.get(pl, {}).get(gt, {}).get("matilda")
        check.append(a == b)
    pooled = {}
    for gt, x in D.groupby("gtype"):
        pooled[gt] = {"n": int(len(x)), "games": int(x.game_key.nunique()),
                      "matilda79": gain(x, "nll_prior", "nll_matilda79"),
                      "matilda": gain(x, "nll_prior", "nll_matilda"),
                      "m3_79m": gain(x, "nll_prior", "nll_79"),
                      "matilda79_vs_m3_79m": gain(x, "nll_79", "nll_matilda79"),
                      "top1_m3_23m": round(100 * float(x.prior_top1.mean()), 1),
                      "top1_m3_79m": round(100 * float(x.top1_79.mean()), 1),
                      "top1_matilda": round(100 * float(x.top1_matilda.mean()), 1),
                      "top1_matilda79": round(100 * float(x.top1_matilda79.mean()), 1)}
        check.append(pooled[gt]["matilda"] == ref["_pooled"][gt]["matilda"])
    out["_pooled"] = pooled
    out["_check_23m_cells_match_fm_summary"] = bool(all(check))
    for f, k in (("fm79_overlap.json", "_engine_overlap"), ("fm79_join.json", "_engine_join")):
        p = R / "famous" / f
        if p.exists():
            out[k] = json.load(open(p))
    json.dump(out, open(R / "famous" / "fm79_summary.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
