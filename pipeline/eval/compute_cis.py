"""Player-stratified bootstrap CIs for every table number, from the per-row
dumps (eval_perplayer.py). Players are the resampling unit (rliable methodology,
Agarwal et al. 2021): each replicate resamples players with replacement and
recomputes the row-weighted band aggregate. Also reports rliable's IQM over
per-player deltas as the robustness aggregate.

  .venv/bin/python eval/compute_cis.py [--reps 2000]

Writes data/movehead_cache/cis.json (consumed by make_results_tables.py).
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
import pandas as pd
from rliable import metrics as rmetrics

MODEL_TAG = os.environ.get("MODEL_TAG", "")

BANDS = {
    "main": [(2500, 2600), (2600, 2700), (2700, 2800), (2800, 2900), (2900, 3000),
             (3000, 4000), (2500, 4000)],
    "lostyle": [(1000, 1250), (1250, 1500), (1500, 1750), (1750, 2000), (2000, 2250),
                (2250, 2500), (1000, 2500)],
    "hi3k": [(3000, 3100), (3100, 4000), (3000, 4000)],
}
DELTAS = {  # (name, better_model_col, reference_col)
    "main": [("base_vs_m3", "nll_base", "nll_m3"), ("personal_vs_m3", "nll_personal", "nll_m3"),
             ("identity", "nll_personal", "nll_generic")],
    "lostyle": [("identity", "nll_personal", "nll_generic")],
    "hi3k": [("base_hi_vs_m3", "nll_base_hi", "nll_m3"), ("base_3k_vs_m3", "nll_base_3k", "nll_m3"),
             ("3k_marginal", "nll_base_3k", "nll_base_hi")],
}


def band_ci(df, col, ref, reps, rng):
    """Row-weighted % NLL improvement of col vs ref + player-bootstrap 95% CI + IQM."""
    g = df.groupby("pid").agg(n=("nll_m3", "size"), s_ref=(ref, "sum"), s_col=(col, "sum"))
    n, s_ref, s_col = g.n.values.astype(np.float64), g.s_ref.values, g.s_col.values
    point = 100 * (s_ref.sum() - s_col.sum()) / s_ref.sum()
    P = len(g)
    idx = rng.integers(0, P, size=(reps, P))
    boots = 100 * (s_ref[idx].sum(1) - s_col[idx].sum(1)) / s_ref[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    per_player = 100 * (s_ref / n - s_col / n) / (s_ref / n)   # per-player mean delta
    iqm = float(rmetrics.aggregate_iqm(per_player.reshape(-1, 1)))
    return {"point": round(float(point), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)],
            "n_players": int(P), "n_rows": int(n.sum()), "iqm_per_player": round(iqm, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(23)   # CI seed — document in RESULTS.md
    out = {}
    for which, bands in BANDS.items():
        try:
            _pq = f"data/movehead_cache/perplayer_{which}{MODEL_TAG}.parquet"
            import os as _os
            if not _os.path.exists(_pq):
                print(f"skip {which}: {_pq} missing"); continue
            df = pd.read_parquet(_pq)
        except FileNotFoundError:
            print(f"skip {which} (no dump)"); continue
        out[which] = {}
        for lo, hi in bands:
            sub = df[(df.elo >= lo) & (df.elo < hi)]
            if len(sub) < 1000:
                continue
            key = f"{lo}-{hi}"
            out[which][key] = {}
            for name, col, ref in DELTAS[which]:
                if col in df.columns:
                    out[which][key][name] = band_ci(sub, col, ref, args.reps, rng)
            print(f"{which} {key}: " + ", ".join(
                f"{k} {v['point']:+.2f}% [{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]"
                for k, v in out[which][key].items()), flush=True)
        import hashlib as _hl, os as _os
    _ex_p = "data/movehead_cache/exclusions.json"
    _prov = {"exclusions": None,
             "bootstrap": {"reps": args.reps, "seed": 23,
                           "sets": [k for k in out if not k.startswith("_")],
                           "note": "single default_rng(23) consumed sequentially over sets/bands/deltas; "
                                   "bit-for-bit idempotent given identical dumps and set list"}}
    if _os.path.exists(_ex_p) and _os.environ.get("INCLUDE_BOTS") != "1":
        _ex = json.load(open(_ex_p))
        _prov["exclusions"] = {"n_pids": len(_ex["bad_pids"]),
            "sha1": _hl.sha1(json.dumps(_ex["bad_pids"]).encode()).hexdigest()[:12]}
    out["_provenance"] = _prov
    json.dump(out, open(f"data/movehead_cache/cis{MODEL_TAG}.json", "w"), indent=1)
    print("CIS DONE")


if __name__ == "__main__":
    main()
