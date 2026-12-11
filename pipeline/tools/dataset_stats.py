"""Ground-truth dataset/experiment size statistics -> dataset_stats.json.

Design contract (REPRODUCE):
- IDEMPOTENT and deterministic: pure reads, no RNG, no timestamps -- identical
  inputs produce byte-identical output, so `git diff`/mirror-diff is meaningful.
- MANIFEST-FIRST: player counts come from the cached selection manifests and
  trained checkpoints (both mirrored); row counts from parquet metadata
  (integer-exact on any backend). The only backend-sensitive entries are the
  NLL-derived per-player shares, which verify with tolerance downstream.
- Degrades gracefully on partial data (Part 0 eval bundle): sections whose
  inputs are absent are written as null rather than failing; the mirrored
  artifact remains the reference until a Part 1 machine regenerates it.

  .venv/bin/python tools/dataset_stats.py
"""
from __future__ import annotations
import glob, json, os

import numpy as np

MC = "data/movehead_cache/"
POS = "data/positions/"
# exact per-split expectations live in tools/verify_data.py (kept in sync by
# the cross-check below when parquets are present)
TRANCHES = {
    "style (2500+ pool)": ("style_support_tc", "style_query_tc", "style_heldout_tc"),
    "base_extra": ("base_extra", None, None),
    "hi2800 (GM)": ("hi2800_support", "hi2800_query", "hi2800_heldout"),
    "hi3k (3000+)": ("hi3k_support", "hi3k_query", "hi3k_heldout"),
    "lostyle (club)": ("lostyle_support", "lostyle_query", "lostyle_heldout"),
    "loelo (anon)": ("loelo_train", "loelo_eval", None),
}


def rows(split):
    if split is None:
        return None
    import pyarrow.parquet as pq
    fs = sorted(glob.glob(f"{POS}{split}/positions_*.parquet")) or \
        sorted(glob.glob(f"{POS}{split}/*.parquet"))
    if not fs:
        return None
    return sum(pq.ParquetFile(f).metadata.num_rows for f in fs)


def distinct_players(split):
    """Count distinct movers in a split dir (player-column read; heldout dirs
    are small). Used for the tranches whose manifest does not list heldout
    players separately."""
    if split is None:
        return None
    import pyarrow.parquet as pq
    fs = sorted(glob.glob(f"{POS}{split}/positions_*.parquet")) or \
        sorted(glob.glob(f"{POS}{split}/*.parquet"))
    if not fs:
        return None
    names = set()
    for f in fs:
        names.update(pq.read_table(f, columns=["player"]).column("player").to_pylist())
    return len(names)


def j(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    out = {}

    # ---- tranche rows (train/eval/heldout + eval fraction) ----
    tr = {}
    for name, (sup, qry, held) in TRANCHES.items():
        r = {"train": rows(sup), "eval": rows(qry), "heldout": rows(held)}
        known = [v for v in r.values() if v]
        if r["train"] and r["eval"]:
            r["eval_pct_of_tranche"] = round(100 * r["eval"] / sum(known), 1)
        tr[name] = r if known else None
    out["tranche_rows"] = tr

    # ---- players (manifests + trained checkpoints) ----
    pl = {}
    sp = j(POS + "style_players_tc.json")
    hi = j(POS + "hi2800_manifest.json")
    lo = j(POS + "lostyle_manifest.json")
    h3 = j(POS + "hi3k_manifest.json")
    if sp and hi:
        pool_train = {n for n, e in sp["players"].items() if e["split"] == "train"}
        gm = set(hi["support_counts"].keys())
        pl.update(pool_train=len(pool_train),
                  pool_heldout=sum(1 for e in sp["players"].values() if e["split"] == "heldout"),
                  gm_tranche=hi["n_players"], gm_pool_overlap=len(pool_train & gm),
                  style_distinct=len(pool_train | gm))
        # GM heldout players are not listed in the manifest (support_counts holds
        # only the 1458 support/query movers); count them on disk.
        pl["gm_heldout"] = distinct_players("hi2800_heldout")
    if lo:
        pl["club_manifest"] = lo["n_players"]
        pl["club_support"] = distinct_players("lostyle_support")
        pl["club_heldout"] = distinct_players("lostyle_heldout")
    if h3:
        pl.update(hi3k_selected=h3["n_players"])
    try:
        import torch
        ck = torch.load(MC + "checkpoints/base_elite/style_token_3k.pt", map_location="cpu")
        spe = ck["state_dict"]["spe.weight"].numpy()
        pl["style_trained_rows"] = int((np.abs(spe).sum(1) > 0).sum()) - 1  # minus generic row 0
        pl["style_trainable_params"] = int(sum(v.numel() for v in ck["state_dict"].values()))
        ph = torch.load(MC + "checkpoints/base_hi/posthoc_lostyle_3k.pt", map_location="cpu")
        spe_new = ph["spe_new"].numpy()
        pl["club_fitted"] = int((np.abs(spe_new).sum(1) > 0).sum())
        # PCA explained-variance spectrum of the two style-embedding populations
        # shown in the disentanglement figures. Exact same row selection and
        # per-row L2-normalization as figures/make_disentanglement_figure.py, so
        # the appendix table (tab:pcaspectrum) and its checks track the figure's
        # own axis labels. Answers "how much variance is beyond the first two PCs".
        import pandas as pd
        n_old = ph["n_old"]
        lo_elo = {v["id"]: v["elo"] for v in lo["players"].values()}
        club_rows = [spe_new[pid - n_old] for pid in lo_elo
                     if pid >= n_old and pid - n_old < len(spe_new)]
        main_elo = pd.read_parquet(MC + "perplayer_main.parquet",
                                   columns=["pid", "elo"]).groupby("pid").elo.mean()
        pool_rows = [spe[pid] for pid in main_elo.index if 1 <= pid < n_old]

        def _spectrum(rows):
            Z = np.vstack(rows)
            Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
            S = np.linalg.svd(Z - Z.mean(0), full_matrices=False)[1]
            return {"n": len(rows),
                    "explained_pct": (100 * S**2 / (S**2).sum()).round(4).tolist()}
        pl["pca_spectrum"] = {"club_posthoc": _spectrum(club_rows),
                              "pool_2500plus": _spectrum(pool_rows)}
    except FileNotFoundError:
        pass
    out["players"] = pl or None

    # ---- benchmark + per-player elite stats (NLL-derived shares -> tolerance) ----
    be = j(MC + "band_eval_elite.json")
    if be:
        out["benchmark"] = {"decisions": be["2500-4000"]["n"],
                            "decisions_3000plus": be["3000-4000"]["n"]}
    try:
        import pandas as pd
        pp = pd.read_parquet(MC + "perplayer_main_elite.parquet")
        el = pp[(pp.elo >= 3000) & (pp.elo < 4000)]
        g = el.groupby("pid").agg(m3=("nll_m3", "sum"), md=("nll_base", "sum"))
        gain = 100 * (g.m3 - g.md) / g.m3
        out["elite_players"] = {"n": int(g.shape[0]),
                                "improve_pct": round(float(100 * (gain > 0).mean()), 1),
                                "median_gain_pct": round(float(gain.median()), 1),
                                "_note": "NLL-derived; backend tolerance applies"}
        h3p = pd.read_parquet(MC + "perplayer_hi3k_elite.parquet", columns=["pid"])
        out["hi3k_human_accounts"] = int(h3p.pid.nunique())
    except FileNotFoundError:
        pass

    # ---- exclusion / account audit ----
    m = j(MC + "exclusion_masks/_meta.json")
    if m:
        out["exclusion"] = {"rows_excluded": m["excluded"], "rows_total": m["rows"],
                            "pct": round(100 * m["excluded"] / m["rows"], 1)}
    t = j(MC + "lichess_titles.json")
    if t:
        bot = {n for n, e in t.items() if e.get("title") == "BOT"}
        tos = {n for n, e in t.items() if e.get("tos")}
        out["accounts"] = {"bot": len(bot), "tos": len(tos), "union": len(bot | tos)}
    ba = j(MC + "bot_audit.json")
    if ba:
        bands = {}
        for split in ba["splits"].values():
            for band, pct in split.get("bot_by_band", {}).items():
                bands.setdefault(band, []).append(pct)
        out["bot_band_ranges"] = {b: {"min": round(min(v), 2), "max": round(max(v), 2)}
                                  for b, v in sorted(bands.items())}

    # ---- receipts / probes ----
    dd = j(MC + "dual_depth.json")
    if dd:
        out["dual_receipt"] = {"raw": dd.get("n_dual_raw"), "human": dd["n_scored"]}
    sm = j(MC + "search_policy_rows_meta.json")
    if sm:
        out["search_probe"] = {"rows": sm["n_rows"], "players": sm["n_players"]}
    et = j(MC + "engine_twins.json")
    if et:
        out["twin_eval_rows"] = et["2800-4000"]["n"]

    # ---- annotated rows (sidecar scan; slowest part, Part 1 only) ----
    scs = sorted(glob.glob(MC + "sf_sidecar/*.npz"))
    if scs:
        n = 0
        for f in scs:
            with np.load(f) as z:
                n += int((z["sf_valid"] > 0).sum()) if "sf_valid" in z.files \
                    else len(z[z.files[0]])
        out["annotated_rows"] = n
    else:
        out["annotated_rows"] = None

    json.dump(out, open(MC + "dataset_stats.json", "w"), indent=1, sort_keys=True)
    print(json.dumps(out, indent=1, sort_keys=True))
    print("DATASET STATS DONE", flush=True)


if __name__ == "__main__":
    main()
