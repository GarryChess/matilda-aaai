"""Famous-players appendix: aggregate results per champion from the private per-decision logs
(computed on the cluster; only this JSON leaves the cluster -> pipeline/data/camera/analysis/famous.json,
read by camera/make_numbers.py sec_famous).

Per champion x game type (fast = blitz/rapid/online, classical; simul/blindfold counted only), on
identical decisions, gains are relative NLL improvements over Maia-3 23M:
  gain = 100 * (sum NLL_Maia3-23M - sum NLL_model) / sum NLL_Maia3-23M,
with 95% game-level bootstrap CIs (games resampled with replacement, 2,000 reps, seed 23), and
top-1 accuracy. Models: Maia-3 79M (its own full-softmax NLL from the 79M features), Allie (rows
within its 128-token context; compared with Maia-3 23M on those same rows), Matilda (per-row NLL
averaged over seeds 0-2, then one gain), Matilda's no-engine model, and -- when their logs exist --
Matilda + personal style vector and the depth-aware model. Cells with fewer than MIN decisions
report n only. Sensitivity: Matilda vs Maia-3 23M with both ratings shifted -200 / +200 (the fixed
25% game subset, compared with offset 0 on the same games).

  ../env/venv/bin/python famous/fm_summarize.py      (from code/ on the cluster)
"""
from __future__ import annotations

import glob, json, os
from pathlib import Path

import numpy as np, pandas as pd

R = Path(os.environ["RUN_ROOT"])
LOG, CODE = R / "famous" / "log", R / "code"
MIN, REPS, SEED = 300, 2000, 23
KEY = ["player", "game_key", "ply"]


def boot(games, a, b):
    codes, uniq = pd.factorize(games)
    rng = np.random.default_rng(SEED)
    W = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=REPS)
    A, B = np.bincount(codes, weights=a), np.bincount(codes, weights=b)
    g = 100 * (W @ A - W @ B) / (W @ A)
    return [round(float(np.percentile(g, 2.5)), 2), round(float(np.percentile(g, 97.5)), 2)]


def gain(x, ref, col):
    if len(x) < MIN:
        return {"n": int(len(x)), "games": int(x.game_key.nunique())}
    a, b = x[ref].values.astype(float), x[col].values.astype(float)
    return {"n": int(len(x)), "games": int(x.game_key.nunique()), "gain": round(float(100 * (a.sum() - b.sum()) / a.sum()), 2),
            "ci": boot(x.game_key.values, a, b)}


def load_run(run, dirs):
    fs = [f for d in dirs for f in sorted((LOG / run / d).glob("part_*.parquet"))]
    if not fs:
        return None
    return pd.concat([pd.read_parquet(f, columns=KEY + ["dir", "nll_prior", "nll_model", "prior_top1", "model_top1"]) for f in fs])


def nll79(dirs):
    out = []
    for d in dirs:
        for f in sorted(glob.glob(str(CODE / f"data/movehead_cache/m79_{d}/*.npz"))):
            z = np.load(f)
            stem = f.split("__")[-1].replace(".npz", "")
            meta = pd.read_parquet(CODE / f"data/positions/{d}/{stem}.parquet", columns=["champion", "game_key", "ply"])
            t = z["target"]; ok = t >= 0
            lg = z["maia_logits"].astype(np.float32); lm = z["legal_mask"].astype(bool)
            lg = np.where(lm, lg, -1e9); lg = lg - lg.max(1, keepdims=True)
            lse = np.log(np.exp(lg).sum(1))
            nll = lse - lg[np.arange(len(t)), np.maximum(t, 0)]
            top = lg.argmax(1) == t
            m = meta.rename(columns={"champion": "player"})
            m["nll_79"], m["top1_79"] = nll, top
            out.append(m[ok])
    return pd.concat(out) if out else None


def main():
    pos = pd.concat([pd.read_parquet(p, columns=["champion", "game_key", "ply", "gtype", "half", "sens", "elo_recorded_self"])
                     .assign(dir=Path(p).parent.name) for p in glob.glob(str(CODE / "data/positions/fm_*_0/positions_*.parquet"))])
    pos = pos.rename(columns={"champion": "player"})
    base_dirs = ["fm_fast_0", "fm_classical_0"]
    W = [load_run(f"fm_W_s{s}", base_dirs) for s in range(3)]
    Nn = [load_run(f"fm_N_s{s}", base_dirs) for s in range(3)]
    W = [w for w in W if w is not None]; Nn = [n for n in Nn if n is not None]
    D = W[0][KEY + ["dir", "nll_prior", "prior_top1"]].copy()
    D["nll_matilda"] = np.mean([w["nll_model"].values for w in W], 0)
    D["top1_matilda"] = np.mean([w["model_top1"].values for w in W], 0)
    if Nn:
        D["nll_noengine"] = np.mean([n["nll_model"].values for n in Nn], 0)
        D["top1_noengine"] = np.mean([n["model_top1"].values for n in Nn], 0)
    m79 = nll79(base_dirs)
    if m79 is not None:
        D = D.merge(m79, on=KEY, how="left")
    ap = LOG / "allie" / "allie.parquet"
    if ap.exists():
        D = D.merge(pd.read_parquet(ap, columns=KEY + ["allie_nll", "allie_top1"]), on=KEY, how="left")
    for extra, cols in (("fm_style", ["nll_style", "nll_generic"]), ("fm_depth", ["nll_depth21_style", "nll_depth21_generic", "nll_depth14_style"])):
        p = LOG / extra / "summary_rows.parquet"
        if p.exists():
            D = D.merge(pd.read_parquet(p, columns=KEY + cols), on=KEY, how="left")
    D = D.merge(pos.drop(columns=["dir"]), on=KEY, how="left")
    out = {"models": [c for c in ("nll_79", "allie_nll", "nll_matilda", "nll_noengine", "nll_style", "nll_depth21_style") if c in D]}
    for (pl, gt), x in D.groupby(["player", "gtype"]):
        cell = {"n": int(len(x)), "games": int(x.game_key.nunique()), "top1_m3_23m": round(100 * float(x.prior_top1.mean()), 1),
                "elo_recorded_share": round(float(x.elo_recorded_self.mean()), 3)}
        for col, name in (("nll_79", "m3_79m"), ("nll_matilda", "matilda"), ("nll_noengine", "noengine"),
                          ("nll_style", "matilda_style"), ("nll_generic", "matilda_generic_late"),
                          ("nll_depth21_style", "matilda_depth21_style"), ("nll_depth21_generic", "depth21_generic"),
                          ("nll_depth14_style", "depth14_style")):
            if col in x and x[col].notna().any():
                y = x[x[col].notna()]
                cell[name] = gain(y, "nll_prior", col)
        if "nll_style" in x and x.nll_style.notna().any():
            y = x[x.nll_style.notna()]
            cell["identity_late"] = gain(y, "nll_generic", "nll_style")
            cell["matilda_late"] = gain(y, "nll_prior", "nll_matilda")
        if "nll_depth21_style" in x and x.nll_depth21_style.notna().any():
            y = x[x.nll_depth21_style.notna()]  # same later-half rows: what depth 21 adds over the style model
            cell["d21_rows_style"] = gain(y, "nll_prior", "nll_style")
            cell["d21_over_d14_style"] = gain(y, "nll_depth14_style", "nll_depth21_style")
        if "allie_nll" in x and x.allie_nll.notna().any():
            y = x[x.allie_nll.notna()]
            cell["allie"] = gain(y, "nll_prior", "allie_nll")
            cell["allie_rows_share"] = round(float(len(y) / len(x)), 3)
        for tcol, name in (("top1_matilda", "top1_matilda"), ("top1_79", "top1_m3_79m"), ("allie_top1", "top1_allie")):
            if tcol in x and x[tcol].notna().any():
                cell[name] = round(100 * float(x[tcol].dropna().mean()), 1)
        out.setdefault(pl, {})[gt] = cell
    # pooled over champions
    for gt, x in D.groupby("gtype"):
        out.setdefault("_pooled", {})[gt] = {"matilda": gain(x, "nll_prior", "nll_matilda"), "n": int(len(x)),
                                             "games": int(x.game_key.nunique())}
    # rating sensitivity: offsets on the fixed game subset
    sens = {}
    for gt in ("fast", "classical"):
        base = D[(D.gtype == gt) & D.sens.astype(bool)]
        for tag in ("m200", "p200"):
            S = [load_run(f"fm_W_s{s}", [f"fm_{gt}_{tag}"]) for s in range(3)]
            S = [s for s in S if s is not None]
            if not S:
                continue
            y = S[0][KEY + ["nll_prior"]].copy(); y["nll_matilda"] = np.mean([s["nll_model"].values for s in S], 0)
            sens.setdefault(gt, {})[tag] = gain(y, "nll_prior", "nll_matilda")
        sens.setdefault(gt, {})["0_same_games"] = gain(base, "nll_prior", "nll_matilda")
    out["_sensitivity"] = sens
    counts = {}
    for d in ("simul_0", "blindfold_0"):
        fs = glob.glob(str(CODE / f"data/positions/fm_{d}/positions_*.parquet"))
        if fs:
            c = pd.concat([pd.read_parquet(f, columns=["champion", "game_key"]) for f in fs])
            counts[d.split("_")[0]] = {k: {"decisions": int(len(v)), "games": int(v.game_key.nunique())} for k, v in c.groupby("champion")}
    out["_excluded_logged_only"] = counts
    out["_clean"] = json.load(open(R / "famous" / "fm_clean_summary.json"))
    out["_conversion_standard"] = json.load(open(R / "famous" / "fm_conversion_standard.json"))
    json.dump(out, open(R / "famous" / "fm_summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("_clean")}, indent=1)[:6000])


if __name__ == "__main__":
    main()
