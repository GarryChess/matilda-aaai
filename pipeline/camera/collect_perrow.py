"""Collect every model's per-row eval dump into one slim parquet per model, keyed by
(split, shard, row) -- the row key of camera/benchmark/rows.parquet. Runs on the cluster
next to the runs/ directory; only the slim parquets travel.

Each parquet: split, shard (npz basename), row, nll, top1 (if the dump has it), lpe (log-prob
of the engine's top move, if dumped), plus maia3 reference columns nll_m3 / top1_m3 for the
dumps that carry them. Splits whose cached Maia-3 inputs were off for a run are never
collected for it (hi3k_query from runs that predate the _m3fix re-featurization).

  python camera/collect_perrow.py RUNS_DIR OUT_DIR
Writes OUT_DIR/<model>.parquet and OUT_DIR/models.json (sources, row counts, sha1 of inputs).
"""
import glob, hashlib, json, os, re, sys

import numpy as np, pandas as pd

RUNS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
MAIN = ("style_query", "hi2800_query")
V8 = MAIN + ("hi3k_query",)  # runs with HI3K_SUFFIX=_m3fix: corrected hi3k prior

# model name -> (glob relative to RUNS with {split}, splits, column map)
#   column map: our name -> dump key
STD = {"nll": "nllb", "top1": "t1b", "nll_m3": "nll3", "top1_m3": "t13"}
STD_E = {**STD, "lpe": "lpeb", "lpe_m3": "lpe3"}
R = {}
for s in range(3):
    # final model (E1': warm-start from the engine-free parent, strict-clean data, v8 features)
    R[f"matilda_s{s}"] = (f"e1w_W_s{s}/eval_base_3k_{{split}}_sf_sidecar_v8.npz", V8, STD_E)
    R[f"matilda_basestage_s{s}"] = (f"e1w_W_s{s}/eval_base_hi_{{split}}_sf_sidecar_v8.npz", V8, STD_E)
    R[f"matilda_lc0zs_s{s}"] = (f"e1w_W_s{s}/eval_base_3k_{{split}}_sf_sidecar_lc0.npz", ("style_query",), STD)
    R[f"noengine_s{s}"] = (f"e1w_N_s{s}/eval_base_3k_{{split}}_sf_sidecar_v8.npz", V8, STD_E)
    R[f"noengine_basestage_s{s}"] = (f"e1w_N_s{s}/eval_base_hi_{{split}}_sf_sidecar_v8.npz", V8, STD_E)
    # attention vs MLP on the identical earlier recipe (E1, July engine features)
    R[f"e1attn_s{s}"] = (f"e1_W_s{s}/eval_base_3k_{{split}}_sf_sidecar.npz", MAIN, STD)
    R[f"e1mlp_s{s}"] = (f"e3_mlp_s{s}/eval_base_3k_{{split}}_sf_sidecar.npz", MAIN, STD)
    # Table 4 engine pairs (2800+ rows of style_query), and the 2500-2800 pair (wave-7 rows)
    for t in "ABC":
        R[f"twin{t}_s{s}"] = (f"twin_{t}_s{s}/eval_twin_{{split}}_sf_sidecar.npz", ("style_query2800", "hi2800_query"), STD)
    for t in "BC":
        R[f"twin{t}_lc0feat_s{s}"] = (f"twin_{t}_s{s}/eval_twin_{{split}}_sf_sidecar_lc0.npz", ("style_query2800",), STD)
    for t in "AB":
        R[f"e6twin{t}_s{s}"] = (f"e6p_{t}_s{s}/eval_twin_{{split}}_sf_sidecar_v7.npz", ("style_query2500",), STD)
    # personalization (camera: style token on the final model)
    R[f"style_s{s}"] = (f"cam_style_s{s}/eval_style_{{split}}_sf_sidecar_v8.npz", MAIN,
                        {"nll": "nllb", "top1": "t1b", "nll_generic": "nllg", "top1_generic": "t1g",
                         "nll_personal": "nllp", "top1_personal": "t1p", "nll_m3": "nll3", "top1_m3": "t13"})
    # 1000-2500 preservation (no engine features by design)
    R[f"matilda_loelo_s{s}"] = (f"e9w_W_s{s}/eval_e1wW_{{split}}_sf_sidecar.npz", ("loelo_eval",), STD)
# post-hoc club vectors (1000-2500, lostyle) and k-shot on fully held-out players; dumps carry
# their own rating / player / time control (lostyle_heldout is not in rows.parquet)
PH = {"nll": "nllp", "top1": "t1p", "nll_generic": "nllg", "top1_generic": "t1g", "nll_matilda": "nllb",
      "nll_m3": "nll3", "top1_m3": "t13", "pid": "pid", "elo": "elo", "tc_base": "tcb", "tc_inc": "tci"}
for s in range(3):
    R[f"ph_full_s{s}"] = (f"cam_ph_full_s{s}/eval_posthoc.npz", ("lostyle_query",), PH)
    for k in (10, 50, 100, 500):
        R[f"ph_k{k}_s{s}"] = (f"cam_ph_k{k}_s{s}/eval_posthoc.npz", ("lostyle_heldout",), PH)
        R[f"ph_proto_k{k}_s{s}"] = (f"cam_ph_proto_k{k}_s{s}/eval_posthoc.npz", ("lostyle_heldout",), PH)
    R[f"ph_proto_k0_s{s}"] = (f"cam_ph_proto_k10_s{s}/eval_posthoc_init.npz", ("lostyle_heldout",), PH)
# Maia-3 79M prior (item 3 of the camera-ready audit; rebuttal/m79/): nll_m3 = the 79M prior
for s in range(3):
    R[f"m79_s{s}"] = (f"m79_W_s{s}/eval_base_3k_{{split}}_sf_sidecar_m79.npz", V8, STD_E)
    R[f"m79_noengine_s{s}"] = (f"m79_N_s{s}/eval_base_3k_{{split}}_sf_sidecar_m79.npz", V8, STD_E)
R["parent"] = ("e0e_parent/eval_parent_{split}_sf_sidecar.npz", MAIN, STD)
R["submitted"] = ("e0e_matilda/eval_matilda_{split}_sf_sidecar.npz", MAIN, STD)
R["submitted_loelo"] = ("e9_matilda/eval_matilda_{split}_sf_sidecar.npz", ("loelo_eval",), STD)
R["maia3ft"] = ("maia_ft_s0/eval_ft_{split}.npz", V8,
                {"nll": "nll_ft", "top1": "top1_ft", "nll_m3": "nll3r", "top1_m3": "t13r"})
BASELINES = ("temp", "temp_band", "temp_ctx", "temp_top1", "engine_only", "pikl", "cond_logit", "engine_bet")
for b in BASELINES:
    R[f"bl_{b}"] = ("e3b_v8/base_{split}_sf_sidecar_v8.npz", V8, {"nll": b, "nll_m3": "m3"})
# Lc0 node-budget frontier: SF-trained (B) and Lc0-trained (C) engine pairs, zero-shot budgets
for s in range(3):
    for t in "BC":
        for nb in ("n100", "n800", "n3200"):
            R[f"lc0f{t}_{nb}_s{s}"] = (f"lc0f_{t}_s{s}/eval_lc0f_{{split}}_sf_sidecar_lc0_{nb}.npz", ("style_query",), STD)
        for nb in ("n100", "n800", "n3200", "n12800"):
            R[f"lc0f3k{t}_{nb}_s{s}"] = (f"lc0f3k_{t}_s{s}/eval_lc0f_{{split}}_sf_sidecar_lc0_3k_{nb}.npz", ("style_query",), STD)


def sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


ONLY = os.environ.get("ONLY")  # regex: refresh only these models; models.json is merged
meta = json.load(open(f"{OUT}/models.json")) if ONLY and os.path.exists(f"{OUT}/models.json") else {}
for name, (pat, splits, cols) in sorted(R.items()):
    if ONLY and not re.fullmatch(ONLY, name):
        continue
    parts, src = [], {}
    for sp in splits:
        f = os.path.join(RUNS, pat.format(split=sp))
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        base_split = sp.replace("2800", "").replace("2500", "") if sp.startswith("style_query") else sp
        d = {"split": base_split,
             "shard": np.asarray(z["shard_files"])[z["shard"]],
             "row": z["row"].astype(np.int32)}
        for ours, key in cols.items():
            if key in z.files:
                a = z[key]
                d[ours] = a.astype(bool) if a.dtype == bool else a.astype(np.float32)
        parts.append(pd.DataFrame(d)); src[sp] = {"file": pat.format(split=sp), "sha1": sha1(f), "rows": int(len(d["row"]))}
    if not parts:
        print(f"skip {name}: no dumps yet", flush=True)
        continue
    df = pd.concat(parts, ignore_index=True)
    assert not df.duplicated(["split", "shard", "row"]).any(), name
    df["split"] = df["split"].astype("category"); df["shard"] = df["shard"].astype("category")
    df.to_parquet(f"{OUT}/{name}.parquet", index=False)
    meta[name] = {"sources": src, "rows": int(len(df)), "columns": [c for c in df.columns]}
    print(f"{name}: {len(df):,} rows from {sorted(src)}", flush=True)

# Allie (policy on matched full games; adaptive search on a stratified sample): split/shard_file/row
for name, f, cols in (("allie_policy", "allie/allie_rows.parquet", {"nll": "allie_nll", "top1": "allie_top1", "nll_m3": "maia_nll", "top1_m3": "maia_top1"}),
                      ("allie_search", "allie_search/search_rows.parquet", {"nll": "search_nll", "top1": "search_top1", "nll_policy": "allie_nll", "top1_policy": "allie_top1", "nll_m3": "maia_nll", "top1_m3": "maia_top1"})):
    p = os.path.join(RUNS, f)
    if os.path.exists(p) and not ONLY:
        a = pd.read_parquet(p)
        df = pd.DataFrame({"split": a["split"].astype("category"), "shard": a["shard_file"].astype("category"),
                           "row": a["row"].astype(np.int32), **{k: a[v] for k, v in cols.items() if v in a}})
        df.to_parquet(f"{OUT}/{name}.parquet", index=False)
        meta[name] = {"sources": {"file": f, "sha1": sha1(p)}, "rows": int(len(df)), "columns": list(df.columns)}
        print(f"{name}: {len(df):,} rows", flush=True)

json.dump(meta, open(f"{OUT}/models.json", "w"), indent=1)
print(f"wrote {len(meta)} models to {OUT}", flush=True)
