"""Chronology check on the earlier 3000+ window (hi3k_query): gain over Maia-3 for players whose
later games entered base training ("seen_in_base") vs players never trained on ("unseen").

Player ids chain style -> hi2800 -> hi3k (process_hi2800.py / process_hi3k.py), so a hi3k_query
player was seen in base training iff 0 < pid <= hi2800_manifest.json max_pid. Gain =
100 * (sum NLL_Maia3 - sum NLL_model) / sum NLL_Maia3 over the split's rows; CI = 95% player
bootstrap (2,000 reps, seed 23). Rows: every row of the run's hi3k_query eval dump (the dump is
already restricted to strict-clean rows).

Feeds: supplement "Chronology" paragraph and response-letter numbers (numbers.json
`analysis.chrono_split`, read by camera/make_numbers.py sec_analysis_json).

  ../env/venv/bin/python rebuttal/chrono_split.py ../runs/e1w_W_s{0,1,2}/eval_base_3k_hi3k_query_sf_sidecar_v8.npz \
      ../runs/e1w_N_s{0,1,2}/eval_base_3k_hi3k_query_sf_sidecar_v8.npz > chrono_split.json   (cluster, from code/)
"""
from __future__ import annotations

import json, sys

import numpy as np

H = json.load(open("data/positions/hi2800_manifest.json"))["max_pid"]


def boot(pid, a, b, reps=2000, seed=23):
    u, inv = np.unique(pid, return_inverse=True)
    sa, sb = np.bincount(inv, a), np.bincount(inv, b)
    rng = np.random.default_rng(seed)
    g = []
    for _ in range(reps):
        k = rng.integers(0, len(u), len(u))
        A, B = sa[k].sum(), sb[k].sum()
        g.append(100 * (A - B) / A)
    return [round(float(np.percentile(g, 2.5)), 2), round(float(np.percentile(g, 97.5)), 2)]


out = {}
for path in sys.argv[1:]:
    z = np.load(path, allow_pickle=True)
    pid, n3, nb, t3, tb = z["pid"], z["nll3"].astype(np.float64), z["nllb"].astype(np.float64), z["t13"], z["t1b"]
    seen = (pid > 0) & (pid <= H)
    res = {}
    for name, m in (("seen_in_base", seen), ("unseen", ~seen), ("all", np.ones_like(seen))):
        res[name] = {"players": int(len(np.unique(pid[m]))), "rows": int(m.sum()),
                     "gain_pct": round(float(100 * (n3[m].sum() - nb[m].sum()) / n3[m].sum()), 2),
                     "ci": boot(pid[m], n3[m], nb[m]),
                     "top1_m3": round(100 * float(t3[m].mean()), 2), "top1": round(100 * float(tb[m].mean()), 2)}
    out[path] = res
print(json.dumps(out, indent=1))
