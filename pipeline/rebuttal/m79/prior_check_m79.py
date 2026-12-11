"""Sanity check of the Maia-3 79M prior (item 3 of the camera-ready audit, step 1): top-1
accuracy and NLL of Maia-3 79M vs 23M on the same strict-clean evaluation rows, by Elo band,
blitz and all time controls. 79M should match or beat 23M slightly everywhere (the appendix's
baseline-validation table shows the same ordering); a reversal would flag a featurization bug.

Inputs : data/movehead_cache/<split>_m79/*.npz and the 23M caches (<split>, hi3k: _m3fix),
         exclusion_masks_v2
Output : stdout JSON (the pipeline driver saves it as ../m79_prior_check.txt)
  python rebuttal/m79/prior_check_m79.py
"""
import glob, json, os
from pathlib import Path

import numpy as np

SFX23 = {"hi3k_query": "_m3fix"}
BANDS = [(2500, 2800), (2800, 3000), (3000, 4000), (2800, 4000)]
acc = {}
for split in ("style_query", "hi2800_query", "hi3k_query"):
    for f in sorted(glob.glob(f"data/movehead_cache/{split}_m79/*.npz")):
        base = Path(f).name; z = np.load(f); w = np.load(f"data/movehead_cache/{split}{SFX23.get(split, '')}/{base}")
        keep = (z["target"] >= 0) & (w["target"] == z["target"])
        mf = f"data/movehead_cache/exclusion_masks_v2/{base[:-4]}.npy"
        if os.path.exists(mf):
            keep &= np.load(mf)
        if not keep.any():
            continue
        blitz = (z["tc_base"] + 40 * z["tc_inc"] < 480) & (z["tc_base"] > 0)
        for name, d in (("m79", z), ("m23", w)):
            lg = d["maia_logits"][keep].astype(np.float32); lm = d["legal_mask"][keep].astype(bool)
            lg = np.where(lm, lg, -1e9); lg -= lg.max(1, keepdims=True)
            lp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
            t = d["target"][keep]
            nll = -lp[np.arange(len(t)), t]; top1 = lg.argmax(1) == t
            for lo, hi in BANDS:
                for tc, sel in (("blitz", blitz[keep]), ("all", np.ones(len(t), bool))):
                    b = sel & (z["elo_self"][keep] >= lo) & (z["elo_self"][keep] < hi)
                    k = (name, f"{lo}-{hi}", tc)
                    a = acc.setdefault(k, [0, 0.0, 0.0]); a[0] += int(b.sum()); a[1] += float(nll[b].sum()); a[2] += float(top1[b].sum())
out = {}
for (name, band, tc), (n, s_nll, s_top) in sorted(acc.items()):
    if n:
        out.setdefault(f"{band} {tc}", {})[name] = {"n": n, "nll": round(s_nll / n, 4), "top1": round(s_top / n, 4)}
print(json.dumps(out, indent=1))
