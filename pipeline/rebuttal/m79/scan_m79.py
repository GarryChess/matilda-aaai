"""Debug 3 (item 3 of the camera-ready audit): scan m79 training caches for rows whose prior NLL at
the target is huge (target illegal under legal_mask, placeholder rows kept by the loader, ...).
Run from the code root: python rebuttal/m79/scan_m79.py [stride]
"""
import glob, os, sys
from pathlib import Path

import numpy as np

stride = int(sys.argv[1]) if len(sys.argv) > 1 else 20
fs = sorted(glob.glob("data/movehead_cache/loelo_train_m79/*.npz"))
for s in ("style_support", "base_extra", "hi2800_support", "hi3k_support"):
    fs += sorted(glob.glob(f"data/movehead_cache/{s}_m79/*.npz"))[::stride]
tot = {}
for f in fs:
    z = np.load(f); n = len(z["target"]); keep = np.ones(n, bool)
    mp = f"data/movehead_cache/exclusion_masks_v2/{Path(f).name[:-4]}.npy"
    if os.path.exists(mp):
        keep &= np.load(mp)
    t = z["target"][keep]; lm = z["legal_mask"][keep].astype(bool); ml = z["maia_logits"][keep].astype(np.float32)
    bad_t = int((t < 0).sum())
    tt = np.clip(t, 0, None)
    illegal = int((~lm[np.arange(len(t)), tt]).sum())
    lg = np.where(lm, ml, -np.inf); lg -= lg.max(1, keepdims=True)
    nll = -(lg[np.arange(len(t)), tt] - np.log(np.exp(lg).sum(1)))
    split = Path(f).parent.name
    a = tot.setdefault(split, [0, 0, 0, 0, 0.0]); a[0] += len(t); a[1] += bad_t; a[2] += illegal; a[3] += int((nll > 20).sum()); a[4] = max(a[4], float(np.nanmax(np.where(np.isfinite(nll), nll, 1e9))))
    if bad_t or illegal:
        print(f, "kept", len(t), "target<0", bad_t, "illegal target", illegal, flush=True)
for s, (n, b, il, big, mx) in tot.items():
    print(f"{s}: rows {n} target<0 {b} illegal {il} nll>20 {big} max nll {mx:.1f}")
