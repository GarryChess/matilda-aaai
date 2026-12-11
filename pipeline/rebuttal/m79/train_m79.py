"""The camera-ready recipe (rebuttal/train_rb.py) on Maia-3 79M features (item 3 of the
camera-ready audit). Runs train_rb.main() unchanged except for two adaptations:
  - the context token's hidden-state encoder takes the 79M hidden width (HID_DIM, read from
    the cache) instead of 23M's 512;
  - WARM accepts a parent trained by this script (same input width, engine columns already
    present) as well as an FD=4 parent; the width decides whether engine columns are
    zero-initialized.
Run from the m79 root ($RUN_ROOT/m79root), whose data/movehead_cache/
<split> entries point at the 79M caches and whose sidecar dir is sf_sidecar_m79.

Inputs : 79M caches, exclusion_masks_v2, sf_sidecar_m79 (+ the train_rb.py env: MODE, SEED,
         NO_ENGINE, WARM, OUT_DIR, SIDECAR, EVAL_SIDECARS)
Outputs: OUT_DIR/{base_hi,base_3k}.pt, eval_*.npz per-row dumps, log.jsonl (as train_rb.py)
Feeds  : numbers.json section `m79` via camera/collect_perrow.py conventions.
POOL=hi2800 (the reduced recipe, used for the reported m79 runs): the base_hi stage trains on
hi2800_support only (the 2800+ pool); base_3k and every evaluation are unchanged.

  STOP_AFTER=base_hi MODE=chain NO_ENGINE=1 SEED=0 OUT_DIR=... python rebuttal/m79/train_m79.py   # parent
  MODE=chain SEED=s WARM=<parent>/base_hi.pt OUT_DIR=... python rebuttal/m79/train_m79.py       # arms
"""
import glob, os, sys

import numpy as np, torch, torch.nn as nn

sys.path.insert(0, "rebuttal")
import train_rb as R

HID = int(np.load(sorted(glob.glob("data/movehead_cache/style_query/*.npz"))[0])["maia_hidden"].shape[1])
_make = R.make_model


def make_model():
    m = _make()
    if HID != 512:
        torch.manual_seed(R.SEED)
        m.he[0] = nn.Linear(HID, 128)
    return m


def load_init(m, path, expand_from_base=False):
    sd = torch.load(path, map_location="cpu")
    expand = sd["tp.weight"].shape[1] < m.tp.weight.shape[1]
    _load(m, path, expand_from_base=expand)
    if not expand:  # an engine-free parent of this script: its engine columns never saw a
        with torch.no_grad():  # non-zero input, so zero them as the FD=4 expansion does
            m.tp.weight[:, R.FD_BASE:R.FD_BASE + R.FD_SF] = 0


_load = R.load_init
R.make_model, R.load_init = make_model, load_init

if os.environ.get("POOL") == "hi2800":  # reduced recipe: base_hi trains on the 2800+ pool only
    _train0 = R.train

    def _pool(m, stage, train_fs, *a, **k):
        if stage == "base_hi":
            train_fs = [f for f in train_fs if "/hi2800_support/" in f]
            R.log({"stage": stage, "pool": "hi2800_support", "train_shards": len(train_fs)})
        return _train0(m, stage, train_fs, *a, **k)
    R.train = _pool

if os.environ.get("STOP_AFTER") == "base_hi":  # parent: the engine-free base_hi stage only
    _train = R.train

    def train(m, stage, *a, **k):
        _train(m, stage, *a, **k)
        if stage == "base_hi":
            R.log({"stage": "parent", "done": True, "hid": HID})
            raise SystemExit(0)
    R.train = train

if __name__ == "__main__":
    R.log({"m79": {"hid_dim": HID}})
    R.main()
