"""Famous-players appendix: score one frozen Matilda checkpoint trained on the Maia-3 79M prior
(runs/m79_W_s<k>/base_3k.pt, see rebuttal/m79/) with famous/fm_score.py on the 79M features.

Same forward pass, log schema and private output location as fm_score.py; the only differences are
the inputs (data/movehead_cache/m79_fm_{fast,classical}_0/, 79M's top-16 candidates; engine sidecar
fm_sidecar_m79 from famous/fm79_tasks.py; masks fm_masks79) and the context-token input layer, which
takes 79M's 1024-wide hidden state as in rebuttal/m79/train_m79.py. The checkpoint is loaded with
train_rb.load_init as saved (no engine-column re-initialization: that step of train_m79.py applies to
parents only).

  RUN=fm79_W_s0 INIT=../runs/m79_W_s0/base_3k.pt SEED=0 MODE=eval OUT_DIR=<tmp> SIDECAR=fm_sidecar_m79 \
      EVAL_SIDECARS=fm_sidecar_m79 MASK_DIR=data/movehead_cache/fm_masks79 \
      ../env/venv/bin/python famous/fm79_score.py                                  (from code/)
"""
import glob, sys

import numpy as np, torch.nn as nn

sys.path.insert(0, "famous"); sys.path.insert(0, "rebuttal")
import train_rb as rb  # noqa: E402

HID = int(np.load(sorted(glob.glob("data/movehead_cache/m79_fm_fast_0/*.npz"))[0])["maia_hidden"].shape[1])
assert HID == 1024, HID
_make = rb.make_model


def make_model():
    m = _make()
    m.he[0] = nn.Linear(HID, 128)
    return m


rb.make_model = make_model
import fm_score  # noqa: E402

fm_score.DIRS = ["m79_fm_classical_0", "m79_fm_fast_0"]
fm_score.main()
