"""79M parent from the 23M engine-free parent (item 3 of the camera-ready audit). The two priors share
the 4352-move vocabulary, so every module of base_h8_tc carries over except the hidden-state input
layer he.0 (512 -> 1024 inputs), which is freshly initialized (seed 0). Used because a from-scratch
engine-free parent collapses in the current trainer for both priors (debug4_m79.py).
Inputs : data/movehead_cache/checkpoints/base/base_h8_tc.pt
Output : <out .pt> (FD=4 state dict, loadable as WARM by train_m79.py with engine-column expansion)
  python rebuttal/m79/make_parent_m79.py <out.pt>
"""
import sys

import torch, torch.nn as nn

sd = torch.load("data/movehead_cache/checkpoints/base/base_h8_tc.pt", map_location="cpu")
torch.manual_seed(0)
lin = nn.Linear(1024, 128)
sd["he.0.weight"], sd["he.0.bias"] = lin.weight.detach().clone(), lin.bias.detach().clone()
torch.save(sd, sys.argv[1])
print("wrote", sys.argv[1], {k: tuple(v.shape) for k, v in sd.items() if k.startswith("he.") or k == "tp.weight"})
