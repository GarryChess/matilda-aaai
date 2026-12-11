"""Maia-3 23M loading and batched inputs from the build_cache.py planes (shared by
check_align.py and train_ft.py). Same model, config and weights as lib/maia3_wrapper.py;
only the checkpoint path is explicit (no Hugging Face download on compute nodes)."""
import os
from types import SimpleNamespace

import torch

WEIGHTS = os.environ.get("MAIA3_WEIGHTS", os.environ.get("RUN_ROOT", ".") + "/cache/maia_ft/weights/maia3-23m.pt")
_SHIFT = torch.arange(7, -1, -1, dtype=torch.uint8)


def load_maia(device="cpu", path=WEIGHTS):
    from maia3.model_registry import apply_model_config, resolve_model_spec
    from maia3.uci import load_model
    cfg = SimpleNamespace(device=device, use_amp=False, use_uci_history=False)
    apply_model_config(cfg, resolve_model_spec("23m"))
    cfg.checkpoint_path = path
    return load_model(cfg)


def tokens(planes):
    """(B,8,64) int8 piece codes -> (B,64,96) one-hot, history slot k at columns 12k..12k+11
    (= torch.cat(history, dim=1) in maia3.dataset.get_historical_tokens). The model drops the
    trailing clk_ponder column, so it is not built."""
    B = planes.shape[0]
    oh = torch.nn.functional.one_hot(planes.long(), 13)[..., 1:]  # (B,8,64,12)
    return oh.permute(0, 2, 1, 3).reshape(B, 64, 96).float()


def unpack(legal):
    """packbits(legal_mask, axis=1) (B,544) uint8 -> (B,4352) bool."""
    return ((legal.unsqueeze(-1) >> _SHIFT.to(legal.device)) & 1).reshape(legal.shape[0], -1)[:, :4352].bool()


def logp(model, planes, es, eo, legal):
    lg = model(tokens(planes), es.long(), eo.long())[0].float()
    return torch.log_softmax(lg.masked_fill(~unpack(legal), float("-inf")), -1), lg
