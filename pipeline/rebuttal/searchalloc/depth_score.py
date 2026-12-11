"""sa56 helper: score given rows with the depth-aware model under supplied engine evidence.

score(df, arm, ckpt) -> per-row NLL. df has columns base (shard basename), row, and for arm != "none"
cp_<arm> (16 candidate scores, -32001 = not scored), e.g. the live search of e2e_live.py. The model
and tokens are exactly depth_ft.py's (depth one-hot appended to scored candidate tokens).
Feeds: supplement search-allocation section (depth ladder / end-to-end); numbers.json `search_depth`.
"""
import os, sys

os.environ.setdefault("MODE", "eval")
os.environ.setdefault("OUT_DIR", "data/sa56/runs/tmp")
sys.path.insert(0, "rebuttal")
import numpy as np, torch, torch.nn as nn  # noqa: E402
import train_rb as R  # noqa: E402

TIERS = ["d6", "d10", "d14", "d21"]
MISS = -32001


def ranks_from_cp(cp):
    cp = np.asarray(cp, np.float32)
    rk = np.zeros(cp.shape, np.int8)
    for i in range(len(cp)):
        sc = np.where(cp[i] > MISS)[0]
        order = sc[np.argsort(-cp[i][sc], kind="stable")]
        rk[i, order] = np.arange(1, len(order) + 1)
    return rk


def _model(ckpt):
    m = R.make_model()
    m.tp = nn.Linear(R.FD_BASE + R.FD_SF + len(TIERS) + 32, m.tp.out_features)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=False)
    return m.eval()


def score(df, arm, ckpt):
    m = _model(ckpt)
    out = np.full(len(df), np.nan)
    for b, g in df.groupby("base"):
        f = f"data/movehead_cache/{b.split('__')[0]}/{b}"
        n = len(np.load(f, mmap_mode="r")["target"])
        mk = np.zeros(n, bool); mk[g.row.values] = True
        R.ROW_FILTER.clear(); R.ROW_FILTER[b] = mk
        d = R.load_shard(f, "sf_sidecar")
        R.ROW_FILTER.clear()
        if d is None:
            continue
        gi = g.set_index("row").loc[d["row"]]
        k = len(d["row"])
        if arm == "none":
            d["sf_cp"] = np.full((k, 16), MISS, np.int32); d["sf_rank"] = np.zeros((k, 16), np.int8)
            d["sf_valid"] = np.zeros(k, np.int8)
        else:
            cp = np.stack(gi[f"cp_{arm}"].values).astype(np.int32)
            d["sf_cp"] = cp; d["sf_rank"] = ranks_from_cp(cp); d["sf_valid"] = np.ones(k, np.int8)
        T = R.to_gpu(d, True)
        oh = torch.zeros(k, 16, len(TIERS))
        if arm != "none":
            oh[:, :, TIERS.index(arm)] = 1.0
        T["tok"] = torch.cat([T["tok"], oh * T["tok"][:, :, R.FD_BASE].unsqueeze(-1)], -1)
        with torch.no_grad():
            lp, _, _ = R.fwd(m, T, slice(0, k))
            nl = (-lp.gather(1, T["tg"][:, None])).squeeze(1).numpy()
        pos = {r: i for i, r in enumerate(g.row.values)}
        idx = g.index.values
        for r_, v in zip(d["row"], nl):
            out[df.index.get_loc(idx[pos[r_]])] = v
    return out
