"""Search grid, step 3: score every position under every search setting's live evidence.

MODEL=final  -> the camera-ready model (e1w_W_s{SEED}/base_3k.pt), no depth input: each setting's
                candidate scores become the five engine features; candidates the setting did not
                search keep the "not searched" encoding (zero features, scored flag 0), exactly as
                train_rb.to_gpu treats a missing score.
MODEL=depth  -> the depth-aware model of rebuttal/searchalloc/depth_ft.py (DEPTH_CKPT, default
                data/sa56/runs/s{SEED}/depth_model.pt): same, plus the depth one-hot on searched
                candidates (depth settings only; time settings are not scored by this model).
Also scored: "none" (no engine evidence). Per (position, setting): full-vocabulary NLL of the
played move, top-1 hit, the played move's probability, and the model's probabilities over the 16
candidate slots (kept for later figures).

  MODEL=final SEED=0 ../env/venv/bin/python rebuttal/searchgrid/sg_score.py      ($RUN_ROOT/code)
  -> data/sg/scores/{MODEL}_s{SEED}.parquet
Feeds: supplement search-grid section; numbers.json `search_grid`.
"""
import glob, os, sys

os.environ.setdefault("MODE", "eval")
os.environ.setdefault("OUT_DIR", "data/sg/tmp")
sys.path.insert(0, "rebuttal")
import numpy as np, pandas as pd, torch, torch.nn as nn  # noqa: E402
import train_rb as R  # noqa: E402

MODEL = os.environ.get("MODEL", "final"); SEED = int(os.environ.get("SEED", "0"))
MISS = -32001
TIERS = ["d6", "d10", "d14", "d21"]
OUT = f"data/sg/scores/{MODEL}_s{SEED}.parquet"


def ranks_from_cp(cp):
    rk = np.zeros(cp.shape, np.int8)
    for i in range(len(cp)):
        sc = np.where(cp[i] > MISS)[0]
        order = sc[np.argsort(-cp[i][sc].astype(np.float32), kind="stable")]
        rk[i, order] = np.arange(1, len(order) + 1)
    return rk


def load_model():
    m = R.make_model()
    if MODEL == "final":
        sd = {k: v for k, v in torch.load(f"../runs/e1w_W_s{SEED}/base_3k.pt", map_location="cpu").items() if not k.startswith("sp")}
        m.load_state_dict(sd, strict=False)
    else:
        m.tp = nn.Linear(R.FD_BASE + R.FD_SF + len(TIERS) + 32, m.tp.out_features)
        m.load_state_dict(torch.load(os.environ.get("DEPTH_CKPT", f"data/sa56/runs/s{SEED}/depth_model.pt"), map_location="cpu"), strict=False)
    return m.eval()


def main():
    if os.path.exists(OUT):
        return
    P = pd.read_parquet("data/sg/positions.parquet", columns=["pos_id", "base", "row"])
    S = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("data/sg/out/chunk_*.parquet"))])
    settings = sorted(S.setting.unique())
    if MODEL == "depth":
        settings = [s for s in settings if s.startswith("d")]
    cp_of = {(int(p), s): np.asarray(c, np.int32) for p, s, c in zip(S.pos_id, S.setting, S.cp)}
    m = load_model()
    recs = []
    for b, g in P.groupby("base"):
        f = f"data/movehead_cache/{b.split('__')[0]}/{b}"
        n = len(np.load(f, mmap_mode="r")["target"])
        mk = np.zeros(n, bool); mk[g.row.values] = True
        R.ROW_FILTER.clear(); R.ROW_FILTER[b] = mk
        d0 = R.load_shard(f, "sf_sidecar")
        R.ROW_FILTER.clear()
        if d0 is None:
            continue
        pos = dict(zip(g.row.values, g.pos_id.values))
        ids = np.array([pos[r] for r in d0["row"]])
        k = len(ids)
        for s in ["none"] + settings:
            d = dict(d0)
            if s == "none":
                cp = np.full((k, 16), MISS, np.int32); valid = np.zeros(k, np.int8)
            else:
                cp = np.stack([cp_of.get((int(i), s), np.full(16, MISS, np.int32)) for i in ids])
                valid = (cp > MISS).any(1).astype(np.int8)
            d["sf_cp"], d["sf_rank"], d["sf_valid"] = cp, ranks_from_cp(cp), valid
            T = R.to_gpu(d, True)
            if MODEL == "depth":
                oh = torch.zeros(k, 16, len(TIERS))
                if s != "none":
                    oh[:, :, TIERS.index(s.split("_")[0])] = 1.0
                T["tok"] = torch.cat([T["tok"], oh * T["tok"][:, :, R.FD_BASE].unsqueeze(-1)], -1)
            with torch.no_grad():
                lp, _, _ = R.fwd(m, T, slice(0, k))
                tg = T["tg"]
                nll = (-lp.gather(1, tg[:, None])).squeeze(1).numpy()
                top1 = (lp.argmax(1) == tg).numpy()
                pc = lp.gather(1, T["ci"]).exp().numpy()  # probabilities of the 16 candidate slots
            for j in range(k):
                recs.append({"pos_id": int(ids[j]), "setting": s, "nll": float(nll[j]), "top1": bool(top1[j]),
                             "p_played": float(np.exp(-nll[j])), "p_cands": pc[j].astype(np.float32)})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pd.DataFrame(recs).to_parquet(OUT + ".part", index=False)
    os.replace(OUT + ".part", OUT)
    print(f"{OUT}: {len(recs)} rows", flush=True)


if __name__ == "__main__":
    main()
