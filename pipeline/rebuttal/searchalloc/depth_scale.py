"""sa56 full scale: depth-aware Matilda fine-tuned on the full-scale multi-depth annotation, and
per-depth NLL on every strict-clean main-benchmark row (style_query + hi2800_query).

Same model change as depth_ft.py: a one-hot over depth tiers appended to every scored candidate
token, zero-initialized, warm start from the final model e1w_W_s{SEED}/base_3k.pt (so before
fine-tuning it IS the final model). Evidence: d14 = sf_sidecar_v8 (production), other tiers =
data/movehead_cache/sa56_d<D>/ (join_scale.py). Ranks are re-derived from cp for every tier so the
tiers differ only in their search.

  STEP=fit   train on the train-side rows that carry every tier, each example's arm drawn per
             epoch from {none, tiers}; EPOCHS passes; resumable at shard-group boundaries
             (state saved at most every CKPT_MIN minutes: preemptible nodes).
  STEP=eval  per arm, per-row NLL of the final model (orig) and the depth-aware model on every
             eval row that carries every tier; one npz per arm, skipped when present.

  SEED=0 STEP=fit TIERS=d6,d10,d14,d21 OUT_DIR=../runs/sa56_scale_s0 python rebuttal/searchalloc/depth_scale.py
Feeds: supplement search-allocation section (depth ladder / end-to-end); numbers.json `search_depth`.
"""
import glob, os, sys, time

os.environ.setdefault("MODE", "eval")
sys.path.insert(0, "rebuttal")
import numpy as np, torch, torch.nn as nn  # noqa: E402
import train_rb as R  # noqa: E402

SEED = int(os.environ.get("SEED", "0"))
STEP = os.environ.get("STEP", "fit")
TIERS = os.environ.get("TIERS", "d6,d10,d14,d21").split(",")
ARMS = ["none"] + TIERS
EPOCHS = int(os.environ.get("EPOCHS", "2"))
LR = float(os.environ.get("LR", "1e-4"))
GROUP = int(os.environ.get("GROUP", "24"))
CKPT_MIN = float(os.environ.get("CKPT_MIN", "5"))
INIT = os.environ.get("INIT", f"../runs/e1w_W_s{SEED}/base_3k.pt")
OUT = os.environ["OUT_DIR"]
MISS = -32001
SC = {t: ("sf_sidecar_v8" if t == "d14" else f"sa56_{t}") for t in TIERS}
TRAIN = ("style_support", "base_extra", "hi2800_support")
EVAL = ("style_query", "hi2800_query")
torch.manual_seed(SEED)


def ranks_from_cp(cp):
    c = np.where(cp > MISS, cp, -np.inf).astype(np.float64)
    order = np.argsort(-c, 1, kind="stable")
    rk = np.zeros(cp.shape, np.int8)
    np.put_along_axis(rk, order, np.arange(1, 17, dtype=np.int8)[None].repeat(len(cp), 0), 1)
    return np.where(cp > MISS, rk, 0).astype(np.int8)


def load(f):
    """Shard rows (strict mask) that carry every tier; per-tier cp arrays attached."""
    b = os.path.basename(f)
    sides = {}
    for t in TIERS:
        p = f"data/movehead_cache/{SC[t]}/{b}"
        if not os.path.exists(p):
            return None
        sides[t] = np.load(p)
    d = R.load_shard(f, SC["d14"])
    if d is None:
        return None
    ok = np.ones(len(d["row"]), bool)
    for t in TIERS:
        ok &= sides[t]["sf_valid"][d["row"]] > 0
    if not ok.any():
        return None
    d = {k: v[ok] for k, v in d.items()}
    for t in TIERS:
        d["cp_" + t] = sides[t]["sf_cp"][d["row"]].astype(np.int32)
    d["base_name"] = np.array([b] * len(d["row"]))
    return d


def cat(ds):
    ds = [d for d in ds if d is not None]
    return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]} if ds else None


def tokens(D, arm, depth_aware=True):
    d = dict(D); n = len(d["target"])
    if arm == "none":
        d["sf_cp"] = np.full((n, 16), MISS, np.int32); d["sf_rank"] = np.zeros((n, 16), np.int8); d["sf_valid"] = np.zeros(n, np.int8)
    else:
        d["sf_cp"] = D["cp_" + arm]; d["sf_rank"] = ranks_from_cp(D["cp_" + arm]); d["sf_valid"] = np.ones(n, np.int8)
    T = R.to_gpu(d, True)
    if depth_aware:
        oh = torch.zeros(n, 16, len(TIERS))
        if arm != "none":
            oh[:, :, TIERS.index(arm)] = 1.0
        T["tok"] = torch.cat([T["tok"], oh * T["tok"][:, :, R.FD_BASE].unsqueeze(-1)], -1)
    return T


def depth_model():
    m = R.make_model(); R.load_init(m, INIT)
    old, k = m.tp, R.FD_BASE + R.FD_SF
    new = nn.Linear(old.in_features + len(TIERS), old.out_features)
    with torch.no_grad():
        new.weight.zero_(); new.weight[:, :k] = old.weight[:, :k]; new.weight[:, k + len(TIERS):] = old.weight[:, k:]
        new.bias.copy_(old.bias)
    m.tp = new
    return m


def nll(m, T):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(T["tg"]), 4096):
            ix = slice(i, i + 4096)
            lp, _, _ = R.fwd(m, T, ix)
            out.append((-lp.gather(1, T["tg"][ix][:, None])).squeeze(1).numpy())
    return np.concatenate(out)


def files(splits):
    fs = []
    for s in splits:
        fs += sorted(glob.glob(f"data/movehead_cache/{s}/*.npz"))
    return fs


os.makedirs(OUT, exist_ok=True)
t0 = time.time()
if STEP == "fit":
    ck, rs = f"{OUT}/depth_model.pt", f"{OUT}/fit_resume.pt"
    if os.path.exists(ck):
        sys.exit(0)
    m = depth_model()
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4)
    rng = np.random.RandomState(SEED)
    fs = [f for f in files(TRAIN) if os.path.exists(f"data/movehead_cache/{SC[TIERS[0]]}/{os.path.basename(f)}")]
    st = torch.load(rs, weights_only=False) if os.path.exists(rs) else None
    if st:
        m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); rng.set_state(st["rng"]); torch.set_rng_state(st["trng"])
    last = time.time()
    for ep in range(st["ep"] if st else 0, EPOCHS):
        order = st["order"] if st and st["ep"] == ep else list(rng.permutation(fs))
        g0 = st["group"] if st and st["ep"] == ep else 0
        st = None
        for gi in range(g0, len(order), GROUP):
            D = cat([load(f) for f in order[gi:gi + GROUP]])
            if D is not None:
                n = len(D["target"])
                T = tokens(D, "none"); TOK = {a: (T["tok"] if a == "none" else tokens(D, a)["tok"]) for a in ARMS}
                arm_of = rng.randint(0, len(ARMS), n); idx = rng.permutation(n)
                m.train()
                for i in range(0, n, 256):
                    b = idx[i:i + 256]; loss = 0.0
                    for k, a in enumerate(ARMS):
                        bb = b[arm_of[b] == k]
                        if len(bb):
                            T["tok"] = TOK[a]; ix = torch.from_numpy(bb)
                            lp, _, _ = R.fwd(m, T, ix)
                            loss = loss + (-lp.gather(1, T["tg"][ix][:, None])).sum()
                    loss = loss / len(b); opt.zero_grad(); loss.backward(); opt.step()
                print(f"ep {ep} group {gi // GROUP}/{-(-len(order) // GROUP)} rows {n} loss {float(loss):.4f} ({(time.time()-t0)/60:.0f} min)", flush=True)
            if time.time() - last > CKPT_MIN * 60 or R._term["flag"]:
                torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "rng": rng.get_state(), "trng": torch.get_rng_state(),
                            "ep": ep, "order": order, "group": gi + GROUP}, rs + ".tmp")
                os.replace(rs + ".tmp", rs); last = time.time()
                if R._term["flag"]:
                    os._exit(143)
    torch.save(m.state_dict(), ck)
    print("fit done", flush=True)
elif STEP == "eval":
    orig = R.make_model(); R.load_init(orig, INIT)
    m = depth_model(); m.load_state_dict(torch.load(f"{OUT}/depth_model.pt"))
    fs = files(EVAL)
    only = os.environ.get("ARM")  # one arm per task (parallel evals)
    for a in ([only] if only else ARMS):
        dst = f"{OUT}/eval_{a}.npz"
        if os.path.exists(dst):
            continue
        cols = {k: [] for k in ("base", "row", "pid", "elo", "tcb", "tci", "nll_m3", "nll_orig", "nll_depth")}
        for gi in range(0, len(fs), GROUP):
            D = cat([load(f) for f in fs[gi:gi + GROUP]])
            if D is None:
                continue
            Td, To = tokens(D, a), tokens(D, a, depth_aware=False)
            lp3 = torch.log_softmax(To["ml"].float() + torch.clamp(torch.log(To["lm"].float()), min=-1e9), -1)
            for k, v in (("base", D["base_name"]), ("row", D["row"]), ("pid", D["player_id"]), ("elo", D["elo_self"]),
                         ("tcb", D["tc_base"]), ("tci", D["tc_inc"]),
                         ("nll_m3", (-lp3.gather(1, To["tg"][:, None])).squeeze(1).numpy()),
                         ("nll_orig", nll(orig, To)), ("nll_depth", nll(m, Td))):
                cols[k].append(v)
        np.savez_compressed(dst + ".tmp.npz", **{k: np.concatenate(v) for k, v in cols.items()})
        os.replace(dst + ".tmp.npz", dst)
        print(f"eval {a}: done ({(time.time()-t0)/60:.0f} min)", flush=True)
