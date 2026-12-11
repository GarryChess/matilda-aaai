"""sa56 step 3: a depth-aware Matilda, and per-depth NLL on held-out players.

The final model (e1w_W_s{SEED}/base_3k.pt) was trained on depth-14 engine features only, so
deeper evidence cannot help it: on the dual sample, d21 features give it a slightly WORSE NLL than
d14. Here the same model is warm-started and told which depth produced each candidate's evidence:
a one-hot over the depth tiers (6, 10, 14, 21) is appended to every scored candidate token, its
input columns zero-initialized, so before fine-tuning the model is exactly the final model.

Data: the multi-depth sample (build_depth_tasks.py), every row scored at d6, d10 (local, SF 17.1),
d14 and d21 (July, SF 17.1), strict-clean rows only.
  fit   train-side rows (style_support, base_extra: rows the final model already trained on) plus
        the eval-side rows of the probe's TRAIN players (search_policy_fit.py split: 50/50 by
        player, RandomState(0)); each example's depth arm is drawn uniformly per epoch from
        {none, 6, 10, 14, 21}; plus a replay of ordinary d14 rows from the same train shards
        (REPLAY rows, drawn once with the seed) so the model does not drift on the d14 data it
        is used with everywhere else.
  test  the eval-side rows of the probe's TEST players (the probe's held-out half: no row of a
        test player is used for fitting).

Output (per seed): data/camera/analysis/sa56_depth_rows_s{SEED}.parquet with, per test row,
nll_m3 and for each arm a in {none, d6, d10, d14, d21}: nll_orig_<a> (the final model given that
evidence, no depth input) and nll_depth_<a> (the depth-aware model). Run from pipeline/:

  SEED=0 OUT_DIR=data/sa56/runs/s0 .venv/bin/python rebuttal/searchalloc/depth_ft.py
Feeds: supplement search-allocation section (depth ladder / end-to-end); numbers.json `search_depth`.
"""
import os, sys, time

os.environ.setdefault("MODE", "eval")
os.environ.setdefault("OUT_DIR", "data/sa56/runs/tmp")
sys.path.insert(0, "rebuttal")
import numpy as np, pandas as pd, torch, torch.nn as nn  # noqa: E402
import train_rb as R  # noqa: E402

SEED = int(os.environ.get("SEED", "0"))
EPOCHS = int(os.environ.get("EPOCHS", "4"))
LR = float(os.environ.get("LR", "1e-4"))
REPLAY = int(os.environ.get("REPLAY", "100000"))
INIT = os.environ.get("INIT", f"data/rebuttal/cluster_pull_20261205/runs/e1w_W_s{SEED}/base_3k.pt")
ARMS = ["none", "d6", "d10", "d14", "d21"]
TIERS = ["d6", "d10", "d14", "d21"]
MISS = -32001
OUT = os.environ["OUT_DIR"]
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(SEED)
rng = np.random.RandomState(SEED)


def ranks_from_cp(cp):
    """rank 1..k among scored candidates (higher cp = better), 0 = unscored (as eval_dual_depth)."""
    cp = np.asarray(cp, np.float32)
    rk = np.zeros(cp.shape, np.int8)
    for i in range(len(cp)):
        sc = np.where(cp[i] > MISS)[0]
        order = sc[np.argsort(-cp[i][sc], kind="stable")]
        rk[i, order] = np.arange(1, len(order) + 1)
    return rk


# ----------------------------------------------------------------------------- the sample
rows = pd.read_parquet("data/sa56/rows.parquet")
for D in (6, 10):
    o = pd.concat([pd.read_parquet(f) for f in sorted(
        __import__("glob").glob(f"data/sa56/out_d{D}/*/*.parquet"))], ignore_index=True)
    rows = rows.merge(o[["src", "row", "cp"]].rename(columns={"cp": f"cp{D}"}), on=["src", "row"], how="inner")
rows["dir"] = rows.src.str.split("//").str[0]; rows["stem"] = rows.src.str.split("//").str[1]
rows["base"] = rows["dir"] + "__" + rows["stem"] + ".npz"
pr = pd.read_parquet("data/camera/analysis/search_policy_rows_s0.parquet", columns=["src_dir", "shard", "row", "pid"])
pids = np.sort(pr.pid.unique())
perm = np.random.RandomState(0).permutation(len(pids))
train_p = set(pids[perm[: len(pids) // 2]])
pr["probe_train"] = pr.pid.isin(train_p)
rows = rows.merge(pr.rename(columns={"src_dir": "dir", "shard": "stem"}), on=["dir", "stem", "row"], how="left")
rows["role"] = np.where(rows.side == "train", "fit", np.where(rows.probe_train.fillna(False), "fit", "test"))
rows.loc[(rows.side == "eval") & rows.pid.isna(), "role"] = "drop"  # not in the probe's rows
print({k: int(v) for k, v in rows.role.value_counts().items()}, flush=True)


def load(sel, replay=0):
    """Load the shards' rows for the selected sample rows (+ `replay` other d14 rows of the same
    train shards); returns the concatenated loader dict with per-row depth cps attached."""
    want = {}
    for b, g in sel.groupby("base"):
        want[b] = g
    fs = [f"data/movehead_cache/{b.split('__')[0]}/{b}" for b in sorted(want)]
    R.ROW_FILTER.clear()
    parts = []
    for f in fs:
        b = os.path.basename(f)
        z = np.load(f, mmap_mode="r")
        n = len(z["target"])
        mk = np.zeros(n, bool); mk[want[b].row.values] = True
        R.ROW_FILTER[b] = mk
        d = R.load_shard(f, "sf_sidecar")
        if d is None:
            continue
        g = want[b].set_index("row").loc[d["row"]]
        for a, col in (("d6", "cp6"), ("d10", "cp10"), ("d14", "cp14"), ("d21", "cp21")):
            d["cp_" + a] = np.stack(g[col].values).astype(np.int32)
        d["is_replay"] = np.zeros(len(d["row"]), bool)
        d["base_name"] = np.array([b] * len(d["row"]))
        parts.append(d)
    if replay:
        tr_fs = sorted({f for f in fs if os.path.basename(f).split("__")[0] in ("style_support", "base_extra")})
        per = max(1, replay // max(1, len(tr_fs)))
        for f in tr_fs:
            b = os.path.basename(f)
            n = len(np.load(f, mmap_mode="r")["target"])
            mk = ~R.ROW_FILTER[b]
            cand = np.nonzero(mk)[0]
            pick = np.zeros(n, bool); pick[rng.choice(cand, min(per, len(cand)), replace=False)] = True
            R.ROW_FILTER[b] = pick
            d = R.load_shard(f, "sf_sidecar")  # July d14 features (= v8 on these splits)
            if d is None:
                continue
            ok = d["sf_valid"] > 0  # replay only rows that carry d14 evidence
            d = {k: v[ok] for k, v in d.items()}
            if not len(d["row"]):
                continue
            for a in TIERS:
                d["cp_" + a] = d["sf_cp"].astype(np.int32)  # only the d14 arm is used for replay
            d["is_replay"] = np.ones(len(d["row"]), bool)
            d["base_name"] = np.array([b] * len(d["row"]))
            parts.append(d)
    R.ROW_FILTER.clear()
    keys = set.intersection(*[set(p) for p in parts])
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def tensors(D, arm, depth_aware):
    """train_rb.to_gpu with the arm's engine evidence; depth one-hot appended for the depth model."""
    d = dict(D)
    n = len(d["target"])
    if arm == "none":
        d["sf_cp"] = np.full((n, 16), MISS, np.int32); d["sf_rank"] = np.zeros((n, 16), np.int8)
        d["sf_valid"] = np.zeros(n, np.int8)
    else:
        d["sf_cp"] = D["cp_" + arm]; d["sf_rank"] = ranks_from_cp(D["cp_" + arm])
        d["sf_valid"] = np.ones(n, np.int8)
    T = R.to_gpu(d, True)
    if depth_aware:
        oh = torch.zeros(n, 16, len(TIERS))
        if arm != "none":
            oh[:, :, TIERS.index(arm)] = 1.0
        scored = T["tok"][:, :, R.FD_BASE]  # first engine dim = scored flag
        T["tok"] = torch.cat([T["tok"], oh * scored.unsqueeze(-1)], -1)
    return T


def make_depth_model():
    m = R.make_model(); R.load_init(m, INIT)
    old = m.tp
    k = R.FD_BASE + R.FD_SF
    new = nn.Linear(old.in_features + len(TIERS), old.out_features)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :k] = old.weight[:, :k]
        new.weight[:, k + len(TIERS):] = old.weight[:, k:]
        new.bias.copy_(old.bias)
    m.tp = new
    return m


def nll(m, T):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(T["tg"]), 4096):
            ix = slice(i, i + 4096)
            lp, ml, lm = R.fwd(m, T, ix)
            out.append((-lp.gather(1, T["tg"][ix][:, None])).squeeze(1).numpy())
    m.train()
    return np.concatenate(out)


def nll_m3(T):
    lp3 = torch.log_softmax(T["ml"].float() + torch.clamp(torch.log(T["lm"].float()), min=-1e9), -1)
    return (-lp3.gather(1, T["tg"][:, None])).squeeze(1).numpy()


t0 = time.time()
test = load(rows[rows.role == "test"])
print(f"test rows {len(test['target'])} ({time.time()-t0:.0f}s)", flush=True)
orig = R.make_model(); R.load_init(orig, INIT)
res = {"row": test["row"], "nll_m3": nll_m3(tensors(test, "none", False))}
for a in ARMS:
    res[f"nll_orig_{a}"] = nll(orig, tensors(test, a, False))
m = make_depth_model()
chk = nll(m, tensors(test, "d14", True))
assert np.allclose(chk, res["nll_orig_d14"], atol=1e-4), "zero-init depth model must equal the final model"
print("zero-init check ok; orig NLL by arm:", {a: round(float(res[f'nll_orig_{a}'].mean()), 4) for a in ARMS}, flush=True)

fit = load(rows[rows.role == "fit"], replay=REPLAY)
nf = len(fit["target"]); rep = fit["is_replay"]
print(f"fit rows {nf} ({int(rep.sum())} replay) ({time.time()-t0:.0f}s)", flush=True)
TF = tensors(fit, "none", True)  # shared big blocks; only the candidate tokens differ by arm
TOK = {a: (TF["tok"] if a == "none" else tensors(fit, a, True)["tok"]) for a in ARMS}
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=LR, weight_decay=1e-4)
for ep in range(EPOCHS):
    arm_of = rng.randint(0, len(ARMS), nf); arm_of[rep] = ARMS.index("d14")
    idx = rng.permutation(nf)
    tot = 0.0
    for i in range(0, nf, 256):
        b = idx[i:i + 256]
        loss = 0.0
        for k, a in enumerate(ARMS):
            bb = b[arm_of[b] == k]
            if not len(bb):
                continue
            ix = torch.from_numpy(bb)
            TF["tok"] = TOK[a]
            lp, _, _ = R.fwd(m, TF, ix)
            loss = loss + (-lp.gather(1, TF["tg"][ix][:, None])).sum()
        loss = loss / len(b)
        opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(b)
    ev = {a: round(float(nll(m, tensors(test, a, True)).mean()), 4) for a in ARMS}
    print(f"ep {ep+1} train {tot/nf:.4f} test {ev} ({time.time()-t0:.0f}s)", flush=True)
for a in ARMS:
    res[f"nll_depth_{a}"] = nll(m, tensors(test, a, True))
torch.save(m.state_dict(), f"{OUT}/depth_model.pt")
df = pd.DataFrame({k: v for k, v in res.items() if k != "row"})
df.insert(0, "row", test["row"]); df.insert(0, "elo", test["elo_self"]); df.insert(0, "pid", test["player_id"])
df.insert(0, "base", test["base_name"])
os.makedirs("data/camera/analysis", exist_ok=True)
df.to_parquet(f"data/camera/analysis/sa56_depth_rows_s{SEED}.parquet", index=False)
print("wrote", f"data/camera/analysis/sa56_depth_rows_s{SEED}.parquet", len(df), flush=True)
