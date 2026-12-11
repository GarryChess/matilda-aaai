"""Rebuttal trainer (CUDA). One script for the three recipes the rebuttal reruns, with the
paper's model, features, optimizer, batch size and schedules unchanged; only the device,
the data path (parallel shard loading + prefetch, raw dtypes kept on the GPU) and the
knobs below are new. The paper's trainers on `main` are untouched.

Recipes (MODE):
  chain  base_hi from scratch (style_support + base_extra + hi2800_support + loelo_train,
         rapid x RAPID_X, 4 ep, lr 3e-4) -> base_3k warm-start (hi3k_support + every-10th
         replay, 3 ep, lr 1e-4). = train_base_hi.py 4 4 -> train_base_3k.py 3 1e-4.
  twin   the engine gate: warm-start base_h8_tc with zero-init SF columns, 2800+ rows of
         style_support + base_extra, 3 ep, lr 1e-4, eval style_query 2800+.
         = train_sf_smoke.py. TWIN_LO/TWIN_HI/REQUIRE_SF move the gate to another band.
  style  the 32-d player-style token on a FROZEN Matilda (INIT): only the embedding table and its
         zero-init projection train (style_support + hi2800_support, 4 ep, lr 1e-3, embedding
         dropout 0.1). = train_style_token_hi.py with BASE_CKPT=base_3k. Evals dump Maia-3,
         Matilda without style, generic (row 0) and personal per row.
  posthoc  new players' rows only, on frozen Matilda + frozen style projection (STYLE_CKPT):
         SUPPORT/QUERY splits, K>0 = first K decisions per player (k-shot, eval on the rest of
         the same split), PROTO_CKPT = Maia4All-style 250-Elo-band prototype init.
         = fit_embeddings_posthoc.py; fix: frozen rows are restored after every step
         (AdamW's decoupled weight decay otherwise shrinks them although their gradient is 0).
  eval   no training: score checkpoint INIT on EVAL_SETS (default style_query, hi2800_query,
         hi3k_query; loelo_eval = the paper's 1000-2500 preservation split, no engine
         features by design) with every EVAL_SIDECARS engine (per-row dumps, stage name TAG).

Knobs (env):
  SEED=0           init + shard order + batch order (the paper hard-codes 0)
  NO_ENGINE=1      zero the 5 engine dims everywhere (train and eval); layout unchanged
  NOATTN=1         replace the 2-layer set transformer with per-candidate residual MLPs
                   (context added to every candidate; no cross-candidate attention)
  SIDECAR=sf_sidecar | sf_sidecar_lc0   engine features used for training
  EVAL_SIDECARS=sf_sidecar,sf_sidecar_lc0   final evals (zero-shot engine swap)
  MASK_DIR=data/movehead_cache/exclusion_masks_v2   per-shard KEEP masks
  OUT_DIR          checkpoints, per-row eval dumps (npz) and log.jsonl
  WORKERS=8        shard-loading threads
  TWIN_LO=2800 TWIN_HI=   twin Elo band [lo, hi) for training and eval
  REQUIRE_SF=      twin rows limited to those this sidecar annotated (same rows for every arm)
  INIT TAG         MODE=eval: checkpoint path and stage name
  EVAL_SETS=       MODE=eval: comma list of splits (see eval above)
  WARM=            MODE=chain: warm-start base_hi from this engine-free (FD=4) checkpoint,
                   engine columns zero-initialized (E1': both arms start from base_h8_tc)
  HI3K_SUFFIX=     hi3k dirs re-featurized with Maia-3 (e.g. _m3fix); hi3k is then used only
                   once SIDECAR/_hi3k_ready marks their engine features as joined

Per-row dumps keep (split, shard, row) so every benchmark subset, bootstrap CI and
titled/open split is recomputed locally from one code path.

  MODE=chain SEED=0 OUT_DIR=... python rebuttal/train_rb.py
"""
import glob, hashlib, json, os, signal, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np, torch, torch.nn as nn

for _d in ("lib", "train", "eval"): sys.path.insert(0, _d)
sys.argv = sys.argv[:1]  # sibling trainers parse argv at import time
from train_base_tc import TXTC, tc_lookup, BUF

MODE = os.environ.get("MODE", "chain")
SEED = int(os.environ.get("SEED", "0"))
NO_ENGINE = os.environ.get("NO_ENGINE") == "1"
# search-allocation probe: keep engine features only for the prior's top-k candidates (the
# others get the "not searched" encoding: zero features, scored flag 0); engine ranks are
# recomputed among the kept candidates. 0 = off (all 16 candidates as annotated).
TOPK_ENGINE = int(os.environ.get("TOPK_ENGINE", "0"))
NOATTN = os.environ.get("NOATTN") == "1"
SIDECAR = os.environ.get("SIDECAR", "sf_sidecar")
EVAL_SIDECARS = [s for s in os.environ.get("EVAL_SIDECARS", SIDECAR).split(",") if s]
MASK_DIR = os.environ.get("MASK_DIR", "data/movehead_cache/exclusion_masks_v2")
OUT = os.environ["OUT_DIR"]
WORKERS = int(os.environ.get("WORKERS", "8"))
RAPID_X = int(os.environ.get("RAPID_X", "4"))
SMOKE = int(os.environ.get("SMOKE", "0"))  # >0: cap shards per split (pipeline test)
TWIN_LO = int(os.environ.get("TWIN_LO", "2800"))
TWIN_HI = int(os.environ.get("TWIN_HI", "0")) or None
REQUIRE_SF = os.environ.get("REQUIRE_SF", "")
WARM = os.environ.get("WARM", "")
HI3K_SUFFIX = os.environ.get("HI3K_SUFFIX", "")
STYLE_MODE = MODE in ("style", "posthoc")
EMB_DROP = 0.10
ROW_FILTER = {}   # shard basename -> bool rows to keep (posthoc k-shot fit/eval split)
POST_STEP = []    # callables run after every optimizer step (posthoc: restore frozen rows)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if dev.type == "cpu":  # CPU nodes: torch gets the cores the shard loaders don't
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())) - WORKERS // 2))
CKPT_MIN = float(os.environ.get("CKPT_MIN", "5"))  # resume-state save interval (preemptible nodes)
_term = {"flag": False}
signal.signal(signal.SIGTERM, lambda *a: _term.__setitem__("flag", True))
FD_BASE, FD_SF = 4, 5
KEYS = ("maia_logits", "maia_hidden", "maia_importance", "legal_mask", "cand_idx",
        "cand_logit", "cand_valid", "target", "elo_self", "player_id")
os.makedirs(OUT, exist_ok=True)


def log(rec):
    rec = {"t": time.strftime("%H:%M:%S"), **rec}
    print(json.dumps(rec), flush=True)
    with open(f"{OUT}/log.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def files(d):
    fs = sorted(glob.glob(f"data/movehead_cache/{d}/*.npz"))
    return fs[:SMOKE] if SMOKE else fs


# ----------------------------------------------------------------------------- loading
def load_shard(f, sidecar, min_elo=None):
    z = np.load(f)
    n = len(z["target"])
    keep = np.ones(n, bool)
    mp = f"{MASK_DIR}/" + f.split("/")[-1].replace(".npz", ".npy")
    if os.path.exists(mp):
        keep &= np.load(mp)
    if min_elo is not None:  # twin rows: the gate band, optionally only engine-annotated rows
        keep &= z["elo_self"] >= min_elo
        if TWIN_HI:
            keep &= z["elo_self"] < TWIN_HI
        if REQUIRE_SF:
            rp = f"data/movehead_cache/{REQUIRE_SF}/" + f.split("/")[-1]
            keep &= np.load(rp)["sf_valid"].astype(bool) if os.path.exists(rp) else False
    rf = ROW_FILTER.get(f.split("/")[-1])
    if rf is not None:
        keep &= rf
    if not keep.any():
        return None
    d = {k: (z[k] if k in z else np.full(n, -1, np.int32))[keep] for k in KEYS}
    tb, ti = tc_lookup(f)
    d["tc_base"], d["tc_inc"] = np.asarray(tb)[keep], np.asarray(ti)[keep]
    sp = f"data/movehead_cache/{sidecar}/" + f.split("/")[-1]
    if os.path.exists(sp):
        s = np.load(sp)
        d["sf_cp"], d["sf_rank"], d["sf_valid"] = s["sf_cp"][keep], s["sf_rank"][keep], s["sf_valid"][keep]
    else:
        m = int(keep.sum())
        d["sf_cp"], d["sf_rank"], d["sf_valid"] = (np.full((m, 16), -32001, np.int32),
                                                   np.zeros((m, 16), np.int8), np.zeros(m, np.int8))
    d["row"] = np.nonzero(keep)[0].astype(np.int32)
    d["shard"] = np.zeros(len(d["row"]), np.int32)  # filled by caller
    return d


class Loader:
    """Loads groups of shards in a thread pool, one group ahead of the consumer."""
    def __init__(s):
        s.pool = ThreadPoolExecutor(WORKERS)
        s.ahead = ThreadPoolExecutor(1)

    def _group(s, fs, sidecar, min_elo, ids):
        parts = list(s.pool.map(lambda f: load_shard(f, sidecar, min_elo), fs))
        out = []
        for i, p in zip(ids, parts):
            if p is not None:
                p["shard"][:] = i
                out.append(p)
        return {k: np.concatenate([p[k] for p in out]) for k in out[0]} if out else None

    def groups(s, fs, sidecar, min_elo=None, start=0, with_index=False):
        """Yields the BUF-shard groups of fs (from group `start`), skipping empty ones."""
        ids = list(range(len(fs)))
        chunks = [(fs[i:i + BUF], ids[i:i + BUF]) for i in range(0, len(fs), BUF)]
        fut = s.ahead.submit(s._group, chunks[start][0], sidecar, min_elo, chunks[start][1]) if start < len(chunks) else None
        for k in range(start, len(chunks)):
            D = fut.result()
            if k + 1 < len(chunks):
                fut = s.ahead.submit(s._group, chunks[k + 1][0], sidecar, min_elo, chunks[k + 1][1])
            if D is not None:
                yield (k, D) if with_index else D


# ----------------------------------------------------------------------------- features
def to_gpu(d, use_sf):
    """train_sf_smoke.tensors_sf, computed on the GPU; the 4352-d blocks stay fp16/int8
    and are widened per batch (identical values)."""
    g = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a)).to(dev, dtype=dt, non_blocking=True)
    N = len(d["target"])
    cl = g(d["cand_logit"], torch.float32); val = g(d["cand_valid"], torch.float32)
    ci = g(d["cand_idx"]).long().clamp(min=0); clm = cl.masked_fill(val == 0, -1e9)
    m3r = torch.zeros_like(cl)
    m3r.scatter_(1, clm.argsort(1, descending=True), torch.arange(16, device=dev).float().expand(N, 16))
    m3g = (clm.max(1, keepdim=True).values - cl) * val
    base = [cl / 8, m3r / 16, m3g / 8, (m3r == 0).float() * val]
    cp = g(d["sf_cp"], torch.float32)
    scored = (cp > -32001).float() * g(d["sf_valid"], torch.float32).unsqueeze(1)
    if TOPK_ENGINE:
        scored = scored * (m3r < TOPK_ENGINE).float()
    cpz = torch.where(scored.bool(), cp, torch.zeros_like(cp))
    best = (cpz + (1 - scored) * -1e9).max(1, keepdim=True).values
    rk = g(d["sf_rank"], torch.float32)
    if TOPK_ENGINE:  # the engine's own (multipv) order, re-numbered among the searched candidates
        rk = (1 + ((rk.unsqueeze(1) < rk.unsqueeze(2)) & scored.unsqueeze(1).bool()).sum(2).float()) * scored
    sf = [scored, (torch.clamp(cpz / 1000, -3, 3) / 3) * scored,
          (torch.clamp((best - cpz) / 500, 0, 4) / 4) * scored, (rk / 16) * scored,
          (rk == 1).float() * scored]
    if not use_sf:
        sf = [torch.zeros_like(x) for x in sf]
    tcf = torch.stack([torch.log1p(g(d["tc_base"], torch.float32)) / 7,
                       torch.log1p(g(d["tc_inc"], torch.float32)) / 3], -1)
    return dict(ml=g(d["maia_logits"]), hid=g(d["maia_hidden"]), imp=g(d["maia_importance"]).reshape(N, -1),
                lm=g(d["legal_mask"]), ci=ci, tok=torch.stack(base + sf, -1), val=val,
                tg=g(d["target"]).long(), tcf=tcf,
                pid=g(np.abs(d["player_id"]) if MODE == "posthoc" else np.maximum(d["player_id"], 0)).long())


def fwd(m, T, ix, pid=None):
    ml = T["ml"][ix].float(); lm = T["lm"][ix].float()
    lp = m(ml, T["hid"][ix].float(), T["imp"][ix].float(), lm, T["ci"][ix], T["tok"][ix],
           T["val"][ix], T["tcf"][ix], pid=pid, style=pid is not None)
    return lp, ml, lm


def train_pid(T, ix):
    """Player ids for a training batch: none for the base recipes; style = personal ids with
    embedding dropout to the generic row 0; posthoc = personal ids."""
    if MODE == "style":
        p = T["pid"][ix]
        return p * (torch.rand(p.shape, device=p.device) > EMB_DROP).long()
    if MODE == "posthoc":
        return T["pid"][ix]
    return None


# ----------------------------------------------------------------------------- model
class NoAttnEnc(nn.Module):
    """Ablation: each candidate token sees the context token (added) but no other
    candidate. Two pre-LN residual MLP blocks, same width as the transformer."""
    def __init__(s, H=128, ff=256, drop=0.1, L=2):
        super().__init__()
        s.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(H), nn.Linear(H, ff), nn.GELU(),
                                               nn.Dropout(drop), nn.Linear(ff, H)) for _ in range(L))

    def forward(s, x, src_key_padding_mask=None):
        h = x + x[:, :1]
        for b in s.blocks:
            h = h + b(h)
        return h


def make_model():
    torch.manual_seed(SEED)
    m = TXTC(heads=8)
    m.tp = nn.Linear(FD_BASE + FD_SF + 32, m.tp.out_features)
    if NOATTN:
        m.enc = NoAttnEnc()
    for n_, p_ in m.named_parameters():
        p_.requires_grad = not n_.startswith("sp")
    return m


def load_init(m, path, expand_from_base=False):
    sd = {k: v for k, v in torch.load(path, map_location="cpu").items() if not k.startswith("sp")}
    if expand_from_base:  # base_h8_tc has FD=4: zero-init the 5 engine columns
        w = torch.zeros_like(m.tp.weight)
        w[:, :FD_BASE] = sd["tp.weight"][:, :FD_BASE]
        w[:, FD_BASE + FD_SF:] = sd["tp.weight"][:, FD_BASE:]
        sd["tp.weight"] = w
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith("sp") for k in missing), (missing, unexpected)


# ----------------------------------------------------------------------------- eval
def evaluate(m, name, fs, bands, min_elo=None, sidecar=SIDECAR, dump=False, L=None):
    m.eval()
    cols = {k: [] for k in ("nll3", "nllb", "t13", "t1b", "lpe3", "lpeb", "elo", "pid", "tcb", "tci", "sfv", "shard", "row")}
    with torch.no_grad():
        for D in L.groups(fs, sidecar, min_elo):
            T = to_gpu(D, not NO_ENGINE)
            # the engine's top candidate (vocab index, -1 if unscored) from the raw sidecar, so the
            # no-engine arm gets it too: log-probs of that move feed the mechanism analysis (E7)
            best = (D["sf_rank"] == 1) & (D["sf_cp"] > -32001) & (D["sf_valid"][:, None] > 0) & (D["cand_valid"] > 0)
            eb = torch.from_numpy(np.where(best.any(1), np.take_along_axis(D["cand_idx"], best.argmax(1)[:, None], 1)[:, 0], -1)).long().to(dev)
            for i in range(0, len(T["tg"]), 4096):
                ix = slice(i, i + 4096)
                lpb, ml, lm = fwd(m, T, ix)
                lp3 = torch.log_softmax(ml + torch.clamp(torch.log(lm), min=-1e9), -1)
                tg = T["tg"][ix][:, None]
                cols["nll3"].append((-lp3.gather(1, tg)).squeeze(1).cpu().numpy())
                cols["nllb"].append((-lpb.gather(1, tg)).squeeze(1).cpu().numpy())
                cols["t13"].append((lp3.argmax(1) == tg[:, 0]).cpu().numpy())
                cols["t1b"].append((lpb.argmax(1) == tg[:, 0]).cpu().numpy())
                e = eb[ix]; ec = e.clamp(min=0)[:, None]
                for k, lp in (("lpe3", lp3), ("lpeb", lpb)):
                    cols[k].append(torch.where(e >= 0, lp.gather(1, ec).squeeze(1), torch.nan).cpu().numpy())
            for k, src in (("elo", "elo_self"), ("pid", "player_id"), ("tcb", "tc_base"), ("tci", "tc_inc"),
                           ("sfv", "sf_valid"), ("shard", "shard"), ("row", "row")):
                cols[k].append(D[src])
            del T
    c = {k: np.concatenate(v) for k, v in cols.items()}
    out = {"n": int(len(c["nll3"]))}
    for lo, hi in bands:
        mk = (c["elo"] >= lo) & (c["elo"] < hi)
        if mk.sum() > 200:
            out[f"{lo}-{hi}"] = round(float(100 * (c["nll3"][mk].mean() - c["nllb"][mk].mean()) / c["nll3"][mk].mean()), 3)
    out["top1_m3"] = round(float(c["t13"].mean()), 4); out["top1"] = round(float(c["t1b"].mean()), 4)
    if dump:
        np.savez_compressed(f"{OUT}/{dump}.tmp.npz", shard_files=np.array([f.split("/")[-1] for f in fs]), **c)
        os.replace(f"{OUT}/{dump}.tmp.npz", f"{OUT}/{dump}.npz")
    m.train()
    return out


def evaluate_style(m, fs, bands, dump=False, L=None, sidecar=SIDECAR):
    """Per row: Maia-3, Matilda without style (base), generic row 0 and personal NLL/top-1."""
    m.eval()
    cols = {k: [] for k in ("nll3", "nllb", "nllg", "nllp", "t13", "t1b", "t1g", "t1p",
                            "elo", "pid", "tcb", "tci", "sfv", "shard", "row")}
    with torch.no_grad():
        for D in L.groups(fs, sidecar):
            T = to_gpu(D, not NO_ENGINE)
            for i in range(0, len(T["tg"]), 4096):
                ix = slice(i, i + 4096); tg = T["tg"][ix][:, None]
                lpb, ml, lm = fwd(m, T, ix)
                lp3 = torch.log_softmax(ml + torch.clamp(torch.log(lm), min=-1e9), -1)
                pg = torch.zeros_like(T["pid"][ix])
                lpg, _, _ = fwd(m, T, ix, pg)
                lpp, _, _ = fwd(m, T, ix, T["pid"][ix])
                for k, lp in (("3", lp3), ("b", lpb), ("g", lpg), ("p", lpp)):
                    cols["nll" + k].append((-lp.gather(1, tg)).squeeze(1).cpu().numpy())
                    cols["t1" + k].append((lp.argmax(1) == tg[:, 0]).cpu().numpy())
            for k, src in (("elo", "elo_self"), ("pid", "player_id"), ("tcb", "tc_base"), ("tci", "tc_inc"),
                           ("sfv", "sf_valid"), ("shard", "shard"), ("row", "row")):
                cols[k].append(D[src])
            del T
    c = {k: np.concatenate(v) for k, v in cols.items()}
    r = lambda a, b, mk: round(float(100 * (c[a][mk].mean() - c[b][mk].mean()) / c[a][mk].mean()), 3)
    allm = np.ones(len(c["nll3"]), bool)
    out = {"n": int(allm.sum()), "identity": r("nllg", "nllp", allm), "matilda": r("nll3", "nllb", allm),
           "top1": {k: round(float(c["t1" + k].mean()), 4) for k in ("3", "b", "g", "p")}}
    for lo, hi in bands:
        mk = (c["elo"] >= lo) & (c["elo"] < hi)
        if mk.sum() > 200:
            out[f"identity_{lo}-{hi}"] = r("nllg", "nllp", mk)
    if dump:
        np.savez_compressed(f"{OUT}/{dump}.tmp.npz", shard_files=np.array([f.split("/")[-1] for f in fs]), **c)
        os.replace(f"{OUT}/{dump}.tmp.npz", f"{OUT}/{dump}.npz")
    m.train()
    return out


def kshot_filter(fs, k, fit):
    """First k decisions per player in shard/row order (masked rows skipped) -> fit rows;
    the complement of the same split -> eval rows. Deterministic, so fit and eval agree."""
    taken, out = {}, {}
    for f in fs:
        z = np.load(f)
        pids = np.abs(z["player_id"]); n = len(pids)
        keep = np.ones(n, bool)
        mp = f"{MASK_DIR}/" + f.split("/")[-1].replace(".npz", ".npy")
        if os.path.exists(mp):
            keep &= np.load(mp)
        is_fit = np.zeros(n, bool)
        for i in np.nonzero(keep)[0]:
            c = taken.get(int(pids[i]), 0)
            if c < k:
                is_fit[i] = True; taken[int(pids[i])] = c + 1
        out[f.split("/")[-1]] = is_fit if fit else ~is_fit
    return out


HI_BANDS = [(2500, 2600), (2600, 2700), (2700, 2800), (2800, 2900), (2900, 3000), (3000, 4000), (2800, 4000), (2500, 4000),
            (2500, 2800)]
LO_BANDS = [(1000, 1250), (1250, 1500), (1500, 1750), (1750, 2000), (2000, 2250), (2250, 2500), (1000, 2500)]
NO_SF_SPLITS = ("loelo_eval",)  # never engine-annotated: scored once, engine features zero


def hi3k_ready():
    """Re-featurized hi3k has new candidates: never pair it with the old engine features."""
    if not HI3K_SUFFIX:
        return
    flag = f"data/movehead_cache/{SIDECAR}/_hi3k_ready"
    if not os.path.exists(flag):
        log({"waiting_for": flag})
    while not os.path.exists(flag):
        if _term["flag"]:
            os._exit(143)
        time.sleep(60)


def final_evals(m, stage, L, sets):
    for sc in EVAL_SIDECARS:
        for name, fs, me in sets:
            if name in NO_SF_SPLITS:
                if sc != EVAL_SIDECARS[0]:
                    continue
            elif not any(os.path.exists(f"data/movehead_cache/{sc}/" + f.split("/")[-1]) for f in fs):
                continue  # this engine never annotated the split (Lc0: style_* + base_extra only)
            if os.path.exists(f"{OUT}/eval_{stage}_{name}_{sc}.npz"):
                continue  # finished before a preemption
            bands = LO_BANDS if name in NO_SF_SPLITS else HI_BANDS
            r = evaluate(m, name, fs, bands, me, sc, dump=f"eval_{stage}_{name}_{sc}", L=L)
            log({"stage": stage, "final_eval": name, "sidecar": sc, **r})


# ----------------------------------------------------------------------------- training
def train(m, stage, train_fs, epochs, lr, rapid_x, min_elo, eval_fn, L):
    """Same schedule as the paper's trainers. Resumable at any step: the resume state holds
    model, optimizer, both RNGs, epoch, shard order, group index, the group's shuffled
    batch order and the step within it, so a preempted run continues bit-for-bit."""
    ck, rs = f"{OUT}/{stage}.pt", f"{OUT}/{stage}_resume.pt"
    if os.path.exists(ck):
        m.load_state_dict(torch.load(ck, map_location=dev)); log({"stage": stage, "loaded": ck}); return
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    rng = np.random.RandomState(SEED)
    st = None
    if os.path.exists(rs):
        st = torch.load(rs, map_location="cpu", weights_only=False)
        m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        torch.set_rng_state(st["torch_rng"]); rng.set_state(st["np_rng"])
        log({"stage": stage, "resume": {k: st[k] for k in ("ep", "group", "step", "seen")}})
    else:
        log({"stage": stage, "train_shards": len(train_fs),
             "params_M": round(sum(p.numel() for p in m.parameters() if p.requires_grad) / 1e6, 3)})
        log({"stage": stage, "ep": 0, **eval_fn()})
    last = time.time()

    def save(ep, order, k, idx, i, seen):
        torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "torch_rng": torch.get_rng_state(),
                    "np_rng": rng.get_state(), "ep": ep, "order": order, "group": k, "idx": idx,
                    "step": i, "seen": seen}, rs + ".tmp")
        os.replace(rs + ".tmp", rs)

    for ep in range(st["ep"] if st else 0, epochs):
        if st and st["ep"] == ep and st["order"] is not None:
            order, g0, seen = st["order"], st["group"], st["seen"]
        else:
            order = list(train_fs); rng.shuffle(order); g0 = 0; seen = 0
        m.train(); t0 = time.time()
        for k, D in L.groups(order, SIDECAR, min_elo, start=g0, with_index=True):
            T = to_gpu(D, not NO_ENGINE)
            if st and st["ep"] == ep and st["order"] is not None and st["group"] == k:
                idx, i0 = st["idx"], st["step"]  # mid-group resume: same batches, same rng
            else:
                idx = np.arange(len(T["tg"]))
                if rapid_x > 1:
                    rapid = (D["tc_base"] + 40 * D["tc_inc"]) >= 480
                    if rapid.any():
                        idx = np.concatenate([idx] + [np.nonzero(rapid)[0]] * (rapid_x - 1))
                rng.shuffle(idx); seen += len(idx); i0 = 0
            idx_g = torch.from_numpy(idx).to(dev)
            for i in range(i0, len(idx), 256):
                if _term["flag"] or time.time() - last > CKPT_MIN * 60:
                    save(ep, order, k, idx, i, seen); last = time.time()
                    if _term["flag"]:
                        log({"stage": stage, "preempted_at": {"ep": ep, "group": k, "step": i}}); os._exit(143)
                ix = idx_g[i:i + 256]
                lp, _, _ = fwd(m, T, ix, train_pid(T, ix))
                loss = (-lp.gather(1, T["tg"][ix][:, None]).squeeze(1)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                for f_ in POST_STEP:
                    f_()
            del T, D
        st = None
        save(ep + 1, None, 0, None, 0, 0)  # epoch boundary
        torch.save(m.state_dict(), f"{OUT}/{stage}_ep{ep + 1}.pt")
        log({"stage": stage, "ep": ep + 1, "seen": seen, "min": round((time.time() - t0) / 60, 1), **eval_fn()})
    torch.save(m.state_dict(), ck)


def main():
    git = hashlib.sha1(open(__file__, "rb").read()).hexdigest()[:12]  # code stamp (no .git on the cluster)
    meta = json.load(open(f"{MASK_DIR}/_meta.json")) if os.path.exists(f"{MASK_DIR}/_meta.json") else {}
    log({"config": dict(MODE=MODE, SEED=SEED, NO_ENGINE=NO_ENGINE, NOATTN=NOATTN, SIDECAR=SIDECAR,
                        EVAL_SIDECARS=EVAL_SIDECARS, MASK_DIR=MASK_DIR, mask_sha1=meta.get("sha1"),
                        RAPID_X=RAPID_X, SMOKE=SMOKE, TWIN_LO=TWIN_LO, TWIN_HI=TWIN_HI,
                        REQUIRE_SF=REQUIRE_SF, INIT=os.environ.get("INIT"), WARM=WARM,
                        HI3K_SUFFIX=HI3K_SUFFIX, code_sha1=git, device=torch.cuda.get_device_name(0) if dev.type == "cuda" else f"cpu x{torch.get_num_threads()}")})
    L = Loader()
    m = make_model()
    q_std, q_hi, q_3k = files("style_query"), files("hi2800_query"), files("hi3k_query" + HI3K_SUFFIX)
    if MODE == "chain":
        if WARM:
            load_init(m, WARM, expand_from_base=True)
        m = m.to(dev)
        tr = []
        for d in ("style_support", "base_extra", "hi2800_support", "loelo_train"):
            tr += files(d)
        ev = lambda: {"std": evaluate(m, "std", q_std[::5], [(2500, 2600), (2600, 2800), (2500, 4000)], L=L),
                      "hi": evaluate(m, "hi", q_hi[::5], [(2800, 2900), (2900, 3000), (3000, 4000), (2800, 4000)], L=L)}
        train(m, "base_hi", tr, 4, 3e-4, RAPID_X, None, ev, L)
        hi3k_ready()
        final_evals(m, "base_hi", L, [("style_query", q_std, None), ("hi2800_query", q_hi, None), ("hi3k_query", q_3k, None)])
        tr3 = files("hi3k_support" + HI3K_SUFFIX)
        for d in ("style_support", "base_extra", "hi2800_support"):
            tr3 += files(d)[::10]
        ev3 = lambda: {"hi3k": evaluate(m, "hi3k", q_3k, [(2800, 3000), (3000, 3100), (3100, 4000), (3000, 4000)], L=L),
                       "guard": evaluate(m, "guard", q_std[::5], [(2500, 2600), (2600, 2800), (2500, 4000)], L=L)}
        train(m, "base_3k", tr3, 3, 1e-4, 1, None, ev3, L)
        final_evals(m, "base_3k", L, [("style_query", q_std, None), ("hi2800_query", q_hi, None), ("hi3k_query", q_3k, None)])
    elif MODE == "twin":
        load_init(m, "data/movehead_cache/checkpoints/base/base_h8_tc.pt", expand_from_base=True)
        m = m.to(dev)
        tr = files("style_support") + files("base_extra")
        bands = [b for b in HI_BANDS if b[0] >= TWIN_LO and (not TWIN_HI or b[1] <= TWIN_HI)] + [(TWIN_LO, TWIN_HI or 4000)]
        ev = lambda: {f"q{TWIN_LO}": evaluate(m, "q", q_std, sorted(set(bands)), TWIN_LO, L=L)}
        train(m, "twin", tr, 3, 1e-4, 1, TWIN_LO, ev, L)
        final_evals(m, "twin", L, [(f"style_query{TWIN_LO}", q_std, TWIN_LO)] +
                    ([("hi2800_query", q_hi, None)] if TWIN_LO >= 2800 and not REQUIRE_SF else []))
    elif MODE == "style":
        P = json.load(open("data/positions/hi2800_manifest.json"))["max_pid"]
        torch.manual_seed(SEED)
        m = TXTC(heads=8, sdim=32, n_players=P)
        m.tp = nn.Linear(FD_BASE + FD_SF + 32, m.tp.out_features)
        sd = {k: v for k, v in torch.load(os.environ["INIT"], map_location="cpu").items() if not k.startswith("sp")}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not unexpected and all(k.startswith("sp") for k in missing), (missing, unexpected)
        for n_, p_ in m.named_parameters():
            p_.requires_grad = n_.startswith("sp")
        m = m.to(dev)
        tr = files("style_support") + files("hi2800_support")
        bands = [(2500, 2600), (2600, 2700), (2700, 2800), (2800, 2900), (2900, 3000), (3000, 4000), (2800, 4000)]
        ev = lambda: {"std": evaluate_style(m, q_std[::5], bands, L=L), "hi": evaluate_style(m, q_hi[::5], bands, L=L)}
        train(m, "style", tr, 4, 1e-3, 1, None, ev, L)
        for name, fs in (("style_query", q_std), ("hi2800_query", q_hi)):
            if not os.path.exists(f"{OUT}/eval_style_{name}_{SIDECAR}.npz"):
                r = evaluate_style(m, fs, bands, dump=f"eval_style_{name}_{SIDECAR}", L=L)
                log({"stage": "style", "final_eval": name, **r})
    elif MODE == "posthoc":
        mf = json.load(open(f"data/positions/{os.environ.get('MANIFEST', 'lostyle_manifest.json')}"))
        P = mf["max_pid"]; K = int(os.environ.get("K", "0"))
        ck = torch.load(os.environ["STYLE_CKPT"], map_location="cpu")
        m = TXTC(heads=8, sdim=32, n_players=P)
        m.tp = nn.Linear(FD_BASE + FD_SF + 32, m.tp.out_features)
        sd = {k: v for k, v in torch.load(os.environ["INIT"], map_location="cpu").items() if not k.startswith("sp")}
        m.load_state_dict(sd, strict=False)
        old = {k: v for k, v in ck.items() if k.startswith("sp")}
        n_old = old["spe.weight"].shape[0]
        with torch.no_grad():
            m.spe.weight[:n_old] = old["spe.weight"]; m.spe.weight[n_old:] = 0.0
            m.spp.weight.copy_(old["spp.weight"]); m.spp.bias.copy_(old["spp.bias"])
            if os.environ.get("PROTO_CKPT"):  # Maia4All-style prototypes from support-fitted club rows
                ph = torch.load(os.environ["PROTO_CKPT"], map_location="cpu")
                spe_new = ph["spe_new"].numpy(); assert ph["n_old"] == n_old
                fitted = np.abs(spe_new).sum(1) > 0
                row_elo = {e["id"] - n_old: e["elo"] for e in mf["players"].values()
                           if e.get("split") != "heldout" and e["id"] >= n_old and e["id"] - n_old < len(spe_new)}
                cents = {}
                for lo in range(1000, 2500, 250):
                    rows = [r_ for r_, el in row_elo.items() if lo <= el < lo + 250 and fitted[r_]]
                    if rows:
                        cents[lo] = torch.tensor(spe_new[rows].mean(0))
                for e in mf["players"].values():
                    band = int((min(max(e["elo"], 1000), 2499) - 1000) // 250) * 250 + 1000
                    if e["id"] >= n_old and band in cents:
                        m.spe.weight[e["id"]] = cents[band]
                log({"proto_centroids": len(cents)})
        for n_, p_ in m.named_parameters():
            p_.requires_grad = n_ == "spe.weight"
        m = m.to(dev)
        keep_rows = m.spe.weight[:n_old].detach().clone()
        POST_STEP.append(lambda: m.spe.weight.data[:n_old].copy_(keep_rows))
        sup_fs = files(os.environ["SUPPORT"]); qry_fs = files(os.environ["QUERY"])
        bands = [(1000, 1250), (1250, 1500), (1500, 1750), (1750, 2000), (2000, 2250), (2250, 2500), (1000, 2500)]
        same = os.environ["SUPPORT"] == os.environ["QUERY"] and K > 0
        fit_f = kshot_filter(sup_fs, K, True) if K else {}
        eval_f = kshot_filter(qry_fs, K, False) if same else {}

        def ev_q(dump=False):
            ROW_FILTER.clear(); ROW_FILTER.update(eval_f)
            r = evaluate_style(m, qry_fs, bands, dump=dump, L=L)
            ROW_FILTER.clear(); ROW_FILTER.update(fit_f)
            return r
        r0 = ev_q(dump="eval_posthoc_init" if os.environ.get("PROTO_CKPT") else False)
        log({"stage": "posthoc", "init_eval": r0})
        ROW_FILTER.clear(); ROW_FILTER.update(fit_f)
        # posthoc: no per-epoch eval inside train() (one final eval below)
        train(m, "posthoc", sup_fs, int(os.environ.get("EPOCHS", "4")), float(os.environ.get("LR", "1e-2")),
              1, None, lambda: {}, L)
        if not os.path.exists(f"{OUT}/eval_posthoc.npz"):
            r = ev_q(dump="eval_posthoc")
            log({"stage": "posthoc", "final_eval": os.environ["QUERY"], "k": K, **r})
        torch.save({"spe_new": m.spe.weight[n_old:].detach().cpu(), "n_old": n_old, "k": K,
                    "manifest": os.environ.get("MANIFEST", "lostyle_manifest.json")}, f"{OUT}/spe_new.pt")
    elif MODE == "eval":
        load_init(m, os.environ["INIT"], expand_from_base=os.environ.get("EXPAND") == "1")  # EXPAND=1: FD=4 parent
        m = m.to(dev)
        sets = {"style_query": q_std, "hi2800_query": q_hi, "hi3k_query": q_3k, "loelo_eval": files("loelo_eval")}
        want = os.environ.get("EVAL_SETS", "style_query,hi2800_query,hi3k_query").split(",")
        final_evals(m, os.environ["TAG"], L, [(s, sets[s] if s in sets else files(s), None) for s in want])  # other dirs: e.g. rp_query (replication)
    else:
        raise SystemExit(f"unknown MODE {MODE}")
    log({"done": True})
    json.dump({"done": True, "mode": MODE, "seed": SEED}, open(f"{OUT}/done.json", "w"))


if __name__ == "__main__":
    main()
