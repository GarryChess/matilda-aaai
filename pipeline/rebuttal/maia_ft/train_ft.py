"""E3-6: full fine-tune of Maia-3 23M on strict-clean 2800+ support rows.

Inputs come from build_cache.py (the exact Maia3Wrapper inputs: last 8 boards + both
ratings). NLL of the played move over legal moves, AdamW, linear warmup + cosine, bf16
autocast; evals in fp32. Train: style_support/base_extra elo >= 2800 + all hi2800_support
+ hi3k_support. Eval: style_query, hi2800_query, hi3k_query (all clean rows).

Baselines per row: `nll3` = cached npz maia_logits (the paper's Maia-3 numbers) and `nll3r`
= the frozen model recomputed here on the same inputs (ep-0 pass, saved once). The two agree
to fp16 rounding except on hi3k_* (cached logits not reproducible; see check_align.py), so
gains are logged against both and the fine-tune is judged against nll3r.

Knobs (env):
  SEED=0  LR=2e-5  WD=0.01  BS=512  EPOCHS=3  WARM=300  CLIP=1.0
  SUB=10        per-epoch eval on every SUB-th cached query shard; final eval on all
  CKPT_MIN=10   resume-state interval (preemptible); also saved on SIGTERM
  SMOKE=0       >0: cap train rows and eval shards (pipeline test, CPU ok)
  CACHE, OUT_DIR, MAIA3_WEIGHTS

Per-row dumps OUT_DIR/eval_ft_<split>.npz: shard_files, shard, row, elo, nll3, t13, nll3r,
t13r, nll_ft (= nllb), top1_ft (= t1b); the nll3/nllb/t13/t1b keys match analyze_runs.py.

  OUT_DIR=$RUN_ROOT/runs/maia_ft_s0 python rebuttal/maia_ft/train_ft.py
"""
import glob, hashlib, json, math, os, signal, sys, time

import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m3 import WEIGHTS, load_maia, logp

CACHE = os.environ.get("CACHE", os.environ.get("RUN_ROOT", ".") + "/cache/maia_ft")
OUT = os.environ["OUT_DIR"]
SEED = int(os.environ.get("SEED", "0"))
LR = float(os.environ.get("LR", "2e-5")); WD = float(os.environ.get("WD", "0.01"))
BS = int(os.environ.get("BS", "512")); EPOCHS = int(os.environ.get("EPOCHS", "3"))
WARM = int(os.environ.get("WARM", "300")); CLIP = float(os.environ.get("CLIP", "1.0"))
SUB = int(os.environ.get("SUB", "10")); CKPT_MIN = float(os.environ.get("CKPT_MIN", "10"))
SMOKE = int(os.environ.get("SMOKE", "0"))
TRAIN = ("style_support", "base_extra", "hi2800_support", "hi3k_support")
QUERY = ("style_query", "hi2800_query", "hi3k_query")
BANDS = [(2500, 2600), (2600, 2700), (2700, 2800), (2800, 2900), (2900, 3000), (3000, 4000),
         (2500, 2800), (2800, 4000), (2500, 4000)]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
_term = {"flag": False}
signal.signal(signal.SIGTERM, lambda *a: _term.__setitem__("flag", True))
os.makedirs(OUT, exist_ok=True)


def log(rec):
    rec = {"t": time.strftime("%H:%M:%S"), **rec}
    print(json.dumps(rec), flush=True)
    with open(f"{OUT}/log.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def shards(split):
    fs = sorted(glob.glob(f"{CACHE}/{split}/*.npz"))
    return fs[:SMOKE] if SMOKE else fs


def load(fs, keys):
    parts = [np.load(f) for f in fs]
    out = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    out["shard"] = np.concatenate([np.full(len(p["row"]), i, np.int32) for i, p in enumerate(parts)])
    return out


def batches(D, bs=2048):
    for i in range(0, len(D["tgt"]), bs):
        g = lambda k: torch.from_numpy(np.ascontiguousarray(D[k][i:i + bs])).to(dev)
        yield i, g("planes"), g("es"), g("eo"), g("legal"), g("tgt").long()


@torch.no_grad()
def score(model, D):
    model.eval()
    nll = np.empty(len(D["tgt"]), np.float32); t1 = np.empty(len(D["tgt"]), bool)
    for i, pl, es, eo, lg, tg in batches(D):
        lp, _ = logp(model, pl, es, eo, lg)
        nll[i:i + len(tg)] = (-lp.gather(1, tg[:, None])[:, 0]).cpu().numpy()
        t1[i:i + len(tg)] = (lp.argmax(1) == tg).cpu().numpy()
    model.train()
    return nll, t1


def bands(es, nll3, nll3r, nll, t13, t13r, t1):
    out = {"n": int(len(es))}
    for lo, hi in BANDS:
        mk = (es >= lo) & (es < hi)
        if mk.sum() >= 200:
            out[f"{lo}-{hi}"] = {"rows": int(mk.sum()),
                                 "vs_frozen": round(float(100 * (nll3r[mk].mean() - nll[mk].mean()) / nll3r[mk].mean()), 3),
                                 "vs_cached": round(float(100 * (nll3[mk].mean() - nll[mk].mean()) / nll3[mk].mean()), 3),
                                 "top1_ft": round(float(t1[mk].mean()), 4), "top1_frozen": round(float(t13r[mk].mean()), 4),
                                 "top1_cached": round(float(t13[mk].mean()), 4)}
    return out


def frozen_baseline(Q):
    """nll3r/t13r of the untouched model on every query row (once; survives preemption)."""
    m0 = None
    for s, D in Q.items():
        p = f"{OUT}/frozen_{s}.npz"
        if not os.path.exists(p):
            m0 = m0 or load_maia(str(dev))
            nll, t1 = score(m0, D)
            np.savez(p + ".tmp.npz", nll3r=nll, t13r=t1); os.replace(p + ".tmp.npz", p)
        z = np.load(p); D["nll3r"], D["t13r"] = z["nll3r"], z["t13r"]
        log({"frozen": s, **bands(D["es"], D["nll3"], D["nll3r"], D["nll3r"], D["t13"], D["t13r"], D["t13r"])})
    del m0


def evaluate(model, Q, sub, dump=None):
    res, pool = {}, {k: [] for k in ("es", "nll3", "nll3r", "nll", "t13", "t13r", "t1")}
    for s, D in Q.items():
        mk = (D["shard"] % sub == 0) if sub > 1 else np.ones(len(D["tgt"]), bool)
        E = {k: v[mk] for k, v in D.items() if k != "files"}
        nll, t1 = score(model, E)
        res[s] = bands(E["es"], E["nll3"], E["nll3r"], nll, E["t13"], E["t13r"], t1)
        for k, v in (("es", E["es"]), ("nll3", E["nll3"]), ("nll3r", E["nll3r"]), ("nll", nll), ("t13", E["t13"]),
                     ("t13r", E["t13r"]), ("t1", t1)):
            pool[k].append(v)
        if dump:
            np.savez_compressed(f"{OUT}/{dump}_{s}.tmp.npz", split=s, shard_files=np.array(D["files"]),
                                shard=E["shard"], row=E["row"], elo=E["es"].astype(np.int32), nll3=E["nll3"], t13=E["t13"],
                                nll3r=E["nll3r"], t13r=E["t13r"], nll_ft=nll, top1_ft=t1, nllb=nll, t1b=t1)
            os.replace(f"{OUT}/{dump}_{s}.tmp.npz", f"{OUT}/{dump}_{s}.npz")
    res["all_query"] = bands(*[np.concatenate(pool[k]) for k in ("es", "nll3", "nll3r", "nll", "t13", "t13r", "t1")])
    return res


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    code = hashlib.sha1(b"".join(open(f, "rb").read() for f in sorted(glob.glob(os.path.dirname(os.path.abspath(__file__)) + "/*.py")))).hexdigest()[:12]
    log({"config": dict(SEED=SEED, LR=LR, WD=WD, BS=BS, EPOCHS=EPOCHS, WARM=WARM, CLIP=CLIP, SUB=SUB, SMOKE=SMOKE,
                        CACHE=CACHE, weights=WEIGHTS, code_sha1=code,
                        device=torch.cuda.get_device_name(0) if dev.type == "cuda" else f"cpu x{torch.get_num_threads()}")})
    # ---- data
    tr_fs = [f for s in TRAIN for f in shards(s)]
    T = load(tr_fs, ("planes", "es", "eo", "legal", "tgt"))
    if SMOKE:
        T = {k: v[:SMOKE * 400] for k, v in T.items()}
    N = len(T["tgt"])
    log({"train_rows": N, **{s: int(sum(len(np.load(f)["row"]) for f in shards(s))) for s in TRAIN}})
    G = {k: torch.from_numpy(T[k]).to(dev) for k in ("planes", "es", "eo", "legal", "tgt")}
    G["tgt"] = G["tgt"].long(); del T
    Q = {}
    for s in QUERY:
        fs = shards(s)
        Q[s] = load(fs, ("planes", "es", "eo", "legal", "tgt", "row", "nll3", "t13"))
        Q[s]["files"] = [os.path.basename(f) for f in fs]
    # ---- model / optimizer / schedule
    model = load_maia(str(dev)); model.train()
    for n, p in model.named_parameters():  # value / ponder heads get no gradient from the move NLL
        p.requires_grad = not n.startswith(("fc_value", "fc_ponder", "last_ln"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD, betas=(0.9, 0.999))
    spe = math.ceil(N / BS); total = spe * EPOCHS
    lr_at = lambda s: LR * (s + 1) / WARM if s < WARM else LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - WARM) / max(1, total - WARM))))
    rs, step = f"{OUT}/resume.pt", 0
    if os.path.exists(f"{OUT}/final.pt"):
        model.load_state_dict(torch.load(f"{OUT}/final.pt", map_location=dev)); step = total
        log({"loaded": "final.pt"})
    elif os.path.exists(rs):
        st = torch.load(rs, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); torch.set_rng_state(st["torch_rng"])
        step = st["step"]; log({"resume": step, "of": total})
    log({"params_M": round(sum(p.numel() for p in params) / 1e6, 3), "steps_per_epoch": spe, "total_steps": total})
    frozen_baseline(Q)
    if step == 0 and not os.path.exists(f"{OUT}/eval_ep0.json"):
        r = evaluate(model, Q, SUB); json.dump(r, open(f"{OUT}/eval_ep0.json", "w")); log({"ep": 0, "eval": r})

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "torch_rng": torch.get_rng_state(), "step": step},
                   rs + ".tmp")
        os.replace(rs + ".tmp", rs)

    def boundary(e):  # idempotent: survives a preemption between save() and the eval
        if not os.path.exists(f"{OUT}/ep{e}.pt"):
            torch.save(model.state_dict(), f"{OUT}/ep{e}.pt")
        if not os.path.exists(f"{OUT}/eval_ep{e}.json"):
            r = evaluate(model, Q, SUB); json.dump(r, open(f"{OUT}/eval_ep{e}.json", "w")); log({"ep": e, "eval": r})

    last, t0, run_loss = time.time(), time.time(), []
    while step < total:
        ep, i = divmod(step, spe)
        if i == 0 and ep > 0:
            boundary(ep)
        perm = torch.from_numpy(np.random.RandomState(SEED * 1000 + ep).permutation(N)).to(dev)
        while i < spe and step < total:
            if _term["flag"] or time.time() - last > CKPT_MIN * 60:
                save(); last = time.time()
                if _term["flag"]:
                    log({"preempted_at": step}); os._exit(143)
            ix = perm[i * BS:(i + 1) * BS]
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lp, _ = logp(model, G["planes"][ix], G["es"][ix], G["eo"][ix], G["legal"][ix])
            loss = -lp.gather(1, G["tgt"][ix][:, None]).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, CLIP); opt.step()
            run_loss.append(loss.item()); step += 1; i += 1
            if step % 500 == 0 or step == total:
                log({"step": step, "ep": round(step / spe, 3), "loss": round(float(np.mean(run_loss)), 4),
                     "lr": lr_at(step - 1), "rows_per_s": round(len(run_loss) * BS / (time.time() - t0))})
                run_loss, t0 = [], time.time()
        if i == spe:  # epoch boundary
            save(); last = time.time(); boundary(step // spe)
    if not os.path.exists(f"{OUT}/final.pt"):
        torch.save(model.state_dict(), f"{OUT}/final.pt")
    if not os.path.exists(f"{OUT}/eval_final.json"):
        r = evaluate(model, Q, 1, dump="eval_ft")
        json.dump(r, open(f"{OUT}/eval_final.json", "w"), indent=1); log({"final": r})
    log({"done": True})


if __name__ == "__main__":
    main()
