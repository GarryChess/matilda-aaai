"""E2/E3 baselines: closed-form re-rankings of the frozen Maia-3 prior, fit by L-BFGS on
strict-clean support rows and scored on the same clean query rows as Matilda (per-row
dumps join the E0e dumps on (split, shard, row)).

Every baseline is one residual form over the legal moves: off-candidate logits a*l, the
16 candidates a*l + delta_i, full-vocabulary softmax. Parameters are per 100-Elo band
(2500..2900, 3000+) and, where marked, per time-control class (blitz / rapid):
  temp        a = 1/T                                   (one T)
  temp_band   a = 1/T_band
  temp_ctx    log a = linear in (elo_z, rapid, elo_z*rapid)
  temp_top1   a = 1/T_band, delta = b_band * [prior's top candidate]
  engine_only delta = c + cp/tau - l on scored candidates          (band)
  pikl        a = alpha, delta = beta * Q(cp) on scored candidates (band; Jacob et al. 2022)
  cond_logit  delta = w . [cp, cploss, rank, is_best, scored]      (band x tc; Regan-Haworth form)
  engine_bet  delta = beta * is_best                               (band x tc)

  SIDECAR=sf_sidecar OUT_DIR=... python rebuttal/baselines_rb.py
"""
import json, os, sys, time

import numpy as np, torch

sys.path.insert(0, "rebuttal")
from train_rb import Loader, files, log, OUT, SIDECAR, HI3K_SUFFIX

torch.manual_seed(0)
BANDS = [2500, 2600, 2700, 2800, 2900, 3000]
KMAX = 224  # padded off-candidate legal moves (chess max legal = 218)


def feats(D):
    """Per-row tensors for the residual form (the prior's logits exactly as Matilda's eval
    uses them: fp16 cache widened to fp32)."""
    ml = torch.from_numpy(D["maia_logits"]).float(); lm = torch.from_numpy(D["legal_mask"]).bool()
    N = len(ml)
    ci = torch.from_numpy(D["cand_idx"]).long(); cv = torch.from_numpy(D["cand_valid"]).bool() & (ci >= 0)
    ci = ci.clamp(min=0)
    cl = ml.gather(1, ci)
    iscand = torch.zeros_like(lm); iscand.scatter_(1, ci, cv)
    off = ml.masked_fill(~(lm & ~iscand), -1e4)  # finite pad: a * pad must keep a finite gradient
    k = min(KMAX, int((lm & ~iscand).sum(1).max()))
    off = off.topk(k, 1).values
    off = torch.cat([off, torch.full((N, KMAX - k), -1e4)], 1)
    tg = torch.from_numpy(D["target"]).long()
    slot = torch.where((ci == tg[:, None]) & cv, torch.arange(16).expand(N, 16), torch.full((N, 16), -1)).max(1).values
    tl = ml.gather(1, tg[:, None]).squeeze(1)
    cp = torch.from_numpy(D["sf_cp"]).float()
    scored = (cp > -32001) & torch.from_numpy(D["sf_valid"]).bool()[:, None] & cv
    cpz = torch.where(scored, cp, torch.zeros_like(cp))
    best = torch.where(scored, cpz, torch.full_like(cpz, -1e9)).max(1, keepdim=True).values
    rk = torch.from_numpy(D["sf_rank"]).float()
    s = scored.float()
    F = torch.stack([torch.clamp(cpz / 1000, -3, 3) * s, torch.clamp((best - cpz) / 500, 0, 4) * s,
                     rk / 16 * s, (rk == 1).float() * s, s], -1)          # (N,16,5)
    top1 = torch.zeros(N, 16); top1.scatter_(1, cl.masked_fill(~cv, -1e9).argmax(1, keepdim=True), 1.0)
    elo = torch.from_numpy(D["elo_self"]).float()
    band = torch.bucketize(elo, torch.tensor(BANDS[1:], dtype=torch.float32), right=True)
    rapid = torch.from_numpy((D["tc_base"] + 40 * D["tc_inc"]) >= 480).long()
    m3 = -tl + torch.logsumexp(ml.masked_fill(~lm, float("-inf")), 1)
    return dict(off=off.half(), cl=cl, cv=cv, slot=slot, tl=tl, F=F.half(), top1=top1.bool(),
                Q=(torch.sigmoid(cpz / 400 * np.log(10)) * s).half(), cpz=(cpz / 100).half(), s=scored,
                elo=elo, band=band, rapid=rapid, m3=m3)


def cat(parts):
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def nll(T, a, delta):
    """a: (N,) scale; delta: (N,16) candidate offsets."""
    c = a[:, None] * T["cl"] + delta
    c = c.masked_fill(~T["cv"], float("-inf"))
    lse = torch.logsumexp(torch.cat([a[:, None] * T["off"].float(), c], 1), 1)
    tgt = torch.where(T["slot"] >= 0, c.gather(1, T["slot"].clamp(min=0)[:, None]).squeeze(1), a * T["tl"])
    return lse - tgt


NB, NT = len(BANDS), 2
SPEC = {  # name: (n params, fn(theta, T) -> (a, delta))
    "temp": (1, lambda th, T: (torch.exp(th[0]).expand(len(T["tl"])), torch.zeros_like(T["cl"]))),
    "temp_band": (NB, lambda th, T: (torch.exp(th[T["band"]]), torch.zeros_like(T["cl"]))),
    "temp_ctx": (4, lambda th, T: (torch.exp(th[0] + th[1] * (T["elo"] - 2750) / 250 + th[2] * T["rapid"]
                                             + th[3] * (T["elo"] - 2750) / 250 * T["rapid"]), torch.zeros_like(T["cl"]))),
    "temp_top1": (2 * NB, lambda th, T: (torch.exp(th[T["band"]]), th[NB + T["band"]][:, None] * T["top1"])),
    "engine_only": (2 * NB, lambda th, T: (torch.ones_like(T["tl"]),
                    torch.where(T["s"], th[T["band"]][:, None] + torch.exp(th[NB + T["band"]])[:, None] * T["cpz"].float() - T["cl"], 0.0))),
    "pikl": (2 * NB, lambda th, T: (torch.exp(th[T["band"]]), th[NB + T["band"]][:, None] * T["Q"].float())),
    "cond_logit": (5 * NB * NT, lambda th, T: (torch.ones_like(T["tl"]),
                   (T["F"].float() * th.view(NB * NT, 5)[T["band"] * NT + T["rapid"]][:, None, :]).sum(-1))),
    "engine_bet": (NB * NT, lambda th, T: (torch.ones_like(T["tl"]),
                   th[T["band"] * NT + T["rapid"]][:, None] * T["F"][..., 3].float())),
}


def fit(name, T):
    n, fn = SPEC[name]
    th = torch.zeros(n, requires_grad=True)
    opt = torch.optim.LBFGS([th], lr=1, max_iter=200, tolerance_grad=1e-7, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nll(T, *fn(th, T)).mean() + 1e-5 * th.pow(2).sum()  # keeps empty cells at 0
        loss.backward()
        return loss
    opt.step(closure)
    return th.detach()


def main():
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    L = Loader()
    tr = files("hi2800_support") + files("hi3k_support" + HI3K_SUFFIX) + files("style_support")[::6] + files("base_extra")[::6]
    t0 = time.time()
    T = cat([feats(D) for D in L.groups(tr, SIDECAR, 2500)])
    log({"fit_rows": len(T["tl"]), "scored_rows": int(T["s"].any(1).sum()), "sidecar": SIDECAR,
         "load_min": round((time.time() - t0) / 60, 1)})
    params = {}
    for name in SPEC:
        t0 = time.time()
        params[name] = fit(name, T)
        log({"fit": name, "train_nll_gain_pct": round(float(100 * (T["m3"].mean() - nll(T, *SPEC[name][1](params[name], T)).mean()) / T["m3"].mean()), 3),
             "theta": [round(x, 4) for x in params[name].tolist()], "sec": round(time.time() - t0)})
    del T
    torch.save(params, f"{OUT}/params_{SIDECAR}.pt")
    for split in ("style_query", "hi2800_query", "hi3k_query"):
        cols = {k: [] for k in ["m3", "elo", "rapid", "shard", "row"] + list(SPEC)}
        fs = files(split + (HI3K_SUFFIX if split == "hi3k_query" else ""))
        for D in L.groups(fs, SIDECAR, None):
            T = feats(D)
            with torch.no_grad():
                for name in SPEC:
                    cols[name].append(nll(T, *SPEC[name][1](params[name], T)).numpy())
            for k in ("m3", "elo", "rapid"):
                cols[k].append(T[k].numpy())
            cols["shard"].append(D["shard"]); cols["row"].append(D["row"])
        c = {k: np.concatenate(v) for k, v in cols.items()}
        np.savez_compressed(f"{OUT}/base_{split}_{SIDECAR}.tmp.npz", shard_files=np.array([f.split("/")[-1] for f in fs]), **c)
        os.replace(f"{OUT}/base_{split}_{SIDECAR}.tmp.npz", f"{OUT}/base_{split}_{SIDECAR}.npz")
        out = {}
        for lo, hi in [(2500, 2800), (2800, 2900), (2900, 3000), (3000, 4000), (2800, 4000)]:
            mk = (c["elo"] >= lo) & (c["elo"] < hi)
            if mk.sum() > 200:
                out[f"{lo}-{hi}"] = {"n": int(mk.sum()), **{k: round(float(100 * (c["m3"][mk].mean() - c[k][mk].mean()) / c["m3"][mk].mean()), 3) for k in SPEC}}
        log({"eval": split, "sidecar": SIDECAR, **out})
    log({"done": True})


if __name__ == "__main__":
    main()
