"""Per-Elo-band eval of base_hi + style_token_hi on style_query + hi2800_query
(SF sidecars where annotated — incl. wave-3a GM eval rows): Maia-3 / base /
+generic / +personal, NLL + top-1, bands to 3000+, blitz/rapid split.
Writes data/movehead_cache/band_eval_hi.json.
Env overrides: BASE_CKPT, STYLE_CKPT, OUT_JSON (for evaluating other
checkpoint pairs, e.g. Elite + style_token_3k, without clobbering the
canonical artifact)."""
import glob, json, os, sys, numpy as np, torch
for _d in ("lib", "train", "eval"): sys.path.insert(0, _d)
from train_base_tc import TXTC, dev, BUF
from train_sf_smoke import FD_BASE, FD_SF
from train_style_token_hi import tensors, load, to
import torch.nn as nn

hi_manifest = json.load(open("data/positions/hi2800_manifest.json"))
STYLE_CKPT = os.environ.get("STYLE_CKPT", "data/movehead_cache/checkpoints/base_hi/style_token_hi.pt")
BASE_CKPT = os.environ.get("BASE_CKPT", "data/movehead_cache/checkpoints/base_hi/base_hi.pt")
OUT_JSON = os.environ.get("OUT_JSON", "data/movehead_cache/band_eval_hi.json")
ck = torch.load(STYLE_CKPT, map_location=dev)
m = TXTC(heads=8, sdim=ck["sdim"], n_players=ck["n_players"])
m.tp = nn.Linear(FD_BASE + FD_SF + 32, m.tp.out_features)
m = m.to(dev)
sd = {k: v for k, v in torch.load(BASE_CKPT, map_location=dev).items() if not k.startswith("sp")}
m.load_state_dict(sd, strict=False)
m.load_state_dict(ck["state_dict"], strict=False)
m.eval()

qry = sorted(glob.glob("data/movehead_cache/style_query/*.npz")) + \
      sorted(glob.glob("data/movehead_cache/hi2800_query/*.npz"))
nll = {k: [] for k in ("maia3", "base", "generic", "personal")}
top = {k: [] for k in nll}; elos = []; tcs = []; tis = []; sfv = []
with torch.no_grad():
    for qf in range(0, len(qry), BUF):
        T = tensors(load(qry[qf:qf+BUF]))
        for i in range(0, len(T["tg"]), 1024):
            b = to(T, slice(i, i+1024))
            lp3 = torch.log_softmax(b["ml"] + torch.clamp(torch.log(b["lm"]), min=-1e9), -1)
            outs = {"maia3": lp3,
                    "base": m(b["ml"],b["hid"],b["imp"],b["lm"],b["ci"],b["tok"],b["val"],b["tcf"],pid=None,style=False),
                    "generic": m(b["ml"],b["hid"],b["imp"],b["lm"],b["ci"],b["tok"],b["val"],b["tcf"],pid=torch.zeros_like(b["pid"]),style=True),
                    "personal": m(b["ml"],b["hid"],b["imp"],b["lm"],b["ci"],b["tok"],b["val"],b["tcf"],pid=b["pid"],style=True)}
            for k, lp in outs.items():
                nll[k].append((-lp.gather(1, b["tg"][:, None])).squeeze(1).cpu())
                top[k].append((lp.argmax(1) == b["tg"]).cpu())
        elos.append(T["elo"]); tcs.append(T["tc_base"]); tis.append(T["tc_inc"])
        sfv.append(np.asarray(T["sf_valid"]) if "sf_valid" in T else np.zeros(len(T["elo"]), np.int8))
        del T

v = {k: torch.cat(x).numpy() for k, x in nll.items()}
a = {k: torch.cat(x).numpy() for k, x in top.items()}
el = np.concatenate(elos); tb = np.concatenate(tcs); ti = np.concatenate(tis)
sv = np.concatenate(sfv)
blitz = (tb + 40 * ti) < 480

def block(mk):
    n = int(mk.sum())
    if n == 0:
        return {"n": 0}
    o = {"n": n, "maia3_nll": round(float(v["maia3"][mk].mean()), 4),
         "sf_cov": round(float(sv[mk].mean()), 3)}
    for k in ("base", "generic", "personal"):
        o[f"{k}_vs_m3_pct"] = round(float(100*(v["maia3"][mk].mean()-v[k][mk].mean())/v["maia3"][mk].mean()), 3)
    o["identity_pct"] = round(float(100*(v["generic"][mk].mean()-v["personal"][mk].mean())/v["generic"][mk].mean()), 3)
    o["top1_m3"] = round(float(a["maia3"][mk].mean()), 4)
    o["top1_base"] = round(float(a["base"][mk].mean()), 4)
    o["top1_personal"] = round(float(a["personal"][mk].mean()), 4)
    return o

out = {}
for lo, hi in [(2500,2600),(2600,2700),(2700,2800),(2800,2900),(2900,3000),(3000,4000),(2500,4000)]:
    mk = (el >= lo) & (el < hi)
    out[f"{lo}-{hi}"] = block(mk)
    out[f"{lo}-{hi}_blitz"] = block(mk & blitz)
    out[f"{lo}-{hi}_rapid"] = block(mk & ~blitz)
import hashlib as _hl, os as _os
_ex_p = "data/movehead_cache/exclusions.json"
_prov = {"exclusions": None, "base_ckpt": BASE_CKPT, "style_ckpt": STYLE_CKPT}
if _os.path.exists(_ex_p) and _os.environ.get("INCLUDE_BOTS") != "1":
    _ex = json.load(open(_ex_p))
    _prov["exclusions"] = {"n_pids": len(_ex["bad_pids"]),
        "sha1": _hl.sha1(json.dumps(_ex["bad_pids"]).encode()).hexdigest()[:12]}
out["_provenance"] = _prov
json.dump(out, open(OUT_JSON, "w"), indent=1)
print(json.dumps({k: o for k, o in out.items() if not (k.endswith("_blitz") or k.endswith("_rapid"))}, indent=1))
print("BAND_EVAL_HI DONE", flush=True)
