"""Per-Elo-band eval of base_h8_tc + style_token_tc on query: Maia-3 / base / +generic /
+personal, NLL + top-1, bands to 3000+. Writes data/movehead_cache/band_eval.json."""
import glob, json, sys, numpy as np, torch
for _d in ("lib", "train", "eval"): sys.path.insert(0, _d)
from train_base_tc import TXTC, tensors, load, to, dev, BUF

ck = torch.load("data/movehead_cache/checkpoints/base/style_token_tc_v1.pt", map_location=dev)
m = TXTC(heads=8, sdim=ck["sdim"], n_players=ck["n_players"]).to(dev)
sd = {k: v for k, v in torch.load("data/movehead_cache/checkpoints/base/base_h8_tc.pt", map_location=dev).items() if not k.startswith("sp")}
m.load_state_dict(sd, strict=False); m.load_state_dict(ck["state_dict"], strict=False); m.eval()
qry = sorted(glob.glob("data/movehead_cache/style_query/*.npz"))
nll = {k: [] for k in ("maia3", "base", "generic", "personal")}
top = {k: [] for k in nll}; elos = []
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
                nll[k].append((-lp.gather(1,b["tg"][:,None])).squeeze(1).cpu())
                top[k].append((lp.argmax(1)==b["tg"]).cpu())
        elos.append(T["elo"]); del T
v = {k: torch.cat(x).numpy() for k,x in nll.items()}
a = {k: torch.cat(x).numpy() for k,x in top.items()}
el = np.concatenate(elos)
out = {}
for lo, hi in [(2500,2600),(2600,2700),(2700,2800),(2800,2900),(2900,3000),(3000,4000),(2500,4000)]:
    mk = (el>=lo)&(el<hi)
    if mk.sum() < 200: continue
    r = lambda k: round(float(100*(v["maia3"][mk].mean()-v[k][mk].mean())/v["maia3"][mk].mean()),3)
    out[f"{lo}-{hi}"] = {"n": int(mk.sum()), "maia3_nll": round(float(v["maia3"][mk].mean()),4),
        "base_vs_m3_pct": r("base"), "personal_vs_m3_pct": r("personal"),
        "identity_pct": round(float(100*(v["generic"][mk].mean()-v["personal"][mk].mean())/v["generic"][mk].mean()),3),
        "top1_m3": round(float(a["maia3"][mk].mean()),4), "top1_personal": round(float(a["personal"][mk].mean()),4)}
print(json.dumps(out, indent=1))
json.dump(out, open("data/movehead_cache/band_eval.json","w"), indent=1)
