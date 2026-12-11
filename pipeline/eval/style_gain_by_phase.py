"""Decompose the V2-E7 style-token gain on the query split by game phase and ply band.
Answers: is the personalization gain opening-repertoire memorization, or does player
identity help in middlegames/endgames too? Writes data/movehead_cache/style_gain_slices.json.
"""
import glob, json, numpy as np, torch
import sys
for _d in ("lib", "train", "eval"): sys.path.insert(0, _d)
from train_style_token import TXStyle, tensors, load, BASE_CFG, BASE_CKPT  # reuse defs

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
ck = torch.load("data/movehead_cache/checkpoints/legacy_14M/style_token_v1.pt", map_location=dev)
m = TXStyle(**BASE_CFG, sdim=ck["sdim"], n_players=ck["n_players"]).to(dev)
m.load_state_dict(torch.load(BASE_CKPT, map_location=dev), strict=False)
m.load_state_dict(ck["state_dict"], strict=False)
m.eval()

KEYS_EXTRA = ("phase", "ply")
qry = sorted(glob.glob("data/movehead_cache/style_query/*.npz"))
base_nll, sty_nll, phases, plys = [], [], [], []
with torch.no_grad():
    for qf in range(0, len(qry), 60):
        fs = qry[qf:qf + 60]
        d = load(fs)
        ext = {k: np.concatenate([np.load(f)[k] for f in fs]) for k in KEYS_EXTRA}
        T = tensors(d)
        for i in range(0, len(T["tg"]), 1024):
            ix = slice(i, i + 1024)
            b = {k: (v[ix].to(dev) if torch.is_tensor(v) else v) for k, v in T.items()}
            for style, acc in ((False, base_nll), (True, sty_nll)):
                lp = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], pid=b["pid"], style=style)
                acc.append((-lp.gather(1, b["tg"][:, None]).squeeze(1)).cpu())
        phases.append(ext["phase"]); plys.append(ext["ply"])
bn = torch.cat(base_nll).numpy(); sn = torch.cat(sty_nll).numpy()
ph = np.concatenate(phases); pl = np.concatenate(plys)
r = lambda mk: float(100 * (bn[mk].mean() - sn[mk].mean()) / bn[mk].mean())
out = {"overall": r(np.ones(len(bn), bool)), "n": int(len(bn))}
for pid_, name in ((0, "opening"), (1, "middlegame"), (2, "endgame")):
    mk = ph == pid_
    out[f"phase_{name}"] = {"gain_pct": r(mk), "n": int(mk.sum())}
for lo, hi in ((0, 10), (10, 20), (20, 40), (40, 80), (80, 400)):
    mk = (pl >= lo) & (pl < hi)
    if mk.sum() > 500:
        out[f"ply_{lo}-{hi}"] = {"gain_pct": r(mk), "n": int(mk.sum())}
print(json.dumps(out, indent=1))
json.dump(out, open("data/movehead_cache/style_gain_slices.json", "w"), indent=1)
