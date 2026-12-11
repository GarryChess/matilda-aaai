"""V2-E6 (E8 money-figure re-run, v2 base): Maia-3 -> base -> base+style on identical
held-out decisions, full-legal-move scoring, top-1 + NLL by Elo band.

Two eval sets:
  query   - later-in-time decisions of TRAINED players (style tier uses their real id)
  heldout - decisions of players NEVER trained (style tier falls back to generic id 0;
            tests graceful degradation: expect style ~= base here)

Writes data/movehead_cache/e8_v2_results.json with per-band n/top1/nll per method.
(Maia-2 tier deferred: its logits aren't in this pipeline; add via maia2 pkg subsample.)
"""
import glob, json, numpy as np, torch
import sys
for _d in ("lib", "train", "eval"): sys.path.insert(0, _d)
from train_style_token import TXStyle, tensors, load, BASE_CFG, BASE_CKPT

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
ck = torch.load("data/movehead_cache/checkpoints/legacy_14M/style_token_v1.pt", map_location=dev)
m = TXStyle(**BASE_CFG, sdim=ck["sdim"], n_players=ck["n_players"]).to(dev)
m.load_state_dict(torch.load(BASE_CKPT, map_location=dev), strict=False)
m.load_state_dict(ck["state_dict"], strict=False)
m.eval()

BANDS = [(2500, 2600), (2600, 2700), (2700, 2800), (2800, 4000)]

def eval_set(files, label):
    stats = {meth: {} for meth in ("maia3", "base", "base+style")}
    nll = {k: [] for k in stats}; top1 = {k: [] for k in stats}; elos = []
    with torch.no_grad():
        for qf in range(0, len(files), 60):
            T = tensors(load(files[qf:qf + 60]))
            for i in range(0, len(T["tg"]), 1024):
                ix = slice(i, i + 1024)
                b = {k: (v[ix].to(dev) if torch.is_tensor(v) else v) for k, v in T.items()}
                lp3 = torch.log_softmax(b["ml"] + torch.clamp(torch.log(b["lm"]), min=-1e9), -1)
                outs = {"maia3": lp3,
                        "base": m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], pid=b["pid"], style=False),
                        "base+style": m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], pid=b["pid"], style=True)}
                for k, lp in outs.items():
                    nll[k].append((-lp.gather(1, b["tg"][:, None]).squeeze(1)).cpu())
                    top1[k].append((lp.argmax(1) == b["tg"]).cpu())
            elos.append(T["elo"]); del T
    el = np.concatenate(elos)
    out = {}
    for k in nll:
        nl = torch.cat(nll[k]).numpy(); t1 = torch.cat(top1[k]).numpy()
        rows = {"overall": {"n": int(len(nl)), "nll": float(nl.mean()), "top1": float(t1.mean())}}
        for lo, hi in BANDS:
            mk = (el >= lo) & (el < hi)
            if mk.sum() > 200:
                rows[f"{lo}-{hi}"] = {"n": int(mk.sum()), "nll": float(nl[mk].mean()), "top1": float(t1[mk].mean())}
        out[k] = rows
    print(label, json.dumps({k: v["overall"] for k, v in out.items()}), flush=True)
    return out

res = {"query_trained_players": eval_set(sorted(glob.glob("data/movehead_cache/style_query/*.npz")), "query"),
       "heldout_players_generic_token": eval_set(sorted(glob.glob("data/movehead_cache/style_heldout/*.npz")), "heldout")}
json.dump(res, open("data/movehead_cache/e8_v2_results.json", "w"), indent=1)
print("DONE", flush=True)
