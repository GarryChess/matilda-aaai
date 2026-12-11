"""Style token on the FROZEN TC-base (base_h8_tc). Same recipe as train_style_token
(32-d embedding -> zero-init proj -> +context token; embedding-dropout 0.1; only
{spe, spp} train), but the base is TC-conditioned and trained on this distribution,
so base gain and identity gain should stack. Eval per epoch on query: base vs
+generic vs +personal, overall / per Elo band / per time class.

Usage: .venv/bin/python train/train_style_token_tc.py [epochs] [style_dim]
Saves data/movehead_cache/checkpoints/base/style_token_tc_v1.pt
"""
import glob, json, sys, numpy as np, torch
for _d in ("lib", "train", "eval"): sys.path.insert(0, _d)
from train_base_tc import TXTC, tensors, load, to, dev, BUF

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 4
SDIM = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 32
EMB_DROP = 0.10
BASE_CKPT = "data/movehead_cache/checkpoints/base/base_h8_tc.pt"


def main():
    manifest = json.load(open("data/positions/style_players_tc.json"))
    P = max(v["id"] for v in manifest["players"].values() if v["id"] > 0)
    sup = sorted(glob.glob("data/movehead_cache/style_support/*.npz"))
    qry = sorted(glob.glob("data/movehead_cache/style_query/*.npz"))
    print(f"dev={dev} P={P} sdim={SDIM} support={len(sup)} query={len(qry)}", flush=True)
    m = TXTC(heads=8, sdim=SDIM, n_players=P).to(dev)
    sd = {k: v for k, v in torch.load(BASE_CKPT, map_location=dev).items() if not k.startswith("sp")}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith("sp") for k in missing), (missing, unexpected)
    for n_, p_ in m.named_parameters():
        p_.requires_grad = n_.startswith("sp")
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    print(f"trainable={sum(p.numel() for p in m.parameters() if p.requires_grad)/1e6:.2f}M", flush=True)

    def evaluate():
        m.eval(); accs = {k: [] for k in ("base", "generic", "personal")}
        tops = {k: [] for k in ("base", "generic", "personal")}; elos = []; tcs = []; tis = []
        with torch.no_grad():
            for qf in range(0, len(qry), BUF):
                T = tensors(load(qry[qf:qf+BUF]))
                for i in range(0, len(T["tg"]), 1024):
                    b = to(T, slice(i, i+1024))
                    for name, kw in (("base", dict(pid=None, style=False)),
                                     ("generic", dict(pid=torch.zeros_like(b["pid"]), style=True)),
                                     ("personal", dict(pid=b["pid"], style=True))):
                        lp = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], **kw)
                        accs[name].append((-lp.gather(1, b["tg"][:, None])).squeeze(1).cpu())
                        tops[name].append((lp.argmax(1) == b["tg"]).cpu())
                elos.append(T["elo"]); tcs.append(T["tc_base"]); tis.append(T["tc_inc"]); del T
        v = {k: torch.cat(x).numpy() for k, x in accs.items()}
        a = {k: torch.cat(x).numpy() for k, x in tops.items()}
        el = np.concatenate(elos); tb = np.concatenate(tcs); ti = np.concatenate(tis)
        r = lambda a_, b_, mk: float(100*(v[a_][mk].mean()-v[b_][mk].mean())/v[a_][mk].mean())
        allm = np.ones(len(el), bool); blitz = (tb + 40*ti) < 480  # Lichess duration rule
        out = {"identity_overall": r("generic", "personal", allm),
               "generic_vs_base": r("base", "generic", allm),
               "identity_blitz": r("generic", "personal", blitz),
               "identity_rapid": r("generic", "personal", ~blitz),
               "top1": {k: float(a[k].mean()) for k in a},
               "ppl": {k: float(np.exp(v[k].mean())) for k in v},
               "identity_top1_pp": float(100*(a["personal"].mean()-a["generic"].mean())),
               "identity_top1_pp_blitz": float(100*(a["personal"][blitz].mean()-a["generic"][blitz].mean())),
               "identity_top1_pp_rapid": float(100*(a["personal"][~blitz].mean()-a["generic"][~blitz].mean()))}
        for lo, hi in [(2500, 2600), (2600, 2700), (2700, 2800), (2800, 4000)]:
            mk = (el >= lo) & (el < hi)
            if mk.sum() > 200:
                out[f"identity_{lo}-{hi}"] = r("generic", "personal", mk)
        return out

    rng = np.random.RandomState(0)
    for ep in range(EPOCHS):
        order = sup.copy(); rng.shuffle(order); m.train()
        for bstart in range(0, len(order), BUF):
            B = tensors(load(order[bstart:bstart+BUF])); n = len(B["tg"])
            idx = np.arange(n); rng.shuffle(idx)
            for i in range(0, n, 256):
                b = to(B, idx[i:i+256])
                pid = b["pid"]
                if EMB_DROP > 0:
                    pid = pid*(torch.rand_like(pid, dtype=torch.float32) > EMB_DROP).long()
                lp = m(b["ml"], b["hid"], b["imp"], b["lm"], b["ci"], b["tok"], b["val"], b["tcf"], pid=pid)
                loss = (-lp.gather(1, b["tg"][:, None]).squeeze(1)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            del B
        print(f"[style_tc ep {ep+1}] {json.dumps(evaluate())}", flush=True)
    torch.save({"state_dict": {k: v for k, v in m.state_dict().items() if k.startswith("sp")},
                "sdim": SDIM, "n_players": P, "base": BASE_CKPT},
               "data/movehead_cache/checkpoints/base/style_token_tc_v1.pt")
    print("STYLE_TC DONE", flush=True)


if __name__ == "__main__":
    main()
