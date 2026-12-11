"""V2-E7: train a per-player style token on the FROZEN v2 base (base_h8_14M).

score path: the 32-d player embedding s_p is projected (zero-init) and ADDED to the
context token z0, so style modulates the re-ranking through attention. Untrained
== frozen base exactly. Only {embedding table, projection} train. id 0 = generic
player (also what held-out players get); embedding-dropout makes id 0 meaningful.

Data: data/movehead_cache/style_{support,query,heldout}/ npz shards (featurized
with player_id) + data/positions/style_players.json manifest.

Usage: .venv/bin/python train/train_style_token.py [epochs] [style_dim]
Reports, per epoch on the query split: frozen-base NLL vs base+style NLL
(overall, by Elo band), i.e. the marginal value of player identity.
"""
import glob, json, sys, numpy as np, torch, torch.nn as nn

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
SDIM = int(sys.argv[2]) if len(sys.argv) > 2 else 32
EMB_DROP = 0.10  # prob of replacing pid with 0 (generic) during training
BUF = 60
FD = 4
BASE_CKPT = "data/movehead_cache/checkpoints/legacy_14M/base_h8_14M.pt"
BASE_CFG = {"heads": 8}

KEYS = ("maia_logits","maia_hidden","maia_importance","legal_mask","cand_idx","cand_logit","cand_valid","target","elo_self","player_id")

def load(fs):
    acc={k:[] for k in KEYS}
    for f in fs:
        z=np.load(f,allow_pickle=True)
        for k in KEYS: acc[k].append(z[k])
    return {k:np.concatenate(v) for k,v in acc.items()}

def tensors(d):
    N=len(d["target"])
    cl=torch.tensor(d["cand_logit"],dtype=torch.float32); val=torch.tensor(d["cand_valid"],dtype=torch.float32)
    ci=torch.tensor(d["cand_idx"]).long().clamp(min=0); clm=cl.masked_fill(val==0,-1e9)
    m3r=torch.zeros_like(cl); m3r.scatter_(1,clm.argsort(1,descending=True),torch.arange(16).float().expand(N,16))
    m3g=(clm.max(1,keepdim=True).values-cl)*val
    tok=torch.stack([cl/8,m3r/16,m3g/8,(m3r==0).float()*val],-1)
    return dict(ml=torch.tensor(d["maia_logits"],dtype=torch.float32),
                hid=torch.tensor(d["maia_hidden"],dtype=torch.float32),
                imp=torch.tensor(d["maia_importance"],dtype=torch.float32).reshape(N,-1),
                lm=torch.tensor(d["legal_mask"],dtype=torch.float32),
                ci=ci,tok=tok,val=val,tg=torch.tensor(d["target"]).long(),
                pid=torch.tensor(d["player_id"]).long().clamp(min=0),  # heldout/-1 -> generic 0
                elo=d["elo_self"])

class TXStyle(nn.Module):
    def __init__(s,L=2,H=128,heads=4,ff=256,drop=0.1,emb=32,le=128,sdim=32,n_players=1):
        super().__init__()
        s.le=nn.Sequential(nn.Linear(4352,256),nn.GELU(),nn.Dropout(drop),nn.Linear(256,le),nn.GELU())
        s.ae=nn.Sequential(nn.Linear(64,64),nn.GELU()); s.he=nn.Sequential(nn.Linear(512,128),nn.GELU(),nn.Dropout(drop))
        s.ct=nn.Linear(le+64+128,H); s.me=nn.Embedding(4352,emb); nn.init.normal_(s.me.weight,std=.02)
        s.tp=nn.Linear(FD+emb,H)
        s.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(H,heads,ff,dropout=drop,batch_first=True,activation="gelu"),L,enable_nested_tensor=False)
        s.dl=nn.Linear(H,1); nn.init.zeros_(s.dl.weight); nn.init.zeros_(s.dl.bias)
        # --- style head (the only trained part) ---
        s.spe=nn.Embedding(n_players+1,sdim); nn.init.normal_(s.spe.weight,std=.02)
        s.spp=nn.Linear(sdim,H); nn.init.zeros_(s.spp.weight); nn.init.zeros_(s.spp.bias)  # zero-init: untrained == base
    def forward(s,mlb,hb,ib,lmb,cib,tokb,vb,pid=None,style=True):
        hb=hb/(hb.norm(dim=1,keepdim=True)+1e-6)
        ct=s.ct(torch.cat([s.le(mlb),s.ae(ib),s.he(hb)],-1))
        if style and pid is not None:
            ct=ct+s.spp(s.spe(pid))
        ct=ct.unsqueeze(1)
        cand=s.tp(torch.cat([tokb,s.me(cib)*vb.unsqueeze(-1)],-1))
        pad=torch.cat([torch.zeros(len(mlb),1,device=mlb.device),(vb==0).float()],1).bool()
        o=s.enc(torch.cat([ct,cand],1),src_key_padding_mask=pad); delta=s.dl(o[:,1:]).squeeze(-1)*vb
        resid=torch.zeros_like(mlb); resid.scatter_add_(1,cib,delta)
        return torch.log_softmax(mlb+resid+torch.clamp(torch.log(lmb),min=-1e9),-1)

def to(b,ix): return {k:(v[ix].to(dev) if torch.is_tensor(v) else v) for k,v in b.items()}

def main():  # guarded: importing this module for its defs must not launch a training run
    manifest = json.load(open("data/positions/style_players.json"))
    P = max(v["id"] for v in manifest["players"].values() if v["id"] > 0)
    sup_files = sorted(glob.glob("data/movehead_cache/style_support/*.npz"))
    qry_files = sorted(glob.glob("data/movehead_cache/style_query/*.npz"))
    print(f"dev={dev} P={P} sdim={SDIM} support shards={len(sup_files)} query shards={len(qry_files)}", flush=True)
    m=TXStyle(**BASE_CFG,sdim=SDIM,n_players=P).to(dev)
    missing,unexpected=m.load_state_dict(torch.load(BASE_CKPT,map_location=dev),strict=False)
    assert not unexpected and all(k.startswith("sp") for k in missing), (missing,unexpected)
    for n_,p_ in m.named_parameters(): p_.requires_grad = n_.startswith("sp")
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=1e-3,weight_decay=1e-4)
    print(f"trainable={sum(p.numel() for p in m.parameters() if p.requires_grad)/1e6:.2f}M of {sum(p.numel() for p in m.parameters())/1e6:.2f}M", flush=True)

    def evaluate():
        m.eval()
        base_nll=[]; sty_nll=[]; elos=[]
        with torch.no_grad():
            for qf in range(0,len(qry_files),BUF):
                T=tensors(load(qry_files[qf:qf+BUF]))
                for i in range(0,len(T["tg"]),1024):
                    ix=slice(i,i+1024); b=to(T,ix)
                    for style,acc in ((False,base_nll),(True,sty_nll)):
                        lp=m(b["ml"],b["hid"],b["imp"],b["lm"],b["ci"],b["tok"],b["val"],pid=b["pid"],style=style)
                        acc.append((-lp.gather(1,b["tg"][:,None]).squeeze(1)).cpu())
                elos.append(T["elo"]); del T
        bn=torch.cat(base_nll).numpy(); sn=torch.cat(sty_nll).numpy(); el=np.concatenate(elos)
        r=lambda mk: float(100*(bn[mk].mean()-sn[mk].mean())/bn[mk].mean())
        res={"style_gain_overall_pct": r(np.ones(len(bn),bool)),
             "base_nll": float(bn.mean()), "style_nll": float(sn.mean())}
        for lo,hi in [(2500,2600),(2600,2700),(2700,2800),(2800,4000)]:
            mk=(el>=lo)&(el<hi)
            if mk.sum()>200: res[f"{lo}-{hi}"]=r(mk)
        return res

    rng=np.random.RandomState(0)
    for ep in range(EPOCHS):
        order=sup_files.copy(); rng.shuffle(order); m.train()
        for bstart in range(0,len(order),BUF):
            B=tensors(load(order[bstart:bstart+BUF])); n=len(B["tg"])
            idx=np.arange(n); rng.shuffle(idx)
            for i in range(0,n,256):
                ix=idx[i:i+256]; b=to(B,ix)
                pid=b["pid"]
                if EMB_DROP>0:
                    pid=pid*(torch.rand_like(pid,dtype=torch.float32)>EMB_DROP).long()
                lp=m(b["ml"],b["hid"],b["imp"],b["lm"],b["ci"],b["tok"],b["val"],pid=pid)
                loss=(-lp.gather(1,b["tg"][:,None]).squeeze(1)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            del B
        ev=evaluate()
        print(f"[ep {ep+1}] {json.dumps(ev)}", flush=True)
    torch.save({"state_dict":{k:v for k,v in m.state_dict().items() if k.startswith("sp")},
                "sdim":SDIM,"n_players":P,"base":BASE_CKPT},
               "data/movehead_cache/checkpoints/legacy_14M/style_token_v1.pt")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
