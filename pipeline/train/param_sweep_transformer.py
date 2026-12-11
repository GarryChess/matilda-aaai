"""Overnight transformer param sweep (Maia-3-only set-transformer base model).
Trains on a ~2M in-RAM subset of data/movehead_cache/all_m3 (logits kept fp16, cast
per-batch to avoid OOM), sweeps layers/heads/d_model/ffn/dropout/move-emb/logit-enc,
reports held-out full-vocab rel-NLL vs Maia-3 (overall + 2500-2800), saves best config."""
import glob, json, numpy as np, torch, torch.nn as nn
FD=4; N_SHARDS=100  # ~2M positions
files=sorted(glob.glob("data/movehead_cache/all_m3/*.npz"))[:N_SHARDS]
K=("maia_logits","maia_hidden","maia_importance","legal_mask","cand_idx","cand_logit","cand_valid","target","elo_self")
acc={k:[] for k in K}
for f in files:
    z=np.load(f,allow_pickle=True)
    for k in K: acc[k].append(z[k])
d={k:np.concatenate(v) for k,v in acc.items()}
N=len(d["target"]); print(f"loaded {N} from {len(files)} shards",flush=True)
# keep big arrays as-is (fp16 logits/hidden/importance, int8 mask); cast per-batch
ML=d["maia_logits"]; HID=d["maia_hidden"]; IMP=d["maia_importance"].reshape(N,-1); LM=d["legal_mask"]
CI=torch.tensor(d["cand_idx"]).long().clamp(min=0); VAL=torch.tensor(d["cand_valid"],dtype=torch.float32)
cl=torch.tensor(d["cand_logit"],dtype=torch.float32); TG=torch.tensor(d["target"]).long(); elo=d["elo_self"]
clm=cl.masked_fill(VAL==0,-1e9)
m3rank=torch.zeros_like(cl); m3rank.scatter_(1,clm.argsort(1,descending=True),torch.arange(16).float().expand(N,16))
m3gap=(clm.max(1,keepdim=True).values-cl)*VAL
TOK=torch.stack([cl/8,m3rank/16,m3gap/8,(m3rank==0).float()*VAL],-1)  # (N,16,4)
idx=np.arange(N); np.random.RandomState(0).shuffle(idx); te=idx[-30000:]; pool=idx[:-30000]
def batch(ixs):  # cast the fp16/int8 big arrays to float32 per batch
    return (torch.tensor(ML[ixs].astype(np.float32)), torch.tensor(HID[ixs].astype(np.float32)),
            torch.tensor(IMP[ixs].astype(np.float32)), torch.tensor(LM[ixs].astype(np.float32)))
hnorm=lambda h: h/(h.norm(dim=1,keepdim=True)+1e-6)

class TX(nn.Module):
    def __init__(s,L=2,H=128,heads=4,ff=256,drop=0.1,emb=32,le=128):
        super().__init__()
        s.le=nn.Sequential(nn.Linear(4352,256),nn.GELU(),nn.Dropout(drop),nn.Linear(256,le),nn.GELU())
        s.ae=nn.Sequential(nn.Linear(64,64),nn.GELU()); s.he=nn.Sequential(nn.Linear(512,128),nn.GELU(),nn.Dropout(drop))
        s.ct=nn.Linear(le+64+128,H); s.me=nn.Embedding(4352,emb); nn.init.normal_(s.me.weight,std=.02)
        s.tp=nn.Linear(FD+emb,H)
        s.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(H,heads,ff,dropout=drop,batch_first=True,activation="gelu"),L)
        s.dl=nn.Linear(H,1); nn.init.zeros_(s.dl.weight); nn.init.zeros_(s.dl.bias)
    def forward(s,mlb,hb,ib,lmb,cib,tokb,vb):
        ct=s.ct(torch.cat([s.le(mlb),s.ae(ib),s.he(hnorm(hb))],-1)).unsqueeze(1)
        cand=s.tp(torch.cat([tokb,s.me(cib)*vb.unsqueeze(-1)],-1))
        pad=torch.cat([torch.zeros(len(mlb),1),(vb==0).float()],1).bool()
        o=s.enc(torch.cat([ct,cand],1),src_key_padding_mask=pad); delta=s.dl(o[:,1:]).squeeze(-1)*vb
        resid=torch.zeros_like(mlb); resid.scatter_add_(1,cib,delta)
        return torch.log_softmax(mlb+resid+torch.clamp(torch.log(lmb),min=-1e9),-1)

def maia_nll(ixs):
    mlb,_,_,lmb=batch(ixs)
    lp=torch.log_softmax(mlb+torch.clamp(torch.log(lmb),min=-1e9),-1); return (-lp.gather(1,TG[ixs][:,None]).squeeze(1)).numpy()
def evalm(m,ixs):
    outs=[]
    for i in range(0,len(ixs),2048):
        b=ixs[i:i+2048]; mlb,hb,ib,lmb=batch(b)
        lp=m(mlb,hb,ib,lmb,CI[b],TOK[b],VAL[b]); outs.append((-lp.gather(1,TG[b][:,None]).squeeze(1)).detach())
    return torch.cat(outs).numpy()
def run(cfg,ntr=None,epochs=6):
    ntr=ntr or len(pool); torch.manual_seed(0); m=TX(**cfg)
    P=sum(p.numel() for p in m.parameters()); opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=1e-4)
    trN=pool[:ntr].copy(); rng=np.random.RandomState(1); best=-9
    for ep in range(epochs):
        m.train(); rng.shuffle(trN)
        for i in range(0,len(trN),256):
            b=trN[i:i+256]; mlb,hb,ib,lmb=batch(b)
            lp=m(mlb,hb,ib,lmb,CI[b],TOK[b],VAL[b]); loss=(-lp.gather(1,TG[b][:,None]).squeeze(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if ep>=epochs-3:
            m.eval()
            with torch.no_grad(): mb=maia_nll(te); oo=evalm(m,te)
            r=100*(mb.mean()-oo.mean())/mb.mean()
            if r>best: best=r; bmb,boo=mb,oo
    hi=(elo[te]>=2500)&(elo[te]<2800)
    return best,(100*(bmb[hi].mean()-boo[hi].mean())/bmb[hi].mean() if hi.sum()>30 else float('nan')),P

CFGS={
 "base L2 D128 h4 ff256":dict(),
 "L4":dict(L=4), "L6":dict(L=6),
 "D256":dict(H=256), "D256 L4":dict(H=256,L=4),
 "h8":dict(heads=8), "ff512":dict(ff=512),
 "emb64":dict(emb=64), "le256":dict(le=256),
 "drop.2":dict(drop=0.2),
 "BIG L4 D256 h8 ff512 emb64 le256":dict(L=4,H=256,heads=8,ff=512,emb=64,le=256),
 "BIG L6 D256 h8 ff512":dict(L=6,H=256,heads=8,ff=512),
}
res={}
for name,cfg in CFGS.items():
    try:
        o,h,P=run(cfg); res[name]=dict(overall=round(o,2),hi=round(h,1),params=P,cfg=cfg)
        print(f"  {name:34s}: overall={o:+.2f}%  2500-2800={h:+.1f}%  params={P/1e6:.2f}M",flush=True)
    except Exception as e:
        print(f"  {name}: FAILED {repr(e)[:150]}",flush=True)
best=max(res,key=lambda k:res[k]["overall"])
print(f"\nBEST: {best} = {res[best]['overall']:+.2f}%",flush=True)
json.dump({"results":res,"best":best},open("data/movehead_cache/all_m3_sweep.json","w"),indent=2)
print("DONE")
