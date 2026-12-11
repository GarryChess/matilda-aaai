"""Streaming trainer for the base set-transformer on the FULL 14M (all_m3), on MPS/GPU
(doesn't fight the CPU Stockfish confirm). Buffers shards from disk, trains, swaps -> uses
all 14M without holding 197GB in RAM. Reports full-vocab rel-NLL vs Maia-3 by Elo per epoch.
Config = winning 'emb64' by default. Held-out test = last 30 shards (150k)."""
import sys, glob, json, numpy as np, torch, torch.nn as nn
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
CFG = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {"emb": 64}
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
BUF = 60  # shards per buffer (~300k positions)
FD = 4
files = sorted(glob.glob("data/movehead_cache/all_m3/*.npz"))
test_files, train_files = files[-30:], files[:-30]
print(f"dev={dev} cfg={CFG} epochs={EPOCHS} | train shards={len(train_files)} test shards={len(test_files)}", flush=True)
KEYS = ("maia_logits","maia_hidden","maia_importance","legal_mask","cand_idx","cand_logit","cand_valid","target","elo_self")

def load(fs):
    acc={k:[] for k in KEYS}
    for f in fs:
        z=np.load(f,allow_pickle=True)
        for k in KEYS: acc[k].append(z[k])
    return {k:np.concatenate(v) for k,v in acc.items()}

def tensors(d):  # build per-buffer tensors on CPU (moved to dev per batch)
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
                ci=ci,tok=tok,val=val,tg=torch.tensor(d["target"]).long(),elo=d["elo_self"])

class TX(nn.Module):
    def __init__(s,L=2,H=128,heads=4,ff=256,drop=0.1,emb=32,le=128):
        super().__init__()
        s.le=nn.Sequential(nn.Linear(4352,256),nn.GELU(),nn.Dropout(drop),nn.Linear(256,le),nn.GELU())
        s.ae=nn.Sequential(nn.Linear(64,64),nn.GELU()); s.he=nn.Sequential(nn.Linear(512,128),nn.GELU(),nn.Dropout(drop))
        s.ct=nn.Linear(le+64+128,H); s.me=nn.Embedding(4352,emb); nn.init.normal_(s.me.weight,std=.02)
        s.tp=nn.Linear(FD+emb,H)
        # enable_nested_tensor=False: the nested-tensor fast path hits an op MPS doesn't implement
        # (aten::_nested_tensor_from_mask_left_aligned) when a batch's padding mask isn't left-aligned
        s.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(H,heads,ff,dropout=drop,batch_first=True,activation="gelu"),L,enable_nested_tensor=False)
        s.dl=nn.Linear(H,1); nn.init.zeros_(s.dl.weight); nn.init.zeros_(s.dl.bias)
    def forward(s,mlb,hb,ib,lmb,cib,tokb,vb):
        hb=hb/(hb.norm(dim=1,keepdim=True)+1e-6)
        ct=s.ct(torch.cat([s.le(mlb),s.ae(ib),s.he(hb)],-1)).unsqueeze(1)
        cand=s.tp(torch.cat([tokb,s.me(cib)*vb.unsqueeze(-1)],-1))
        pad=torch.cat([torch.zeros(len(mlb),1,device=mlb.device),(vb==0).float()],1).bool()
        o=s.enc(torch.cat([ct,cand],1),src_key_padding_mask=pad); delta=s.dl(o[:,1:]).squeeze(-1)*vb
        resid=torch.zeros_like(mlb); resid.scatter_add_(1,cib,delta)
        return torch.log_softmax(mlb+resid+torch.clamp(torch.log(lmb),min=-1e9),-1)

m=TX(**CFG).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=1e-4)
print(f"params={sum(p.numel() for p in m.parameters())/1e6:.2f}M",flush=True)
TE=tensors(load(test_files)); elo=TE["elo"]
def to(b,ix): return {k:(v[ix].to(dev) if torch.is_tensor(v) else v) for k,v in b.items()}
def evaluate():
    m.eval(); mb=[]; oo=[]
    with torch.no_grad():
        for i in range(0,len(TE["tg"]),1024):
            ix=slice(i,i+1024); b=to(TE,ix)
            base=torch.log_softmax(b["ml"]+torch.clamp(torch.log(b["lm"]),min=-1e9),-1)
            mb.append((-base.gather(1,b["tg"][:,None]).squeeze(1)).cpu())
            lp=m(b["ml"],b["hid"],b["imp"],b["lm"],b["ci"],b["tok"],b["val"])
            oo.append((-lp.gather(1,b["tg"][:,None]).squeeze(1)).cpu())
    mb=torch.cat(mb).numpy(); oo=torch.cat(oo).numpy()
    r=lambda mk: 100*(mb[mk].mean()-oo[mk].mean())/mb[mk].mean()
    out=f"overall={r(np.ones(len(mb),bool)):+.2f}%"
    for lo,hi in [(2000,2400),(2400,2600),(2600,2800),(2800,4000)]:
        mk=(elo>=lo)&(elo<hi)
        if mk.sum()>50: out+=f"  {lo}-{hi}={r(mk):+.1f}%"
    return out
rng=np.random.RandomState(0)
for ep in range(EPOCHS):
    order=train_files.copy(); rng.shuffle(order); seen=0
    for bstart in range(0,len(order),BUF):
        B=tensors(load(order[bstart:bstart+BUF])); n=len(B["tg"]); seen+=n
        idx=np.arange(n); rng.shuffle(idx); m.train()
        for i in range(0,n,256):
            ix=idx[i:i+256]; b=to(B,ix)
            lp=m(b["ml"],b["hid"],b["imp"],b["lm"],b["ci"],b["tok"],b["val"])
            loss=(-lp.gather(1,b["tg"][:,None]).squeeze(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        del B
        if bstart % (BUF*10) == 0: print(f"  ep{ep} seen~{seen//1000}k ...", flush=True)
    print(f"[ep {ep+1}] {evaluate()}", flush=True)
torch.save(m.state_dict(), "data/movehead_cache/checkpoints/legacy_14M/base_emb64_14M.pt")
print("DONE", flush=True)
