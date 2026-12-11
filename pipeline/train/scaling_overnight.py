"""V2-E4 overnight: per-config scaling laws for the set-transformer base.
Grid = 5 configs x {200k, 1M, 5M} (+ bonus: h8/BIG at full 14M last — safe to cut).
Ordered size-first so a partial night still yields complete rows. Same fixed
train subset per size (seeded), same held-out test (last 30 shards) as the 14M run.
Appends one JSON line per completed run to data/movehead_cache/scaling_laws.jsonl.
"""
import glob, json, time, numpy as np, torch, torch.nn as nn

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
FD = 4
BUF = 60
OUT = "data/movehead_cache/scaling_laws.jsonl"

files = sorted(glob.glob("data/movehead_cache/all_m3/*.npz"))
test_files, train_pool = files[-30:], files[:-30]
np.random.RandomState(123).shuffle(train_pool)  # fixed subset order for all configs
print(f"dev={dev} | pool={len(train_pool)} test={len(test_files)}", flush=True)

KEYS = ("maia_logits","maia_hidden","maia_importance","legal_mask","cand_idx","cand_logit","cand_valid","target","elo_self")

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
                ci=ci,tok=tok,val=val,tg=torch.tensor(d["target"]).long(),elo=d["elo_self"])

class TX(nn.Module):
    def __init__(s,L=2,H=128,heads=4,ff=256,drop=0.1,emb=32,le=128):
        super().__init__()
        s.le=nn.Sequential(nn.Linear(4352,256),nn.GELU(),nn.Dropout(drop),nn.Linear(256,le),nn.GELU())
        s.ae=nn.Sequential(nn.Linear(64,64),nn.GELU()); s.he=nn.Sequential(nn.Linear(512,128),nn.GELU(),nn.Dropout(drop))
        s.ct=nn.Linear(le+64+128,H); s.me=nn.Embedding(4352,emb); nn.init.normal_(s.me.weight,std=.02)
        s.tp=nn.Linear(FD+emb,H)
        # enable_nested_tensor=False: MPS lacks aten::_nested_tensor_from_mask_left_aligned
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

TE=tensors(load(test_files)); elo=TE["elo"]
def to(b,ix): return {k:(v[ix].to(dev) if torch.is_tensor(v) else v) for k,v in b.items()}

def evaluate(m):
    m.eval(); mb=[]; oo=[]
    with torch.no_grad():
        for i in range(0,len(TE["tg"]),1024):
            ix=slice(i,i+1024); b=to(TE,ix)
            base=torch.log_softmax(b["ml"]+torch.clamp(torch.log(b["lm"]),min=-1e9),-1)
            mb.append((-base.gather(1,b["tg"][:,None]).squeeze(1)).cpu())
            lp=m(b["ml"],b["hid"],b["imp"],b["lm"],b["ci"],b["tok"],b["val"])
            oo.append((-lp.gather(1,b["tg"][:,None]).squeeze(1)).cpu())
    mb=torch.cat(mb).numpy(); oo=torch.cat(oo).numpy()
    r=lambda mk: float(100*(mb[mk].mean()-oo[mk].mean())/mb[mk].mean())  # float(): json-safe (float32 crashed the 500k sweep dump)
    res={"overall": r(np.ones(len(mb),bool))}
    for lo,hi in [(2000,2400),(2400,2600),(2600,2800),(2800,4000)]:
        mk=(elo>=lo)&(elo<hi)
        if mk.sum()>50: res[f"{lo}-{hi}"]=r(mk)
    return res

def train_one(name,cfg,n_shards,epochs):
    rng=np.random.RandomState(0)
    sub=train_pool[:n_shards]
    m=TX(**cfg).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=1e-4)
    params=sum(p.numel() for p in m.parameters())/1e6
    t0=time.time()
    print(f"== {name} shards={n_shards} (~{n_shards*5}k) ep={epochs} params={params:.2f}M", flush=True)
    per_ep=[]
    for ep in range(epochs):
        order=sub.copy(); rng.shuffle(order)
        for bstart in range(0,len(order),BUF):
            B=tensors(load(order[bstart:bstart+BUF])); n=len(B["tg"])
            idx=np.arange(n); rng.shuffle(idx); m.train()
            for i in range(0,n,256):
                ix=idx[i:i+256]; b=to(B,ix)
                lp=m(b["ml"],b["hid"],b["imp"],b["lm"],b["ci"],b["tok"],b["val"])
                loss=(-lp.gather(1,b["tg"][:,None]).squeeze(1)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            del B
        ev=evaluate(m); per_ep.append(ev)
        print(f"  [{name} {n_shards}sh ep{ep+1}] {ev}", flush=True)
    best=max(per_ep,key=lambda e:e["overall"])
    row={"config":name,"cfg":cfg,"shards":n_shards,"positions":n_shards*5000,"epochs":epochs,
         "params_m":params,"final":per_ep[-1],"best":best,"per_epoch":per_ep,"minutes":(time.time()-t0)/60}
    with open(OUT,"a") as f: f.write(json.dumps(row)+"\n")
    if n_shards>=2000:  # keep full-data checkpoints; small runs aren't worth the disk
        torch.save(m.state_dict(), f"data/movehead_cache/base_{name}_14M.pt")
    return row

CONFIGS=[("emb64",{"emb":64}),("h8",{"heads":8}),("base",{}),
         ("D256_L4",{"H":256,"L":4}),("BIG_L6_D256",{"L":6,"H":256,"heads":8,"ff":512})]
GRID=[(40,6),(200,6),(1000,4)]          # 200k, 1M, 5M — size-first so partial night = complete rows
BONUS=[("h8",{"heads":8},len(train_pool),4),   # full 14M: does the runner-up match emb64?
       ("BIG_L6_D256",{"L":6,"H":256,"heads":8,"ff":512},len(train_pool),4)]  # does BIG overtake at 14M?

done=set()
try:
    for line in open(OUT):
        r=json.loads(line); done.add((r["config"],r["shards"]))
except FileNotFoundError:
    pass

for n_shards,epochs in GRID:
    for name,cfg in CONFIGS:
        if (name,n_shards) in done: print(f"skip {name}/{n_shards} (done)",flush=True); continue
        try: train_one(name,cfg,n_shards,epochs)
        except Exception as e: print(f"FAILED {name}/{n_shards}: {e}",flush=True)
for name,cfg,n_shards,epochs in BONUS:
    if (name,n_shards) in done: continue
    try: train_one(name,cfg,n_shards,epochs)
    except Exception as e: print(f"FAILED {name}/{n_shards}: {e}",flush=True)
print("ALL DONE", flush=True)
