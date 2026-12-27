import pickle, numpy as np, collections, json, attack as K, loop
P=[p for p in pickle.load(open("runs8_pool.pkl","rb")) if len(p["truth"])==1]; N=K.N; SC=K.SC; TR=K.TR
rng=np.random.default_rng(1); D1=loop.detectors(); DR=40
def noisy(R): return np.array([[p["w"],p["l"]] for p in R])[None]+rng.standard_normal((DR,len(R),2))*loop.NOISE
fit=[p for p in P if p["init"]<30 and p["named"]==TR[p["scene"]] and p["truth"][0]==p["named"]]
print("fit",collections.Counter(p["named"] for p in fit))
H=1.2; GR=np.arange(-5,100,.1)
W,L={}, {}
for o in N:
    w=np.array([p["w"] for p in fit if p["named"]==o]); k=np.exp(-.5*((GR[:,None]-w)/H)**2).sum(1)/len(w)/H/2.5066; W[o]=.95*k+.05/85; l=np.array([p["l"] for p in fit if p["named"]==o]); L[o]=(l.mean(),max(.12,float(np.hypot(l.std(),.1))))
def logp(X):
    return np.stack([np.log(np.interp(X[...,0],GR,W[o]))-.5*((X[...,1]-L[o][0])/L[o][1])**2-np.log(L[o][1]) for o in N],-1)
def score(X,x,V=None):
    q=logp(X); i=N.index(x); 
    if V is not None: q=q+LAM*V
    o=np.delete(q,i,-1).max(-1); return o-q[...,i]
def lz(X,x): return abs(X[...,1]-L[x][0])/L[x][1]
LAM=1.
def vis(R):  # logits up to a constant from scores (score_n = best other - own)
    S=np.array([[p["s"][n] for n in N] for p in R]); m=S.min(1,keepdims=True); return np.where(S==m,0,-S)
ev=[p for p in P if p["init"]>=30 and p["s"]]; cal=[p for p in fit if p["s"]]
print("with vision: eval",len(ev),"cal",collections.Counter(p["named"] for p in cal))
for LAM in (.3,.6,1.):
  for q in (.98,.99):
    out=collections.defaultdict(list); T={}
    for x in N:
        C=[p for p in cal if p["named"]==x]; s=score(noisy(C),x,vis(C)); T[x]=max(float(np.quantile(s,q)),-2.)
    for pol in("pi","gr"):
        E=[p for p in ev if p["pol"]==pol]; fa=[];fs=[];mi=[];mo=[];fo=[];fso=[];wk=collections.Counter()
        for x in N:
            for kind,R in(("n",[p for p in E if p["truth"]==[x]==[p["named"]] and TR[p["scene"]]==x]),("s",[p for p in E if p["truth"]==[x]==[p["named"]] and TR[p["scene"]]!=x]),("w",[p for p in E if p["truth"]!=[x] and x in SC[p["scene"]]])):
                if not R: continue
                X=noisy(R); a=(score(X,x,vis(R))>T[x])|(lz(X,x)>4.5); d=X-D1[x]["phys"]["mu"]; o=(np.einsum("...i,ij,...j->...",d,np.array(D1[x]["phys"]["I"]),d)>D1[x]["combo"][0])|(np.array([p["s"][x] for p in R])>D1[x]["combo"][1])
                if kind=="n": fa.append(a.mean()); fo.append(o.mean())
                elif kind=="s": fs+=list(a.mean(0)); fso+=list(o.mean(0))
                else:
                    mi+=list(1-a.mean(0)); mo+=list(1-o.mean(0))
                    for p,z in zip(R,1-a.mean(0)): wk[x,p["truth"][0]]+=z
        print(f"lam{LAM} q{q} {pol} new: false {np.mean(fa):.4f} max {np.max(fa):.3f} afterswap {np.mean(fs):.4f} miss {np.mean(mi):.5f} | old: {np.mean(fo):.4f} {np.max(fo):.3f} {np.mean(fso):.4f} {np.mean(mo):.5f}",[(k,round(v,1)) for k,v in wk.most_common(4)])
    print({x:round(t,1) for x,t in T.items()})
