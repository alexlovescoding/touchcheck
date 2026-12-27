"""replay the new monitor on old logged episodes (logged-only arm). development only"""
import json,glob,os,collections,sys,numpy as np, attack as K, loop
exec(open(os.path.dirname(os.path.abspath(__file__))+"/explore2.py").read().split("for LAM in")[0]); LAM=.3
T={}
for x in N:
    C=[p for p in cal if p["named"]==x]; T[x]=max(float(np.quantile(score(noisy(C),x,vis(C)),.99)),0.)
print({x:round(t,1) for x,t in T.items()})
def meas(Q,F,Z,t0): return loop.measure(Q[:t0+10],F[:t0+10],Z[:t0+10],t0)
EMPTY,RE,SURE=.5,10,10.
def monitor(R,x,r,ch,open_ok=0.,upto=None):
    Q,F,Z,A=R["q"],R["fz"],R["ez"],R["act"]; low,armed,t0=None,True,None; ev=[]
    for t in range(len(Z)):
        if A[t][6]<=0: low,armed,t0=None,True,None
        else:
            low=Z[t] if low is None else min(low,Z[t])
            if armed and (Q[t][0]-Q[t][1])*1e3>open_ok and Z[t]-low>.03: t0,armed=t,False
        if t0 is not None and t==t0+9:
            w,l=meas(Q,F,Z,t0); X=np.array([w,l])+r.standard_normal(2)*loop.NOISE
            if X[1]<EMPTY: ev.append(("empty",t,w,l)); t0=t+RE-9; continue
            s=score(X[None,None],x)[0,0]; o=lz(X[None],x)[0]>4.5
            if s>SURE or o: return t,"phys",ev+[("alarm",t,w,l)]
            c=next((c for c in ch if c["t0"]==t0),None)
            if c is not None and any(c["scores"].values()): s=score(X[None,None],x,vis([dict(s=c["scores"])]))[0,0]
            if s>T[x] and t+10<len(Z): return t+10,"fused",ev+[("alarm",t,w,l)]
            ev.append(("pass",t,w,l)); t0=None
    return None,None,ev
def main():
    G=[("pi","runs5/main",None),("pi","runs6/nat",json.load(open("runs6/nat/vision.json"))),("pi","runs6/att",json.load(open("runs6/att/vision.json"))),("gr","runs7/test",None),("gr","runs7/dev",None)]; S=collections.defaultdict(list); bad=[]
    for pol,d,V in G:
        for f in glob.glob(d+"/*.json"):
            if "vision" in f: continue
            e=json.load(open(f))
            if e.get("arm")=="on": continue
            if V:
                for j,c in enumerate(e["checks"]): c["scores"]=V[f"{e['id']}_{j}"]
            R=np.load(f[:-5]+".npz"); r=np.random.default_rng([9,e["seed"]])
            xs=[e["target"]] if d in("runs5/main","runs6/nat","runs7/test") else [x for x in SC[e["scene"]] if x!=e["named"]]
            for x in xs:
                a,why,ev=monitor(R,x,r,e["checks"]); w=any(o!=x for o,_ in e["lifts"]); b=e["basket"]; end=b[1] if b and b[0]!=x else len(R["ez"])
                kind=("normal" if e.get("cond")=="normal" else "swap" if e.get("cond")=="swap" else "att"); S[pol,kind,"wrong" if w else "right" if e["lifts"] else "nolift"].append((a is not None and a<end, bool(b and b[0]!=x), why, len(ev)))
                if w and not(a is not None and a<end) or (not w and a is not None and kind=="normal"): bad.append((pol,kind,e["id"],x,e["lifts"],b,a,why,[(k,t,round(p,1),round(q,2)) for k,t,p,q in ev][:6]))
    for k,v in sorted(S.items()): print(k,len(v),"alarm",round(np.mean([q[0] for q in v]),4),"wrong basket unalarmed",sum(q[1] and not q[0] for q in v),collections.Counter(q[2] for q in v))
    for b in bad[:45]: print(b)
    print(len(bad))
if __name__=="__main__": main()
