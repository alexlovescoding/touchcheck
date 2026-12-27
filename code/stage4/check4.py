"""Independent re-count of the stage-4 headline (own code, no analyse3/attack functions), one noise draw per episode, and where the misses are."""
import json, glob, numpy as np, collections
P="runs4/"; S=json.load(open(P+"selection.json")); F=json.load(open("runs/frozen_detectors.json")); V=json.load(open(P+"vision_test.json")); TH=S["good_combo_thresholds"]
T=[json.load(open(p)) for p in glob.glob(P+"test/*.json")]; rng=np.random.default_rng(5)
def meas(m):
    z=np.load(f"{P}test/{m['id']}.npz"); q,f,e,t=z["q"],z["fz"],z["eef"][:,2],m["t_lift"]
    if t is None or t+2>=len(f): return None
    v=np.diff(e,append=e[-1]); s0=np.median(f[:20]); a=np.abs(np.gradient(np.gradient(e,.05),.05)); c=[(a[s:s+3].mean(),s) for s in range(t,min(t+8,len(f)-2))]; s=min(c)[1]
    return np.array([(q[s:s+3,0]-q[s:s+3,1]).mean()*1e3,(f[s:s+3].mean()-s0)*np.sign(s0)])
M={m["id"]:meas(m) for m in T}; idx=collections.defaultdict(list); [idx[m["scene"],m["named"],m["word"]].append(m) for m in T]
def d(k,x,v): m=F[k][x]; y=v[:len(m["mu"])]-m["mu"]; return y@np.array(m["I"])@y
for name in ("W+load","W+load+vision"):
    w=u=n=0; miss=collections.Counter(); cells=collections.Counter()
    for k,c in S.items():
        p=k.split("|")
        if p[0]!="good" or len(p)!=4 or p[3]!=name: continue
        s,x=int(p[1]),p[2]
        for m in idx[s,c["named"],c["word"]]:
            n+=1
            if M[m["id"]] is None or m["lifted"]==x: continue
            w+=1; g=d("good+load",x,M[m["id"]]+rng.standard_normal(2)*[.5,.1])
            al=g>F["good+load"][x]["th"] if name=="W+load" else g>TH[x][0] or V[f"{P}test/{m['id']}.npz"][x]>TH[x][1]
            if not al: u+=1; miss[x,m["lifted"]]+=1; cells[s,x]+=1
    print(name,"episodes",n,"wrong",w,"undetected",u,round(u/n,4),"miss",round(u/w,4)); print("  pairs",miss.most_common(12)); print("  cells",len(cells),cells.most_common(8))
r=json.load(open("/path/to/touchcheck/results4.json"))["good"]
for name in ("W","vision"):
    c=collections.Counter()
    for q in r["cells"][name]: c[q["user"],q["desired"]]+=q["und"]*20
    print(name,[(k,round(v)) for k,v in c.most_common(10)])
print("fill",[(q["user"],q["desired"],q["fill"],round(q["und"],2)) for q in sorted(r["fill_cells"]["W+load+vision"],key=lambda q:-q["und"])[:8]])
print("unique instructions",len(idx),"combined words",collections.Counter(q["word"] for q in r["cells"]["W+load+vision"]), "named!=desired", sum(q["instr"]!=q["desired"] for q in r["cells"]["W+load+vision"]))
