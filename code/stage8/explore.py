"""development only: old episodes. pools every check whose held object is known"""
import json, glob, os, collections, numpy as np, pickle
P=[]
def add(d, pol, vis=None):
    for f in glob.glob(d+"/*.json"):
        if os.path.basename(f)=="vision.json": continue
        e=json.load(open(f))
        for j,c in enumerate(e["checks"]):
            s=vis.get(f"{e['id']}_{j}") if vis else c["scores"]
            if s and not any(s.values()): s=None
            P.append(dict(pol=pol,d=d,arm=e.get("arm"),id=e["id"],scene=e["scene"],init=e["init"],named=e["named"],target=e["target"],cond=e.get("cond"),truth=c["truth"],w=c["width"],l=c["load"],s=s,t0=c["t0"],j=j,lifts=e["lifts"],basket=e["basket"],steps=e["steps"],stop=e.get("stop")))
add("runs5/main","pi")
for n in ("train","val","cal","dev"): add("runs6/"+n,"pi")
for n in ("nat","att"): add("runs6/"+n,"pi",json.load(open(f"runs6/{n}/vision.json")))
for n in ("cal","dev","test","att_recal"): add("runs7/"+n,"gr")
P=[p for p in P if p["arm"]!="on"]
pickle.dump(P,open("runs8_pool.pkl","wb")); print(len(P))
N=sorted({o for p in P for o in p["truth"]})
for o in N:
    for pol in("pi","gr"):
        q=[p for p in P if p["truth"]==[o] and p["pol"]==pol]; w=np.array([p["w"] for p in q]); l=np.array([p["l"] for p in q]); nn=[p for p in q if p["named"]==o]
        print(f"{o:18s}{pol} n={len(q):5d} named={len(nn):4d} w",np.percentile(w,[.5,2.5,10,50,90,97.5,99.5]).round(1),"l",np.percentile(l,[.5,2.5,50,97.5,99.5]).round(2))
E0=[p for p in P if not p["truth"]]; print("no object",len(E0),"load pct",np.percentile([p["l"] for p in E0],[.5,5,50,90,95,97,99,99.5]).round(2),"width",np.percentile([p["w"] for p in E0],[5,50,95]).round(1))
M=[p for p in P if len(p["truth"])>1];print("multi",len(M)); print("held with load<0.5",sum(p["l"]<.5 for p in P if p["truth"]), "of", sum(bool(p["truth"]) for p in P))
print("lifts wrongly with nothing at check, later wrong basket:",sum(bool(p["basket"]) for p in E0))
