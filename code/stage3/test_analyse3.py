"""Code check on made-up data (not a result): python test_analyse3.py TMPDIR"""
import sys, json, numpy as np, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import analyse3 as A
S=sys.argv[1]; rng=np.random.default_rng(0)
O={f"o{i}":(20+5*(i//2),.1+.05*i) for i in range(8)}     # pairs share a width, so load must help
def mk(d,i,user,act,init):
    os.makedirs(d,exist_ok=True); T=80; t=60; w,m=O[act]
    fz=-(0.7*9.81+np.where(np.arange(T)>50,m*9.81,0))+rng.normal(0,.02,T)
    q=np.full(T,w/2000)+rng.normal(0,.0001,T); touch=np.zeros((T,8),bool); touch[45:,0]=1
    eef=np.c_[np.zeros((T,2)),np.linspace(0,.2,T)]
    np.savez(f"{d}/{i}.npz",q=np.c_[q,-q],fz=fz,eef=eef,touch=touch)
    json.dump(dict(target=user,lifted=act,init=init,t_lift=t,success=user==act,true_mass={k:v[1] for k,v in O.items()}),open(f"{d}/{i}.json","w"))
n=0
for k in O:
    for init in range(50): mk(S+"/c",n,k,k,init); n+=1
n=0
for k in O:
    for j in O:
        if j!=k:
            for r in range(2): mk(S+"/w",n,k,j,r); n+=1
V={f"{S}/{d}/{i}.npz":0 for d in "cw" for i in range(400)}
o,_,_=A.run(S+"/c",S+"/w",V); g=o["good"]
print({k:o[k] for k in ("swap_outcome","load_error_noise_free_N","gates")}); print({k:{a:b for a,b in g[k].items() if a!="fa_by_object"} for k in ("W","W+load","gain_load","vision","W+load+vision","success_test")}); print(g["hardest"][:3])
