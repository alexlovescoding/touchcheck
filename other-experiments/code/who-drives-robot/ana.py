import pandas as pd,numpy as np,collections,json,sys,hashlib
from scipy.signal import butter,sosfiltfilt
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score as auc
R=pd.read_pickle('/tmp/w/data/recs.pkl')
print('episodes',len(R),'owners',len({r['o'] for r in R}),collections.Counter(r['pol'] for r in R),'fps',collections.Counter(r['fps'] for r in R).most_common(4))
rng=np.random.default_rng(0)
seen=set();S=[]
dup=0
for r in R:
    if r['fps']!=30:continue
    x=np.asarray(r['x'],float)
    if x.ndim!=2 or x.shape[1]!=6 or not np.isfinite(x).all():continue
    h=hashlib.md5(x.tobytes()).hexdigest()
    if h in seen:dup+=1;continue
    seen.add(h)
    c=[]
    for a in range(0,len(x)-119,120):
        s=x[a:a+120]
        if np.ptp(s[:,:5],0).max()>5:c.append(s)
    for s in c[:4]:S.append((r['o'],r['i'],r['y'],r['pol'],s))
# keep owners with both classes, balance per owner
by=collections.defaultdict(lambda:{0:[],1:[]})
for s in S:by[s[0]][s[2]].append(s)
D=[]
for o,d in by.items():
    n=min(len(d[0]),len(d[1]),40)
    if n<4:continue
    for y in(0,1):
        for j in rng.permutation(len(d[y]))[:n]:D.append(d[y][j])
o=np.array([d[0] for d in D]);y=np.array([d[2] for d in D]);p=np.array([d[3] for d in D]);X=np.stack([d[4] for d in D])
print('dups dropped',dup,'segments',len(D),'owners',len(set(o)),collections.Counter(p))
sos=butter(4,5,fs=30,output='sos');sos1=butter(2,1.0,fs=30,output='sos')
B=[0.2,1,2,3,5,8,12,15.1]
def feat(X,free=True,hi=True):
    F=[]
    for s in X:
        v=np.diff(s,axis=0)*30;arm=v[:,:5];sp=np.linalg.norm(arm,axis=1);m=sp.mean()+1e-6
        a=np.diff(arm,axis=0)*30;j=np.diff(a,axis=0)*30;f=[]
        f+=[ (sp<.05*sp.max()).mean(),(sp<.15*sp.max()).mean(),sp.std()/m,sp.max()/m,np.median(sp)/m]
        f+=[np.log(np.linalg.norm(a,axis=1).mean()/m+1e-6),np.log(np.linalg.norm(j,axis=1).mean()/m+1e-6)]
        fr=np.fft.rfftfreq(len(v),1/30);w=np.hanning(len(v))[:,None]
        P=(np.abs(np.fft.rfft((arm-arm.mean(0))*w,axis=0))**2).sum(1);P/=P.sum()+1e-12
        for l,h in zip(B[:-1],B[1:]):
            if hi or h<=5:f.append(np.log(P[(fr>=l)&(fr<h)].sum()+1e-9))
        q=sp-sp.mean();ac=np.correlate(q,q,'full')[len(q)-1:];ac/=ac[0]+1e-9
        f+=list(ac[[1,2,3,5,8,12,20,30,50]])
        sd=arm.std(0);f+=list(np.sort(sd/(sd.sum()+1e-9)))
        f+=[(np.diff(np.sign(arm),axis=0)!=0).mean(),((sp[1:-1]>sp[:-2])&(sp[1:-1]>sp[2:])).mean()]
        g=v[:,5];f+=[(np.abs(g)<1e-3).mean() if hi else (np.abs(g)<.05*np.abs(g).max()+1e-9).mean(),np.abs(g).max()/(np.abs(g).mean()+1e-6)]
        if not free:f+=[m,sp.max(),np.abs(g).mean()]
        F.append(f)
    return np.nan_to_num(np.array(F))
mk=lambda:H(max_iter=200,learning_rate=.06,max_leaf_nodes=15,l2_regularization=1,random_state=0)
def cv(Ftr,Fte=None,y=y,o=o):
    Fte=Ftr if Fte is None else Fte;s=np.zeros(len(y))
    for a,b in GroupKFold(5).split(Ftr,y,o):s[b]=mk().fit(Ftr[a],y[a]).predict_proba(Fte[b])[:,1]
    return s
def rep(n,s,y=y,o=o):
    U=np.unique(o);ix={u:np.flatnonzero(o==u) for u in U};bs=[]
    for _ in range(300):
        i=np.concatenate([ix[u] for u in rng.choice(U,len(U))]);bs.append(auc(y[i],s[i]))
    per=[auc(y[ix[u]],s[ix[u]]) for u in U if len(set(y[ix[u]]))==2]
    print(f"{n:42s} AUC {auc(y,s):.3f} [{np.percentile(bs,2.5):.3f},{np.percentile(bs,97.5):.3f}] median per-owner {np.median(per):.3f}, owners<0.6: {np.mean(np.array(per)<.6):.0%}",flush=True)
F0=feat(X,False);F=feat(X)
rep('A all features, new owners',cv(F0));sA=cv(F);rep('A scale-free features',sA)
for n,k in[('mean speed only',-3),('pause fraction only',0),('jerk ratio only',6)]:
    s=F0[:,k];s=s if auc(y,s)>.5 else -s;rep('D '+n,s)
    rep('D '+n+' (fitted)',cv(F0[:,[k]]))
for pol in['act','smolvla','pi0','diffusion','groot']:
    te=(p==pol);ow=set(o[te])
    if te.sum()<20:print('B',pol,'too few',te.sum());continue
    # held-out policy: train on other owners without that policy; test on its segments + same owners' human segments
    T=np.array([(q in ow) for q in o])&(te|(y==0));tr=np.array([q not in ow for q in o])&~te
    c=mk().fit(F[tr],y[tr]);rep(f'B hold out {pol} ({len(ow)} owners)',c.predict_proba(F[T])[:,1],y[T],o[T])
dith=X+rng.uniform(-.5,.5,X.shape);LP=sosfiltfilt(sos,dith,axis=1);G=feat(LP,hi=False)
sp=np.array([np.linalg.norm(np.diff(s[:,:5],axis=0)*30,axis=1).mean() for s in LP])
keep=[]
for u in np.unique(o):
    a=list(np.flatnonzero((o==u)&(y==0)));b=list(np.flatnonzero((o==u)&(y==1)))
    for i in a:
        if not b:break
        k=min(b,key=lambda q:abs(np.log(sp[q]/sp[i])))
        if abs(np.log(sp[k]/sp[i]))<.15:keep+=[i,k];b.remove(k)
keep=np.array(keep)
sC=cv(G);rep('C dithered + 5Hz low-pass',sC);print('speed-matched n',len(keep))
rep('C + speed matched',cv(G[keep],y=y[keep],o=o[keep]),y[keep],o[keep])
def evade(M,Ftr,ff,n):
    Z=M.copy();Z[y==0]=sosfiltfilt(sos1,M[y==0],axis=1);rep(n,cv(Ftr,ff(Z)))
evade(X,F,feat,'E human smoothed 1Hz, full features')
evade(LP,G,lambda z:feat(z,hi=False),'E human smoothed 1Hz, C features')
pd.to_pickle((o,y,p,sA,sC),'/tmp/w/scores.pkl')
