import pickle,sys,collections,re
import numpy as np
src=open('/tmp/w/code/ana.py').read()
exec(src[:src.index("R=pd.read_pickle")]);rng=np.random.default_rng(0)
exec(src[src.index("B=[0.2"):src.index("F0=feat(X,False)")].replace("(o,y,p","(o,y,p"),globals()) if False else None
V=pickle.load(open('/tmp/w/data/vid.pkl','rb'))
by=collections.defaultdict(lambda:([],[]))
for v in V:by[v['o']][v['y']].append(v)
D=[]
for o_,d in by.items():
    n=min(len(d[0]),len(d[1]))
    if n<2:continue
    for k in(0,1):D+=[d[k][j] for j in rng.permutation(len(d[k]))[:n]]
o=np.array([d['o'] for d in D]);y=np.array([d['y'] for d in D]);p=np.array([d['pol'] for d in D])
print('accounts',len(set(o)),'segments',len(D),'per class',(y==0).sum(),collections.Counter(p),'cams',collections.Counter(d['cam'].split('.')[-1] for d in D).most_common(6))
a=src.index("B=[0.2");b=src.index("F0=feat(X,False)");exec(src[a:b])
def vf(Z):
    F=[]
    for z in Z:
        ch=z[:,:24]*30;ch=ch-ch.mean(0)*0;amp=z[:,24]
        def tf(sp,arm):
            m=sp.mean()+1e-6;a=np.diff(arm,axis=0);j=np.diff(a,axis=0)
            f=[(sp<.05*sp.max()).mean(),(sp<.15*sp.max()).mean(),sp.std()/m,sp.max()/m,np.median(sp)/m,np.log(np.linalg.norm(a,axis=1).mean()/m+1e-6),np.log(np.linalg.norm(j,axis=1).mean()/m+1e-6)]
            fr=np.fft.rfftfreq(len(arm),1/30);w=np.hanning(len(arm))[:,None];P=(np.abs(np.fft.rfft((arm-arm.mean(0))*w,axis=0))**2).sum(1);P/=P.sum()+1e-12
            f+=[np.log(P[(fr>=l)&(fr<h)].sum()+1e-9) for l,h in zip(B[:-1],B[1:])]
            q=sp-sp.mean();ac=np.correlate(q,q,'full')[len(q)-1:];ac/=ac[0]+1e-9
            return f+list(ac[[1,2,3,5,8,12,20,30,50]])+[(np.diff(np.sign(arm),axis=0)!=0).mean(),((sp[1:-1]>sp[:-2])&(sp[1:-1]>sp[2:])).mean()]
        nz=np.linalg.norm(ch,axis=1)
        F.append(tf(nz,ch)+tf(amp,amp[:,None])+tf(z[:,26],z[:,26][:,None])+[(z[:,26]<.02*np.median(z[:,26])+1e-3).mean()])
    return np.nan_to_num(np.array(F))
FV=vf([d['flow'] for d in D]);FP=vf([d['flowp'] for d in D]);J=feat(np.stack([d['x'] for d in D]))
cod={c:i for i,c in enumerate(sorted({d['meta'][2] for d in D}))}
ST=np.array([list(d['stat'])+[d['meta'][0],d['meta'][1],cod[d['meta'][2]]] for d in D])
sv=cv(FV);rep('V1 video, unseen accounts',sv);sp_=cv(FP);rep('V3 phone-style video, unseen accounts',sp_)
rep('V4 shortcut control (first frame + file)',cv(ST));rep('ceiling: joint records, same segments',cv(J))
def hold(F,n):
    for pol in['act','smolvla','pi0','diffusion','groot']:
        te=p==pol;ow=set(o[te])
        if len(ow)<5:print(n,pol,'too few accounts',len(ow));continue
        inn=np.array([q in ow for q in o]);T=inn&(te|(y==0));tr=~inn&~te
        rep(f'{n} hold out {pol} ({len(ow)} accounts)',mk().fit(F[tr],y[tr]).predict_proba(F[T])[:,1],y[T],o[T])
hold(FV,'V2');hold(FP,'V2-phone')
for k,nm in((6,'jerk of motion'),(-1,'frozen frames')):
    s=FV[:,k];s=s if auc(y,s)>.5 else -s;rep('single: '+nm,s)
