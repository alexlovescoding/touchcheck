import pickle,re
import pandas as pd,numpy as np
from concurrent.futures import ThreadPoolExecutor
src=open('/tmp/w/code/ana.py').read().split("F0=feat(X,False)")[0]
exec(src)
Xs,ys,os_,ps=X[:,::2],y,o,p
def feat15(X,cut=7.6):
    F=[];fs=15
    for s in X:
        n=s.shape[1]-1;v=np.diff(s,axis=0)*fs;arm=v[:,:n];sp=np.linalg.norm(arm,axis=1);m=sp.mean()+1e-9
        a=np.diff(arm,axis=0)*fs;j=np.diff(a,axis=0)*fs
        f=[(sp<.05*sp.max()).mean(),(sp<.15*sp.max()).mean(),sp.std()/m,sp.max()/m,np.median(sp)/m,np.log(np.linalg.norm(a,axis=1).mean()/m+1e-6),np.log(np.linalg.norm(j,axis=1).mean()/m+1e-6)]
        fr=np.fft.rfftfreq(len(v),1/fs);w=np.hanning(len(v))[:,None];P=(np.abs(np.fft.rfft((arm-arm.mean(0))*w,axis=0))**2).sum(1);P/=P.sum()+1e-15
        B=[.2,1,2,3,5,7.6]
        for l,h in zip(B[:-1],B[1:]):
            if h<=cut:f.append(np.log(P[(fr>=l)&(fr<h)].sum()+1e-9))
        q=sp-sp.mean();ac=np.correlate(q,q,'full')[len(q)-1:];ac/=ac[0]+1e-12
        f+=list(ac[[1,2,3,4,6,10,15,25]])+[(np.diff(np.sign(arm),axis=0)!=0).mean(),((sp[1:-1]>sp[:-2])&(sp[1:-1]>sp[2:])).mean()]
        F.append(f)
    return np.nan_to_num(np.array(F))
def seg(x):
    c=[x[a:a+60] for a in range(0,len(x)-59,60)]
    return [s for s in c if np.ptp(s[:,:7],0).max()>np.radians(5)][:4]
D=[];H_=[]
for s,pol,z in pickle.load(open('data/ra.pkl','rb')):
    try:x=np.array([list(r['joint_position'])+[r['gripper_position'][0]] for r in z['data'].ravel()],float)
    except Exception:continue
    if x.ndim==2 and x.shape[1]==8 and np.isfinite(x).all():D+=[(c,pol,s) for c in seg(x)]
for n in('003','030','060'):
    d=pd.read_parquet(f'data/droid/{n}.parquet',columns=['observation.state.joint_position','observation.state.gripper_position','episode_index','collector_id','building'])
    for e,g in list(d.groupby('episode_index'))[:450]:
        gp=np.array([np.ravel(q)[0] for q in g['observation.state.gripper_position']]);x=np.c_[np.stack(g['observation.state.joint_position'].values),gp].astype(float)
        b=str(g['building'].iloc[0])+'|'+str(g['collector_id'].iloc[0]);H_+=[(c,'human',b) for c in seg(x)[:2]]
print('AI segs',len(D),'human segs',len(H_),'human operators/buildings',len({h[2] for h in H_}))
A=D+H_;Xd=np.stack([a[0] for a in A]);pd_=np.array([a[1] for a in A]);gd=np.array([a[2] for a in A]);yd=(pd_!='human').astype(int)
rad=np.array([np.ptp(s[:,:7]) for s in Xd]);print('repeat-frame share AI/human',[(np.abs(np.diff(Xd[yd==k][:,:,:7],axis=1)).max(2)==0).mean().round(3) for k in(1,0)],'mean speed',[np.linalg.norm(np.diff(Xd[yd==k][:,:,:7],axis=1)*15,axis=2).mean().round(3) for k in(1,0)])
so2=butter(4,3,fs=15,output='sos')
def lp(X,sc):return sosfiltfilt(so2,X+rng.uniform(-.5,.5,X.shape)*sc,axis=1)
def go(name,Xs,Xd,cut):
    Fs,Fd=feat15(Xs,cut),feat15(Xd,cut)
    rep(name+' small arms only, new owners',cv(Fs,y=ys,o=os_),ys,os_)
    rep(name+' train small arms -> test Franka',mk().fit(Fs,ys).predict_proba(Fd)[:,1],yd,gd)
    rep(name+' train Franka -> test small arms',mk().fit(Fd,yd).predict_proba(Fs)[:,1],ys,os_)
    rep(name+' Franka, new operators/sessions',cv(Fd,y=yd,o=gd),yd,gd)
    hg=np.array([hash(q)%2 for q in gd])
    for pol in['pi05_droid','pi0_droid','pi0_fast_droid','paligemma_diffusion_droid','paligemma_binning_droid']:
        te=((pd_==pol)|((yd==0)&(hg==0)));tr=(yd==0)&(hg==1)|((yd==1)&(pd_!=pol)&~np.isin(gd,list(set(gd[pd_==pol]))))
        print('  held-out',pol,round(auc(yd[te],mk().fit(Fd[tr],yd[tr]).predict_proba(Fd[te])[:,1]),3),'n AI',(pd_==pol).sum())
    for k,nm in((6,'jerk ratio'),(0,'pause')):print('  Franka',nm,'alone',round(auc(yd,Fd[:,k]),3))
go('full',Xs,Xd,7.6);go('3Hz',lp(Xs,1.),lp(Xd,.002),3.1)
