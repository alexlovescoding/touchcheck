# timing-artefact check: resample each path by distance travelled, so recording stalls/uneven clocks cannot matter
src=open('/tmp/w/code/droid.py').read().split("def go(")[0];exec(src)
def geo(X,n):
    F=[];keep=[]
    for k,s in enumerate(X):
        a=s[:,:n];L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(a,axis=0),axis=1))]
        f=[]
        for N in(16,32,48):
            u=np.linspace(0,L[-1],N);z=np.stack([np.interp(u,L+np.arange(len(L))*1e-9,a[:,q]) for q in range(n)],1)
            d=np.diff(z,axis=0);d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-12;c=np.arccos(np.clip((d[1:]*d[:-1]).sum(1),-1,1))
            f+=[c.mean(),np.median(c),c.max(),np.quantile(c,.8),(c>1).mean()]
        f+=[np.linalg.norm(a[-1]-a[0])/(L[-1]+1e-12)];F.append(f)
    return np.nan_to_num(np.array(F))
# +-0.5 unit dither on small arms / 0.002 rad on Franka, then 3 Hz low-pass also tried
for nm,A_,B_ in(('raw',Xs,Xd),('3Hz',lp(Xs,1.),lp(Xd,.002))):
    Gs,Gd=geo(A_,5),geo(B_,7)
    rep('path shape only, small arms, '+nm,cv(Gs,y=ys,o=os_),ys,os_)
    s=cv(Gd,y=yd,o=gd);print('path shape only, Franka',nm,round(auc(yd,s),3))
    print('  small->Franka',round(auc(yd,mk().fit(Gs,ys).predict_proba(Gd)[:,1]),3))
# do AI jumps come at a fixed period (chunk seams)?
for pol in['human','pi0_droid','pi05_droid','pi0_fast_droid','paligemma_diffusion_droid']:
    Q=[]
    for s in Xd[pd_==pol]:
        a=np.linalg.norm(np.diff(s[:,:7],2,axis=0),axis=1);a=(a-a.mean())/(a.std()+1e-12);Q.append([np.mean(a[l:]*a[:-l]) for l in range(1,17)])
    print(pol,np.mean(Q,0).round(2))
