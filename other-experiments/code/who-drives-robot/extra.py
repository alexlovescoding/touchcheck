# exploratory, chosen AFTER seeing round 1
import io,contextlib,sys
src=open('/tmp/w/code/ana.py').read().split("F0=feat(X,False)")[0]
exec(src)
F=feat(X);LPf=lambda Z,s:sosfiltfilt(s,Z,axis=1)
def smooth(mask,fc):
    Z=X.copy();Z[mask]=LPf(X[mask],butter(2,fc,fs=30,output='sos'));return Z
base=cv(F)
for fc in(5,3,2):rep(f'X1 AI motion smoothed {fc}Hz (test only)',cv(F,feat(smooth(y==1,fc))))
# human + fake chunk seams: every 1 s hold-and-catch-up: resample time with small stalls
def seams(Z,mask,st=4):
    Z=Z.copy();t=np.arange(120.)
    w=t.copy()
    for k in range(20,120,30):
        w[k:k+st]=w[k]; 
    for i in np.flatnonzero(mask):
        for q in range(6):Z[i,:,q]=np.interp(w,t,Z[i,:,q])
    return Z
for st in(2,4):rep(f'X2 human + fake stalls {st} frames (test only)',cv(F,feat(seams(X,y==0,st))))
# detector retrained knowing both tricks
rs=np.random.default_rng(1).integers(0,3,len(y));A=X.copy()
A=np.where(((rs==1)&(y==1))[:,None,None],smooth(y==1,3),A);A=np.where(((rs==2)&(y==0))[:,None,None],seams(X,y==0,4),A);FA=feat(A)
rep('X3 aware detector, clean',cv(FA,F));rep('X3 aware, AI smoothed 3Hz',cv(FA,feat(smooth(y==1,3))));rep('X3 aware, human+stalls',cv(FA,feat(seams(X,y==0,4))))
j=F[:,6];q=np.quantile(j[y==1],[.25,.5]);
for n,m in(('smoothest quarter of AI',j<=q[0]),('smoothest half of AI',j<=q[1])):
    k=(y==0)|((y==1)&m);rep('X4 '+n,base[k],y[k],o[k])
thr=np.quantile(base[y==0],.95);print('at 5% false alarms on humans, AI caught',np.mean(base[y==1]>thr));thr=np.quantile(base[y==1],.05);print('at 5% of AI wrongly called human, humans caught',np.mean(base[y==0]<thr))
