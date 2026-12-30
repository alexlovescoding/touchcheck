import os;os.environ['OMP_NUM_THREADS']='1'
import pickle,re,io,sys,collections,random,time,traceback
import numpy as np,av,cv2,requests
from multiprocessing import Pool
cv2.setNumThreads(1);H="https://huggingface.co"
R=pickle.load(open('/tmp/w/data/recs.pkl','rb'))
by=collections.OrderedDict()
for r in R:
    if r['fps']==30:by.setdefault(r['o'],collections.OrderedDict()).setdefault(r['i'],[]).append(r)
S=requests.Session()
def get(u):
    for t in range(4):
        try:
            r=S.get(u,timeout=90)
            if r.status_code==429:time.sleep(15*(t+1));continue
            return r
        except requests.RequestException:pass
def head(u):
    try:
        r=S.head(u,timeout=30,allow_redirects=True);return int(r.headers.get('x-linked-size') or r.headers.get('content-length') or 0) if r.ok else 0
    except Exception:return 0
BADC=re.compile(r'wrist|gripper|hand|grip|arm|depth|tactile|ego',re.I);GOOD=re.compile(r'front|top|side|overhead|scene|third|exter|context|phone|laptop|up|base|env|global|main|cam',re.I)
def small(f):
    h,w=f.shape[:2];return cv2.resize(f,(320,240),interpolation=cv2.INTER_AREA)
def flow(G):
    d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST);o=[]
    for a,b in zip(G[:-1],G[1:]):
        f=d.calc(a,b,None);f=f-np.median(f.reshape(-1,2),0);m=np.linalg.norm(f,axis=2)
        g=f.reshape(3,80,4,80,2).mean((1,3)).ravel();k=np.sort(m.ravel())[-3840:]
        o.append(np.r_[g,k.mean(),(m>.5).mean(),np.abs(b.astype(float)-a).mean()])
    return np.array(o,np.float32)
def phone(F):
    b=io.BytesIO();c=av.open(b,'w',format='mp4');s=c.add_stream('libx264',rate=30);h,w=F[0].shape[:2]
    z=s.codec_context;z.thread_count=1;z.width,z.height=480,360;z.pix_fmt='yuv420p';z.options={'crf':'32','preset':'veryfast'}
    for f in F:
        for p in s.encode(av.VideoFrame.from_ndarray(cv2.resize(f,(480,360),interpolation=cv2.INTER_AREA),format='rgb24')):c.mux(p)
    for p in s.encode():c.mux(p)
    c.close();b.seek(0);c=av.open(b);g=[cv2.cvtColor(small(f.to_ndarray(format='rgb24')),cv2.COLOR_RGB2GRAY) for f in c.decode(video=0)];c.close();return g
def chunks(x):
    return [a for a in range(0,len(x)-119,120) if np.ptp(x[a:a+120,:5],0).max()>5][:2]
def clip(path,eps,off):
    # eps: list of (episode x, start frame in file); returns segments
    want=[(k,a) for k,(x,st) in enumerate(eps) for a in chunks(x)];res=[]
    if not want:return res
    c=av.open(path);vs=c.streams.video[0];cx=vs.codec_context;cx.thread_count=1;meta=[cx.width,cx.height,cx.name]
    need={};last=0
    for k,a in want:
        s=eps[k][1]+a;need[s]=(k,a);last=max(last,s+120)
    buf={};fr={}
    for n,f in enumerate(c.decode(video=0)):
        if n>=last:break
        for s in need:
            if s<=n<s+120:fr.setdefault(s,[]).append(f.reformat(width=640,height=480,format='rgb24',interpolation='AREA').to_ndarray())
        for s in[q for q in fr if len(fr[q])==120]:
            F=fr.pop(s);G=[cv2.cvtColor(small(q),cv2.COLOR_RGB2GRAY) for q in F];k,a=need[s]
            f0=F[0].reshape(-1,3).astype(float);st=np.r_[f0.mean(0),f0.std(0),G[0].mean(),cv2.Laplacian(G[0],cv2.CV_64F).var()]
            res.append(dict(flow=flow(G),flowp=flow(phone(F)),stat=st,meta=meta,x=eps[k][0][a:a+120]))
    c.close();return res
def one(o):
    out=[];tmp=f'/tmp/w/data/v_{os.getpid()}.mp4'
    try:
        inf={}
        for i in by[o]:
            r=get(f"{H}/datasets/{i}/resolve/main/meta/info.json")
            if r is not None and r.ok:inf[i]=r.json()
        cams={i:[k for k,v in m['features'].items() if v.get('dtype')=='video' and not BADC.search(k.split('.')[-1])] for i,m in inf.items()}
        ai=[i for i in inf if by[o][i][0]['y']];hu=[i for i in inf if not by[o][i][0]['y']]
        cc=collections.Counter(k for i in ai for k in cams[i]);ch=collections.Counter(k for i in hu for k in cams[i])
        com=[k for k in cc if k in ch]
        if not com:return o,'nocam',[]
        com.sort(key=lambda k:(-bool(GOOD.search(k.split('.')[-1])),-min(cc[k],ch[k]),k));cam=com[0]
        for grp in(ai,hu):
            u=0
            for i in grp:
                if u>=2:break
                if cam not in cams[i]:continue
                m=inf[i];eps=[np.asarray(r['x'],float) for r in by[o][i]];got=[]
                if str(m['codebase_version']).startswith('v3'):
                    url=f"{H}/datasets/{i}/resolve/main/videos/{cam}/chunk-000/file-000.mp4";z=head(url)
                    if not 0<z<120e6:continue
                    r=get(url);open(tmp,'wb').write(r.content);st=0;L=[]
                    for x in eps[:4]:L.append((x,st));st+=len(x)
                    got=clip(tmp,L,0)
                else:
                    for e,x in list(enumerate(eps))[:4]:
                        url=f"{H}/datasets/{i}/resolve/main/videos/chunk-000/{cam}/episode_{e:06d}.mp4";r=get(url)
                        if r is None or not r.ok or len(r.content)>120e6:continue
                        open(tmp,'wb').write(r.content);got+=clip(tmp,[(x,0)],0)
                for g in got:g.update(o=o,i=i,y=by[o][i][0]['y'],pol=by[o][i][0]['pol'],cam=cam);out.append(g)
                u+=bool(got)
        return o,'ok',out
    except Exception as e:return o,'ERR '+type(e).__name__+' '+str(e)[:90],out
if __name__=='__main__':
    os_=[o for o in by if len({r['y'] for l in by[o].values() for r in l})==2];random.Random(1).shuffle(os_)
    if len(sys.argv)>1:os_=os_[:int(sys.argv[1])]
    A=[];st=collections.Counter()
    with Pool(4) as p:
        for k,(o,s,l) in enumerate(p.imap_unordered(one,os_)):
            A+=l;st[s]+=1;print(k+1,len(os_),s,len(l),len(A),flush=True)
            if k%5==4:pickle.dump(A,open('/tmp/w/data/vid.pkl','wb'))
    pickle.dump(A,open('/tmp/w/data/vid.pkl','wb'));print('DONE',st)
