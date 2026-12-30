import requests,io,re,random,pickle,yaml,collections
import numpy as np,zipfile,pickle as pk
from numpy.lib import format as nf
from concurrent.futures import ThreadPoolExecutor
R="RoboArena/DataDump_02-03-2026";B=f"https://huggingface.co/api/datasets/{R}/tree/main/"
def js(p,**k):
    for _ in range(3):
        try:
            r=requests.get(B+p,params=k,timeout=30)
            if r.ok:return r
        except Exception:pass
S=[];u=dict(limit=1000);r=js("evaluation_sessions",**u)
while r is not None and len(S)<6000:
    S+=[x['path'] for x in r.json()];n=r.links.get('next',{}).get('url')
    r=requests.get(n,timeout=30) if n else None
print('sessions',len(S));random.Random(0).shuffle(S)
OK={('numpy._core.multiarray','_reconstruct'),('numpy.core.multiarray','_reconstruct'),('numpy._core.multiarray','scalar'),('numpy.core.multiarray','scalar'),('numpy','ndarray'),('numpy','dtype'),('numpy._core.numeric','_frombuffer'),('numpy.core.numeric','_frombuffer')}
class U(pk.Unpickler):  # untrusted file: only plain numpy pieces may be rebuilt
    def find_class(self,m,n):
        if (m,n) in OK:return getattr(__import__(m,fromlist=[n]),n)
        raise pk.UnpicklingError('blocked '+m+'.'+n)
def rd(b):
    z=zipfile.ZipFile(io.BytesIO(b));d={}
    for n in z.namelist():
        h=io.BytesIO(z.read(n));v=nf.read_magic(h);sh,fo,dt=(nf.read_array_header_1_0 if v==(1,0) else nf.read_array_header_2_0)(h)
        d[n[:-4]]=U(h).load() if dt.hasobject else np.frombuffer(h.read(),dt).reshape(sh)
    return d
def one(s):
    out=[]
    try:
        for f in js(s,recursive='true').json():
            if f['path'].endswith('.npz') and f['size']<5e6:
                b=requests.get(f"https://huggingface.co/datasets/{R}/resolve/main/{f['path']}",timeout=60)
                z=rd(b.content)
                pol=re.sub(r'^[A-Z]_','',f['path'].split('/')[2]);out.append((s,pol,z))
    except Exception as e:out.append(('err',type(e).__name__+str(e)[:80],{}))
    return out
with ThreadPoolExecutor(16) as p:o=[x for l in p.map(one,S[:260]) for x in l]
e=[x for x in o if x[0]=='err'];o=[x for x in o if x[0]!='err'];print(len(o),'err',len(e),e[:2]);print({k:(getattr(v,'shape',None),str(v.flat[0])[:400] if getattr(v,'size',0) else '') for k,v in o[0][2].items()});print(collections.Counter(x[1] for x in o))
pickle.dump(o,open('data/ra.pkl','wb'))
