import requests,re,json,random,os,io,hashlib,threading
import pandas as pd,numpy as np
from concurrent.futures import ThreadPoolExecutor
E=json.load(open('/tmp/w/evals.json'));H="https://huggingface.co"
loc=threading.local()
def get(u,**k):
    if not hasattr(loc,'s'):loc.s=requests.Session()
    for t in range(4):
        try:
            r=loc.s.get(u,timeout=60,**k)
            if r.status_code==429: import time;time.sleep(20*(t+1));continue
            return r
        except requests.RequestException: pass
bad=re.compile(r'eval|rollout|infer|policy|replay|hil|dagger|merge|aug|sim|autonom|deploy|smolvla|pi0|_act|act_|diffusion|groot|gr00t|interven|result|pred|model|filtered|multiplied')
def info(i):
    r=get(f"{H}/datasets/{i}/resolve/main/meta/info.json")
    try:return r.json() if r is not None and r.ok else None
    except Exception:return None
def ok(m):
    f=(m or {}).get('features',{});s=f.get('observation.state')
    return bool(s) and list(s['shape'])==[6] and any(k in str(m.get('robot_type','')).lower() for k in('so100','so101','so_','koch','so-')) and not any(v.get('dtype')=='image' for v in f.values()) and m.get('total_episodes',0)>0
def load(i,m,nmax=12):
    out=[];n=m['total_episodes']
    if str(m['codebase_version']).startswith('v3'):
        r=get(f"{H}/datasets/{i}/resolve/main/data/chunk-000/file-000.parquet")
        if r is None or not r.ok or len(r.content)>8e7:return out
        d=pd.read_parquet(io.BytesIO(r.content),columns=['observation.state','episode_index'])
        for e,g in list(d.groupby('episode_index'))[:nmax]:out.append(np.stack(g['observation.state'].values))
    else:
        for e in range(min(n,nmax)):
            r=get(f"{H}/datasets/{i}/resolve/main/data/chunk-000/episode_{e:06d}.parquet")
            if r is None or not r.ok or len(r.content)>8e7:continue
            d=pd.read_parquet(io.BytesIO(r.content),columns=['observation.state']);out.append(np.stack(d['observation.state'].values))
    return out
def owner(o):
    try:
        r=get(H+"/api/datasets",params={'author':o,'limit':500})
        if r is None or not r.ok:return []
        ids=[d['id'] for d in r.json()]
        rng=random.Random(o);ev=[i for i in ids if i in E];te=[i for i in ids if not bad.search(i.split('/')[1].lower())]
        rng.shuffle(ev);rng.shuffle(te);recs=[];rt=set();seen={}
        for i in ev[:12]:
            if seen.get(E[i],0)>=2:continue
            m=info(i)
            if not ok(m):continue
            x=load(i,m)
            if x:recs+=[dict(o=o,i=i,y=1,pol=E[i],fps=m['fps'],rt=m['robot_type'],ver=m['codebase_version'],x=a) for a in x];rt.add(m['robot_type']);seen[E[i]]=seen.get(E[i],0)+1
        if not recs:return []
        c=0
        for i in te[:25]:
            if c>=3:break
            m=info(i)
            if not ok(m) or m['robot_type'] not in rt:continue
            x=load(i,m)
            if x:recs+=[dict(o=o,i=i,y=0,pol='human',fps=m['fps'],rt=m['robot_type'],ver=m['codebase_version'],x=a) for a in x];c+=1
        return recs if c else []
    except Exception as e:
        print('ERR',type(e).__name__);return []
os_=sorted({i.split('/')[0] for i in E});random.Random(0).shuffle(os_)
al=[]
with ThreadPoolExecutor(16) as p:
    for k,r in enumerate(p.map(owner,os_[:260])):
        al+=r
        if k%10==0:print(k,len(al),len({a['o'] for a in al}),flush=True);pd.to_pickle(al,'/tmp/w/data/recs.pkl')
pd.to_pickle(al,'/tmp/w/data/recs.pkl')
import collections
print(len(al),len({a['o'] for a in al}),collections.Counter(a['pol'] for a in al),collections.Counter(a['fps'] for a in al),collections.Counter(a['ver'] for a in al))
