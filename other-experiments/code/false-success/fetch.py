import json,random,os,urllib.request,urllib.parse,subprocess,re,time
from concurrent.futures import ThreadPoolExecutor
random.seed(20261229)
eps=json.load(open('data/eps.json'))
S=sorted(e for e in eps if '/success/' in e);F=sorted(e for e in eps if '/failure/' in e)
random.shuffle(S);random.shuffle(F)
API="https://storage.googleapis.com/storage/v1/b/gresearch/o?"
G="https://storage.googleapis.com/gresearch/"
ann=json.load(open('data/ann.json'))
def get(u,fn=None):
    for k in range(4):
        try:
            b=urllib.request.urlopen(u,timeout=120).read()
            if fn: open(fn,'wb').write(b)
            return b
        except Exception as e: err=e;time.sleep(1+k)
    raise err
def one(e):
    d=json.loads(get(API+urllib.parse.urlencode(dict(prefix=e,maxResults=200,fields='items(name,size)')))).get('items',[])
    n=[x['name'] for x in d]
    m=[x for x in n if x.endswith('.json')]
    v=[x for x in n if x.endswith('.mp4') and 'stereo' not in x]
    if not m or len(v)<2: return None
    meta=json.loads(get(G+urllib.parse.quote(m[0])))
    return dict(ep=e,meta=meta,videos=v,h5=[x for x in n if x.endswith('trajectory.h5')])
def take(L,n,lab):
    out=[];skip=0
    with ThreadPoolExecutor(12) as ex:
        for e,r in zip(L,ex.map(one,L[:n+40])):
            if r is None: skip+=1;continue
            r['label']=lab;out.append(r)
            if len(out)==n:break
    print(lab,'skipped (no meta/video):',skip);return out
A=take(S,80,'success')+take(F,40,'failure')
random.shuffle(A)
os.makedirs('vid',exist_ok=True)
for i,a in enumerate(A):
    a['id']=i;a['ann']=ann.get(a['meta'].get('uuid'))
def dl(t):
    i,v=t; fn=f"vid/{i:03d}_{os.path.basename(v)}"
    if not os.path.exists(fn): get(G+urllib.parse.quote(v),fn)
with ThreadPoolExecutor(12) as ex: list(ex.map(dl,[(a['id'],v) for a in A for v in a['videos']]))
json.dump(A,open('data/key.json','w'))
print(A[0]['meta'])
print('annotated: success',sum(bool(a['ann']) for a in A if a['label']=='success'),'failure',sum(bool(a['ann']) for a in A if a['label']=='failure'))
