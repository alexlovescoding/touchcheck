import json,urllib.request,urllib.parse,time
from concurrent.futures import ThreadPoolExecutor
B="https://storage.googleapis.com/storage/v1/b/gresearch/o?"
R="robotics/droid_raw/1.0.1/"
def ls(p):
    out=[];tok=None
    while 1:
        q=dict(prefix=p,delimiter='/',maxResults=1000,fields='prefixes,nextPageToken')
        if tok:q['pageToken']=tok
        for k in range(5):
            try: d=json.load(urllib.request.urlopen(B+urllib.parse.urlencode(q),timeout=60));break
            except Exception as e: time.sleep(1+k); d=None
        if d is None: raise RuntimeError(p)
        out+=d.get('prefixes',[]);tok=d.get('nextPageToken')
        if not tok:return out
labs=ls(R); ds=[]
with ThreadPoolExecutor(24) as ex:
    for r in ex.map(ls,[l+s+'/' for l in labs for s in('success','failure')]): ds+=r
    eps=[e for r in ex.map(ls,ds) for e in r]
json.dump(eps,open('data/eps.json','w'))
from collections import Counter
c=Counter(tuple(e.split('/')[3:5]) for e in eps); print(len(eps),len(ds))
for k in sorted(c):print(k,c[k])
S={('/'.join(e.split('/')[3:4]+e.split('/')[5:])) for e in eps if '/success/' in e}
F={('/'.join(e.split('/')[3:4]+e.split('/')[5:])) for e in eps if '/failure/' in e}
print(len(S),len(F),'both',len(S&F))
