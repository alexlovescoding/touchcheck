import json,re,random,urllib.request,urllib.parse,time
from collections import Counter,defaultdict
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
ann=json.load(open('data/ann.json'))
eps=set(json.load(open('data/eps.json')))
print('annotated',len(ann))
# annotators saying nothing happened
pat=re.compile(r"^\W*(no action|no actions?|nothing|none|n/?a|no task|no movement|no motion|do nothing|robot (did|does) (not|nothing).*|.*\b(failed|fails|unsuccessful|did not|didn.t|no action|does not|unable)\b.*)\W*$",re.I)
hit=[(k,list(v.values())) for k,v in ann.items() if sum(bool(pat.match(x or '')) for x in v.values())>=1]
print('any annotator says nothing/failed',len(hit)); print(Counter(k.split('+')[0] for k,_ in hit))
random.seed(1); 
for h in random.sample(hit,min(15,len(hit))): print(h)
json.dump(hit,open('data/noaction.json','w'))
# paths
def path(u,s):
    lab,uid,t=u.split('+'); d=datetime.strptime(t,'%Y-%m-%d-%Hh-%Mm-%Ss')
    return f"robotics/droid_raw/1.0.1/{lab}/{s}/{d:%Y-%m-%d}/{d:%a_%b}_{d.day:>2}_{d:%H:%M:%S_%Y}/".replace('_ ','__')
P={}
for u in ann:
    for s in('success','failure'):
        p=path(u,s)
        if p in eps:P[u]=(p,s)
print('located',len(P),Counter(s for _,s in P.values()))
by=defaultdict(list)
for u in sorted(P):by[u.split('+')[0]].append(u)
S=[u for l in by for u in random.sample(by[l],min(700,len(by[l])))]
def g(u):
    for k in range(3):
        try:return u,json.load(urllib.request.urlopen("https://storage.googleapis.com/gresearch/"+urllib.parse.quote(P[u][0]+f'metadata_{u}.json'),timeout=30))
        except Exception as e:
            if '404' in str(e):return u,None
            time.sleep(.5)
    return u,None
with ThreadPoolExecutor(48) as ex: M={u:m for u,m in ex.map(g,S) if m}
print('meta',len(M),'of',len(S)); json.dump(M,open('data/meta_s.json','w'))
