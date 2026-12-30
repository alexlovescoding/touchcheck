import requests,re,json,collections
S=requests.Session()
def lst(**p):
    out=[];url="https://huggingface.co/api/datasets"
    p=dict(p,limit=1000)
    while url:
        r=S.get(url,params=p,timeout=60);p=None
        if r.status_code!=200: print(r.status_code,url[:100]);break
        out+=[(d['id'],d['createdAt'] if 'createdAt' in d else d.get('lastModified')) for d in r.json()]
        url=r.links.get('next',{}).get('url')
        if len(out)>30000:break
    return out
ev={}
for q in ['eval_act','eval_smolvla','eval_pi0','eval_diffusion','eval_so100','eval_so101','eval_koch','eval_groot','eval_lerobot']:
    l=lst(search=q); print(q,len(l)); ev.update(l)
pol={'act':r'(?<![a-z])act(?![a-z])','smolvla':r'smol_?vla','pi0':r'pi_?0|pi05','diffusion':r'diffusion|(?<![a-z])dp(?![a-z])','groot':r'gr00t|groot'}
E={}
for i in ev:
    n=i.split('/')[1].lower()
    if not re.match(r'(.*[_-])?eval[_-]',n):continue
    k=[p for p,x in pol.items() if re.search(x,n)]
    if len(k)==1:E[i]=k[0]
own=collections.Counter(i.split('/')[0] for i in E)
print(len(E),len(own),collections.Counter(E.values()))
json.dump(E,open('/tmp/w/evals.json','w'))
