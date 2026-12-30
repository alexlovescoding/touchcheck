import json,os,re,sys,urllib.request,urllib.parse,time
from concurrent.futures import ThreadPoolExecutor
R="berkeley-hci/Reduced-A11y-CUA";out=sys.argv[1]
def get(u,n=6):
    for i in range(n):
        try:
            r=urllib.request.urlopen(u,timeout=60);return r.read(),r.headers
        except Exception as e:
            err=e;time.sleep(2**i)
    raise err
files=[];u=f"https://huggingface.co/api/datasets/{R}/tree/main?recursive=true&limit=1000"
while u:
    b,h=get(u);files+=[(x['path'],x['size']) for x in json.loads(b) if x['type']=='file']
    m=re.search(r'<([^>]+)>; rel="next"',h.get('Link') or '');u=m.group(1) if m else None
json.dump(files,open(out+'/../files.json','w'))
want=[f for f in files if f[0].endswith('.json') and not f[0].endswith('_a11y_tree.json')]
print(len(files),len(want),sum(s for _,s in want)/1e6,'MB',flush=True)
def one(f):
    p=os.path.join(out,f[0])
    if '..' in f[0]: return 'bad'
    if os.path.exists(p) and os.path.getsize(p)==f[1]: return
    try:b,_=get(f"https://huggingface.co/datasets/{R}/resolve/main/"+urllib.parse.quote(f[0]))
    except Exception as e:return f"{f[0]} {e}"
    os.makedirs(os.path.dirname(p),exist_ok=True);open(p,'wb').write(b)
with ThreadPoolExecutor(12) as ex: bad=[x for x in ex.map(one,want) if x]
print('failed',len(bad),bad[:5])
