import requests
from concurrent.futures import ThreadPoolExecutor
B="https://huggingface.co/api/datasets/RoboArena/DataDump_02-03-2026/tree/main"
def t(p):
    r=requests.get(B+"/"+p+"?limit=50",timeout=30);return r.json() if r.ok else r.status_code
print(requests.get("https://huggingface.co/datasets/RoboArena/DataDump_02-03-2026/resolve/main/README.md").text[:3500])
a=t("evaluation_sessions");print(len(a),[x['path'] for x in a[:5]])
b=t(a[0]['path']);print([(x['path'],x['size']) for x in b][:20])
for x in b:
    if x['type']=='directory':
        c=t(x['path']);print([(z['path'],z['size']) for z in c][:12]);break
