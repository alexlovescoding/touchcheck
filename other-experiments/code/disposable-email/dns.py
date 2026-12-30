import json,urllib.request,random,collections,time
from concurrent.futures import ThreadPoolExecutor
r=json.load(open('rdap.json'));N=sorted(x for x in r if r[x].get('reg') and r[x]['reg']>r[x]['listed'])
def q(a):
    x,t=a
    for i in range(4):
        try:
            j=json.load(urllib.request.urlopen(f'https://dns.google/resolve?name={x}&type={t}',timeout=10))
            return a,(j['Status'],[z['data'].lower() for z in j.get('Answer',[])])
        except Exception as e: time.sleep(1+i)
    return a,(-1,[])
with ThreadPoolExecutor(12) as ex: o=dict(ex.map(q,[(x,t) for x in N for t in('MX','A')]))
random.seed(20261229);S=random.sample(N,50)
D={x:{**r[x],'mx':o[x,'MX'],'a':o[x,'A']} for x in N};json.dump({'all':D,'sample':S},open('dns.json','w'),indent=0)
print('dns fail',sum(v[0]==-1 for v in o.values()),'MX',sum(bool(D[x]['mx'][1]) for x in N),'A',sum(bool(D[x]['a'][1]) for x in N))
sld=lambda h:'.'.join(h.rstrip('.').split('.')[-2:])
print('NS',collections.Counter(sld(D[x]['ns'][0]) if D[x]['ns'] else '-' for x in N).most_common(25))
print('MX',collections.Counter(sld(D[x]['mx'][1][0].split()[-1]) if D[x]['mx'][1] else '-' for x in N).most_common(25))
for x in S: print(x,D[x]['listed'],D[x]['reg'],sld(D[x]['ns'][0]) if D[x]['ns'] else '-',[m.split()[-1] for m in D[x]['mx'][1]][:2],D[x]['a'][1][:1])
