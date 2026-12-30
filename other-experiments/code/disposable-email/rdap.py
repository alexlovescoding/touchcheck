import subprocess,json,re,time,urllib.request,urllib.error,os
from concurrent.futures import ThreadPoolExecutor
R='/tmp/lists/ded'
first={};d=''
p=subprocess.run(['git','-C',R,'log','--reverse','--format=@@%as|','-p','-U0','--','disposable_email_blacklist.conf','disposable_email_blocklist.conf'],capture_output=True,text=True,errors='replace').stdout
for l in p.split('\n'):
    if re.match(r'@@\d{4}-',l): d=l[2:12]
    elif l.startswith('+') and not l.startswith('+++'): first.setdefault(l[1:].strip().lower(),d)
s=lambda p:{x.strip().lower() for x in open(p) if x.strip()}
T=sorted(x for x in s('/tmp/old2018.txt')&s(R+'/disposable_email_blocklist.conf') if x.endswith(('.com','.net')) and x.count('.')==1)
print('targets',len(T),flush=True)
def q(x):
    t=x.rsplit('.',1)[1]
    for i in range(4):
        try:
            j=json.load(urllib.request.urlopen(f'https://rdap.verisign.com/{t}/v1/domain/{x}',timeout=15))
            ev={e['eventAction']:e['eventDate'][:10] for e in j.get('events',[])}
            return x,{'listed':first.get(x),'reg':ev.get('registration'),'exp':ev.get('expiration'),'status':j.get('status'),'ns':[n.get('ldhName','').lower() for n in j.get('nameservers',[])],'registrar':next((v[3] for e in j.get('entities',[]) for v in e.get('vcardArray',[0,[]])[1] if v[0]=='fn'),None)}
        except urllib.error.HTTPError as e:
            if e.code==404: return x,{'listed':first.get(x),'reg':None,'gone':True}
            err=e.code
        except Exception as e: err=repr(e)
        time.sleep(2*(i+1))
    return x,{'listed':first.get(x),'error':str(err)}
with ThreadPoolExecutor(6) as ex: r=dict(ex.map(q,T))
json.dump(r,open('rdap.json','w'),indent=0)
e=[x for x in r if 'error' in r[x]];g=[x for x in r if r[x].get('gone')];a=[x for x in r if r[x].get('reg')]
n=[x for x in a if r[x]['reg']>r[x]['listed']]
print('errors',len(e),[r[x]['error'] for x in e[:3]],'unregistered',len(g),'registered',len(a),'reg after listing',len(n),'share of all',round(len(n)/len(r),3))
import collections;print(sorted(collections.Counter(r[x]['reg'][:4] for x in n).items()))
