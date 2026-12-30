import json,math
from collections import Counter
A={a['id']:a for a in json.load(open('data/key.json'))}
V={int(l.split()[0]):l.split(None,2)[1:] for l in open('verdict.txt') if l.strip()}
print(len(V))
c=Counter((A[i]['label'],V[i][0]) for i in V)
print(c)
def w(k,n,z=1.96):
    p=k/n;d=1+z*z/n;m=p+z*z/2/n;h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n);return f"{k}/{n}={p:.1%} [{(m-h)/d:.1%},{(m+h)/d:.1%}]"
n=sum(v for k,v in c.items() if k[0]=='success' and k[1]!='U');print('false success raw',w(c['success','N'],n)); print('other task',w(c['success','X'],n))
n=sum(v for k,v in c.items() if k[0]=='failure' and k[1]!='U');print('failure called N',w(c['failure','N'],n))
for i in sorted(V):
    a=A[i]
    if (a['label']=='success' and V[i][0] in 'NUX') or (a['label']=='failure' and V[i][0]!='N'):
        print(i,a['label'],V[i],a['meta']['lab'],'|',a['meta']['current_task'][:60],'|',(a['ann'] or {}).get('language_instruction1'))
