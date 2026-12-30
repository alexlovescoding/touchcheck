#!/usr/bin/env python3
# Claude Science — the python cells of one conversation, exported 2026-12-30 11:51 UTC
# assembled by Claude Science from its record of each cell (the cell's code as read back after it ran) — the code that RAN, nothing re-derived but for ACCOUNT-ID-REMOVED, which stands for an account's folder in a path, and for a cell marked kept, which stands indented inside try/except and ends with the statement that failed; run it top to bottom in one interpreter

# ── cell 1 · run_07dmet8cd8zm8rs6aqwmcjkzw2 · succeeded ─────────────────────────────────────────────
import json,glob,os,re,collections
import numpy as np,pandas as pd
D='/tmp/a11y/data'
print(os.path.exists(D), os.getcwd())
rows=[]
for p in glob.glob(D+'/**/*.json',recursive=True):
    r=os.path.relpath(p,D).split('/')
    if r[0] in('BLVU','SU'): who=r[1]; cond='human'; task=r[2]
    else: who=r[0].split('-')[0]; cond=r[1]; task=r[2]
    kind='web' if 'web_logs' in r else ('meta' if r[-1].startswith('metadata') else 'desk')
    try: j=json.load(open(p,encoding='utf-8'))
    except Exception as e: rows.append((r[0],who,cond,task,'BAD',p,0,None)); continue
    ev=j.get('interactions') if kind=='web' and isinstance(j,dict) else j
    rows.append((r[0],who,cond,task,kind,p,len(ev) if isinstance(ev,list) else -1,None))
F=pd.DataFrame(rows,columns='group who cond task kind path n x'.split())
print(F.groupby(['group','cond','kind']).agg(files=('n','size'),ev=('n','sum'),sess=('task',lambda s:0)).to_string())
print(F[F.kind=='web'].groupby(['group','who','cond']).task.nunique().to_string())
print((F.kind=='BAD').sum())
d=F[(F.kind=='desk')].iloc[0]; j=json.load(open(d.path)); print(type(j), str(j)[:1200])
m=F[(F.kind=='meta')].iloc[0]; print(json.dumps(json.load(open(m.path)))[:2500])
C=collections.Counter()
for p,g,c in F[F.kind=='web'][['path','group','cond']].values:
    for e in json.load(open(p)).get('interactions',[]): C[(g,c,e['type'])]+=1
print(pd.Series(C).unstack().to_string())

# ── cell 2 · run_kjs9qfqnbk5m3edmarf1ygt09x · succeeded ─────────────────────────────────────────────
import json,glob,os,collections,warnings
import numpy as np,pandas as pd
D='/tmp/a11y/data'
def parts(p):
    r=os.path.relpath(p,D).split('/')
    if r[0] in('BLVU','SU'): return r[0],r[1],'human',int(r[2])
    return 'AI',r[0].split('-')[0],r[1],int(r[2])
S=collections.defaultdict(lambda:{'web':[],'desk':[]})
seen=set()
for p in glob.glob(D+'/**/*.json',recursive=True):
    b=os.path.basename(p)
    if b.startswith('metadata'): continue
    k=parts(p)
    j=json.load(open(p))
    if 'web_logs' in p:
        for e in j['interactions']: S[k]['web'].append((e['timestamp']/1000,e['type'],e.get('key'),(e.get('element') or {}).get('ariaLabel')))
    else:
        for e in j:
            ev=e['event']; t=ev if isinstance(ev,str) else ev.get('type'); key=None if isinstance(ev,str) else (ev.get('key') or ev.get('combo'))
            c=e.get('cursor_position') or [None,None]
            S[k]['desk'].append((e['timestamp'],t,key,(e.get('window') or {}).get('application'),c[0],c[1],json.dumps(ev)[:200]))
for k in S:
    for s in('web','desk'): S[k][s]=sorted(set(S[k][s]),key=lambda x:x[0])
import random
C=collections.Counter()
for k,v in S.items():
    for e in v['desk']: C[(k[0],k[1] if k[0]=='AI' else '',k[2],e[1])]+=1
print(pd.Series(C).unstack().to_string())
C=collections.Counter()
for k,v in S.items():
    for e in v['desk']:
        if e[1]in('mouse_click','mouse_move'): C[(k[1]+k[2],e[1])]+=1
print(pd.Series(C).unstack().to_string())
# key interval in web and desk by group
def q(a): return [round(float(x),4) for x in np.percentile(a,[5,25,50,75,95])]+[len(a)] if len(a) else None
for src in('web','desk'):
    G=collections.defaultdict(list)
    for k,v in S.items():
        t=[e[0] for e in v[src] if e[1]=='key_press']; G[(k[0],k[1] if k[0]=='AI' else '',k[2])]+=[x for x in np.diff(t) if x<5]
    for g in sorted(G): print(src,g,q(G[g]))
for k in [('AI','Claude','Default',7),('BLVU','BLVU1','human',7),('SU','SU1','human',7)]:
    print(k); 
    for e in S[k]['desk'][10:24]: print('  ',round(e[0]%1000,3),e[1:4],e[6][:120])

# ── cell 3 · run_psfqh7ebxn7a5x9m0bzvgegtr8 · cancelled — left out: it did not succeed, so a re-run skips it ──

# ── cell 4 · run_4g0crsx3y73mdf0a33h4xbb75t · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    import time
    from multiprocessing import get_context
    MK['RF']=lambda:RandomForestClassifier(60,class_weight='balanced',min_samples_leaf=2,random_state=0,n_jobs=1)
    MK['GB']=lambda:HistGradientBoostingClassifier(class_weight='balanced',max_iter=40,min_samples_leaf=5,random_state=0)
    os.environ['OMP_NUM_THREADS']='1'
    from threadpoolctl import threadpool_limits
    W=set(range(1,13)); A=set(range(1,61)); jobs=[]; TT={}
    for name,src,tasks in[('web log, 12 web tasks PRIMARY','web',W),('web log, all tasks','web',A),('+mouse browser, 12 web tasks','desk_chrome',W),('+mouse all apps, 60 tasks','desk_all',A)]:
        T=TT[name]=table(src,tasks); al=[c for c in T if c[1:2]=='_']
        sets={'all':al,'no click/mouse':[c for c in al if c[0] not in'CM'],'keyboard only':[c for c in al if c[0]=='K']}
        if 'M_rate' in al: sets['mouse only']=[c for c in al if c[0]in'MC']
        jobs+=[(name,sn,cs,mk,wb) for sn,cs in sets.items() for mk in MK for wb in(False,True)]
    def go(a):
        n,sn,cs,mk,wb=a
        with threadpool_limits(1): r=run(TT[n],cs,mk,wb,nt=3)
        return dict(data=n,feat=sn,trainB=wb,**r)
    t0=time.time()
    with get_context('fork').Pool(4) as p: out=p.map(go,jobs,chunksize=1)
except Exception:
    __import__("builtins").print("cell 4 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 5 · run_3tfpck6m4zd7gjbrr8gtp551ax · succeeded ─────────────────────────────────────────────
from joblib import Parallel,delayed
def go2(T,n,sn,cs,mk,wb):
    from threadpoolctl import threadpool_limits
    warnings.filterwarnings('ignore')
    with threadpool_limits(1): r=run(T,cs,mk,wb,nt=3)
    return dict(data=n,feat=sn,trainB=wb,**r)
t0=time.time()
out=Parallel(4)(delayed(go2)(TT[a[0]],*a) for a in jobs)
R=pd.DataFrame(out)[['data','feat','model','trainB','SU','BLVU','BLVU_lo','BLVU_hi','nB_above_maxSU','AI_def','AI_SR','auc_SUvAI','auc_BvAI']]
print(time.time()-t0); print({n:T.groupby(['group','cond']).size().to_dict() for n,T in TT.items()})
pd.set_option('display.width',260); print(R.round(2).to_string()); R.to_csv('screen_reader_vs_agent_results.csv',index=False)

# ── cell 6 · run_y9q07z7htem55bscbq94t6es8y · succeeded ─────────────────────────────────────────────
print(R[(R.data.str.startswith('web'))&(R.model!='')][['data','feat','model','trainB','SU','BLVU','AI_def','AI_SR']].round(2).to_string())
T=TT['+mouse all apps, 60 tasks']; print(T.assign(nomove=T.M_rate==0).groupby(['group','cond']).nomove.agg(['mean','sum','size']))
T=TT['+mouse browser, 12 web tasks']; print(T.assign(nomove=T.M_rate==0).groupby(['group','cond']).nomove.agg(['mean','sum','size']))

