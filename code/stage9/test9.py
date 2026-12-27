import json,os,shutil,struct,numpy as np,sys,tempfile
import census9 as c
R=tempfile.mkdtemp()
def st(p,t):
    h={};b=b''
    for k,v in t.items(): a=np.asarray(v,'<f4'); h[k]=dict(dtype='F32',shape=list(a.shape),data_offsets=[len(b),len(b)+a.nbytes]); b+=a.tobytes()
    j=json.dumps(h).encode(); open(p,'wb').write(struct.pack('<Q',len(j))+j+b)
def mk(n,post,pre=None,mode='MEAN_STD',sf=True):
    d=R+'/'+n; os.makedirs(d); F={"action":{"type":"ACTION","shape":[2]},"observation.state":{"type":"STATE","shape":[2]}}
    for fn,reg,t in(('policy_postprocessor','unnormalizer_processor',post),('policy_preprocessor','normalizer_processor',pre or post)):
        s=dict(registry_name=reg,config=dict(features=F,norm_map=dict(ACTION=mode,STATE=mode)))
        if sf: s['state_file']=fn+'_s.safetensors'; st(d+'/'+s['state_file'],t)
        json.dump(dict(steps=[s]),open(d+'/'+fn+'.json','w'))
    json.dump(dict(names=[],status={},tags=[],downloads=1,created=''),open(d+'/meta.json','w'))
g={'action.mean':[0,0],'action.std':[1,1],'observation.state.mean':[0,0],'observation.state.std':[1,1]}
mk('good',g); mk('pref',{'so100.buffer.'+k:v for k,v in g.items()}); mk('nofile',g,sf=False); mk('ident',{},mode='IDENTITY'); mk('raise',g,mode='QUANTILES'); mk('zero',{**g,'action.std':[0,1]}); mk('two',g,{**g,'action.mean':[1,0]})
W=dict(good='normal',pref='silent',nofile='silent',ident='identity',**{'raise':'raises'},zero='normal',two='normal')
for n in sorted(os.listdir(R)):
    r=c.one(n,R); print(n,r['action'],r['state'],r['odd'],r.get('copies_agree')); assert r['action']==W[n]==r['state']
assert c.one('zero',R)['odd']==['std_zero'] and c.one('two',R)['copies_agree'] is False and c.one('good',R)['copies_agree']
shutil.rmtree(R); print(c.wilson(5,500),'OK')
