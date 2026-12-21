"""Score a complete C30 schedule after binding and game verification. NumPy >=1.22."""
from pathlib import Path
import csv,sys,json
import numpy as np
from budget import decide
S=(2521,2522)
PAIRS=['T-U','W-D','U-W','T-W']
def need(a,msg):
    if not a: raise ValueError(msg)
def read(root,tier,ids):
    ext=tier=='external'
    arms=[a+'-Misty' for a in ('D','W','U','T','H0')] if ext else PAIRS
    table={}
    for pair in arms:
        seeds=[0] if pair=='H0-Misty' else S
        table[pair]=np.full((len(ids),len(seeds),2),-1,dtype=np.int8)
    idx={int(f):i for i,f in enumerate(ids)}
    with (root/(tier+'.csv')).open(newline='',encoding='utf-8-sig') as h:
        for r in csv.DictReader(h):
            a=r['pair'];k=int(r['seed']);side=int(r['side'])
            need(a in arms and k in ((0,) if a=='H0-Misty' else S) and side in (-1,1) and r['result'] in ('L','D','W'),'bad row')
            key=(idx[int(r['family'])],int(k==2522),int(side==1))
            need(table[a][key]==-1,'duplicate')
            table[a][key]=('L','D','W').index(r['result'])
    need(all((v>=0).all() for v in table.values()),'missing game')
    return {a.split('-')[0] if ext else a:v for a,v in table.items()}
def boot(n):
    ix=np.random.default_rng(300030).integers(n,size=(10000,n))
    def stat(x):
        y=x.reshape(n,-1).mean(axis=1)
        lo,hi=np.quantile(y[ix].mean(axis=1),[.025,.975],method='linear')
        return [float(y.mean()),float(lo),float(hi)]
    return stat
def results(root):
    bk=json.loads((root/'schedule.json').read_text())
    a=next(t for t in decide(0)['profiles'] if t['profile']==bk['profile'])
    e,i,j=(bk[k] for k in ('external','main','standard'))
    need([len(e),len(i),len(j)]==[a['N'],a['low'],a['high']] and j==i[:len(j)],'size')
    need(len(set(i+e))==len(i+e) and all(type(k)==int for k in e+i),'family')
    out={}
    ext=read(root,'external',e);ic=read(root,'main',i);ih=read(root,'standard',j)
    for name,group in [('external',ext),('main',ic),('standard',ih)]:
        out[name]={k:dict(WDL=[int((x==v).sum()) for v in (2,1,0)],score=float(x.mean()/2)) for k,x in group.items()}
    b=boot(len(e));bl=boot(len(i));bh=boot(len(j))
    ratios={}
    for match in PAIRS+[k+'-H0' for k in 'DWUT']:
        l,r=match.split('-');y,x=ext[l],ext[r];z=(y-x)/2
        rec=dict(score=b(z),seed=z.mean(axis=(0,2)).tolist(),side_minus_plus=z.mean(axis=(0,1)).tolist(),
                 **{s:b((y==v)*1.-(x==v)) for v,s in enumerate('LDW')})
        if r!='H0':
            rec.update(low=bl(ic[match]/2),high=bh(ih[match]/2),high_minus_low=bh((ih[match]-ic[match][:len(j)])/2))
            rec['from_right_to_left']={p+q:int(((x==u)&(y==v)).sum()) for u,p in enumerate('LDW') for v,q in enumerate('LDW')}
        ratios[match]=rec
    out['differences']=ratios
    q=ratios['T-U']
    out['numeric_checks_only']=dict(min_effect=q['score'][0]>=.02,positive=q['score'][1]>0,both_seeds=min(q['seed'])>0,
         beats_plain=ratios['T-W']['score'][0]>0,more_wins=q['W'][0]>0,loss_guard=q['L'][0]<=.02,low_guard=q['low'][0]>=.47)
    return out
if __name__=='__main__':print(json.dumps(results(Path(sys.argv[1])),indent=2,allow_nan=False))
