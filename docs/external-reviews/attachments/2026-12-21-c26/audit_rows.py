"""Read-only C25 gz / compact row audit. Does not validate game legality."""
from pathlib import Path
import json,sys,hashlib,gzip,random,collections,math
cfg=json.loads(Path(__file__).with_name('protocol.json').read_text())
def need(test,msg):
    if not test: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def audit(root):
    result={}
    for s,ref in cfg['sources'].items():
        prefix=root/f'self-{s}'
        raw=prefix.with_suffix('.gz').is_file()
        src=prefix.with_suffix('.gz' if raw else '.jsonl')
        b=src.read_bytes()
        need(sha(b)==ref['index' if raw else 'review_jsonl'],str(src))
        if raw:
            rows=[[r[k] for k in ('family','slot','ply','id','q','z','quiet')] for r in json.loads(gzip.decompress(b))]
        else: rows=list(map(json.loads,b.splitlines()))
        ids=list(range(len(rows)));random.Random(int(s)).shuffle(ids)
        need(sha(json.dumps(ids,separators=(',',':')).encode())==ref['shuffle'],'shuffle')
        families=collections.defaultdict(list)
        diffs=[]
        for f,i,p,h,q,z,quiet in rows:
            need(0<=q<=1 and z in (0,.5,1) and p>=16,'row')
            families[f].append((i,z==.5))
            diffs.append((abs(q-z)/2,z==.5))
        need(len(families)==1024 and len({a[3] for a in rows})==16384,'size')
        for v in families.values():
            need(sorted(a for a,d in v)==list(range(16)) and len(set(d for a,d in v))==1,'slots')
        n=sum(int(draw) for _,draw in diffs)
        need(n==ref['draw_rows'],'draws')
        conf=json.loads((root/f'fit/A-{s}/config.json').read_text())
        for k in ('initial','index','shuffle','dev','freeze','lam','steps','batch','adam','power'):
            need(conf[k]=={**cfg,**ref,'lam':1,'freeze':cfg['freeze25']}[k],k)
        need(json.loads((root/f'fit/A-{s}/result.json').read_text())['weights']==ref['A_weights'],'A')
        result[s]=dict(file=src.name,rows=len(rows),draws=n,draw_families=n//16,mean_abs_target_change=math.fsum(x for x,d in diffs)/len(rows),decisive_share=math.fsum(x for x,d in diffs if not d)/math.fsum(x for x,d in diffs))
    return result
if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
