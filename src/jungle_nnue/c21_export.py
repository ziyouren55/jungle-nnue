"""C21 compact export and independent extraction checks."""
import csv
import json
import tempfile
import zipfile
import subprocess
import hashlib
from pathlib import Path
from collections import Counter
from .c21 import OUT, f, read, save, require, Game, legal_moves, act
from .captures import TRAPS
from .c21_analysis import sheet
from .c21_verify import verify


def run():
    docs=f.ROOT/'docs/experiments/rl-c21'
    if 'cohort' in read(OUT/'book.json')['rows'][0]:
        docs=docs/'expansion'
    records={}
    calls=Counter()
    for sub in (OUT/'logs').glob('cuda-*'):
        with (sub/'requests.jsonl').open() as r,(sub/'responses.jsonl').open() as s:
            for req,ans in zip(r,s,strict=True):
                a,b=json.loads(req),json.loads(ans)
                require(a['id']==b['id'] and len(b['search_stages'])==2 and all(
                    v['values']['visits']==a['visits'] for v in b['search_stages']),'teacher budget')
                records[a['id']]=(a,b['chosen_move'])
                calls[a['visits']]+=1
    used=set()
    def check(t,log,i):
        a,m=records[t['id']]
        require(a['initial']==log['initial'] and a['moves']==[x['move'] for x in log['moves'][:i]]
                and t['move']==m,'teacher future or mismatch')
        used.add(t['id'])
    for path in (OUT/'teachers').glob('*.json'):
        parent=read(OUT/('references' if 'p' in path.stem else 'games')/(path.stem.split('p')[0]+'.json'))
        check(read(path)['choice'],parent['log'],read(OUT/'ranks'/path.name)['ply'])
    guards=[]
    for sub in ('games','references','branches'):
        for path in (OUT/sub).glob('*.json'):
            game=read(path)
            for i,t in enumerate(game['turns'],game['start']):
                if t['actor'] in ('D10','D64'):
                    check(t,game['log'],i)
            g=Game.replay(game['log'])
            for j in range(game['start'],len(g.moves)-2):
                m,r,z=g.moves[j:j+3]
                p,q,h=g.positions[j:j+3]
                if m.target in TRAPS[-p.side] and r.target==m.target:
                    guards.append(dict(game=path.stem,kind=sub,k=j+1,first=act(p,m),reply=act(q,r),next=act(h,z),
                        change='same' if z.target==m.target else 'switch' if z.target in TRAPS[-p.side] else 'other',
                        possible=[act(h,x) for x in legal_moves(h) if x.target in TRAPS[-p.side]]))
    sheet('guards',guards)
    require(len(used)==len(records),'unused teacher calls')
    checkdata=dict(teacher_prefixes=len(used),D10=calls[10],D64=calls[64],failed=[],**verify(OUT))
    save('audit.json',checkdata)
    dest=OUT/('C21-AI-lite-'+OUT.name+'.zip')
    files={}
    for p in OUT.rglob('*'):
        if p.is_file() and p.suffix in ('.json','.csv','.jsonl','.log') and 'logs' not in p.parts and p.name!='archive.json':
            files[str(p.relative_to(OUT))]=p.read_bytes()
    for p in docs.glob('*.md'):
        files[p.name]=p.read_bytes()
        (OUT/p.name).write_bytes(p.read_bytes())
    for p in Path(__file__).parent.glob('c21*.py'):
        files['scripts/'+p.name]=p.read_bytes()
    files['scripts/changes.patch']=subprocess.check_output(['git','diff','42586b2','HEAD','--','src/jungle_nnue/c21*.py'])
    files['checksums.sha256']=''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n' for k,v in sorted(files.items())).encode()
    temp=dest.with_suffix('.part')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for k,v in files.items():
            z.writestr(k,v)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp,zipfile.ZipFile(temp) as z:
        z.extractall(tmp)
        require(z.testzip() is None and all((Path(tmp)/k).read_bytes()==v for k,v in files.items()),'crc')
        subprocess.run(['sha256sum','-c','--quiet','checksums.sha256'],cwd=tmp,check=True)
        result=json.loads(subprocess.check_output(['python3','-B','scripts/c21_metrics.py','.'],cwd=tmp))
        require(result==read(OUT/'summary.json'),'independent stats')
        print(verify(Path(tmp)),checkdata)
    temp.replace(dest)
    save('archive.json',dict(file=dest.name,size=dest.stat().st_size,sha256=f.sha256_file(dest),files=len(files)))
    print(read(OUT/'archive.json'))


if __name__=='__main__':
    run()
