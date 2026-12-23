"""Bundle verified archives alongside a small standalone review and the casebook."""
import hashlib
from pathlib import Path
import json
import zipfile
from j30_casebook import BASE, DEST, render

ROOT=BASE.parents[1]
DOC=ROOT/'docs/experiments'
RUNS={'C27-C30':BASE/'rl-j28/20261221-v1','night':DEST,'cycle':BASE/'rl-j30-cycle/20261223-v1',
      'nodes':BASE/'rl-j30-nodes/20261223-v1','recheck':BASE/'rl-j30-recheck/20261223-v1'}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def package(p, members):
    temp=p.with_suffix('.part')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        checks=[]
        for k,v in members.items():
            b=v.read_bytes() if isinstance(v,Path) else v
            c=zipfile.ZIP_STORED if k.endswith('.zip') else zipfile.ZIP_DEFLATED
            z.writestr(k,b,compress_type=c)
            checks.append(digest(b)+'  '+k+'\n')
        z.writestr('SHA256SUMS',''.join(checks))
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
        for line in z.read('SHA256SUMS').decode().splitlines():
            h,k=line.split('  ',1)
            assert digest(z.read(k))==h
    temp.replace(p)
    return dict(name=p.name,size=p.stat().st_size,sha256=digest(p.read_bytes()))


def main():
    brief={'00-START.md':DOC/'rl-j30-night/handoff.md'}
    large={}
    for label,d in RUNS.items():
        state=json.loads((d/'STATE.json').read_bytes())
        assert state['status']=='COMPLETE',label
        meta=json.loads((d/'archive.json').read_bytes())
        p=d/meta['name']
        assert digest(p.read_bytes())==meta['sha256']
        large['replay/'+p.name]=p
        for name in ['archive.json','verified.json']:
            brief[f'{label}/{name}']=d/name
        with zipfile.ZipFile(p) as a:
            assert a.testzip() is None
            for item in a.read('SHA256SUMS').decode().splitlines():
                h,k=item.split('  ',1)
                assert h==digest(a.read(k)),k
            for k in ('00-START.md','scores.json','contrast.json','cycles.json','decision.json',
                      'matches/hits.json','hits.json','c27/results.json','c27/hits.json','stage_times.json',
                      'budget.json','coverage-2521.json','coverage-2522.json','jsonl-repair.json',
                      'history-audit.json','migration.json','probe-recovery.json'):
                if k in a.namelist():
                    brief[f'{label}/{k}']=a.read(k)
    render()
    for k in ('sensitivity.json','J30-cycle-replay.html','cycle-cases.csv'):
        brief[k]=DEST/k
    for folder in ['rl-j28','rl-j30-night']:
        for p in sorted((DOC/folder).glob('*.md')):
            if p.name!='handoff.md':
                brief['docs/experiments/'+folder+'/'+p.name]=p
    for p in (ROOT/'docs/external-reviews/attachments/2026-12-21-c27-c30').glob('*.md'):
        brief[str(p.relative_to(ROOT))]=p
    for path in ['j30_night','j30_nodes','j30_recheck','j30_cycle']:
        for p in sorted((ROOT/'scripts'/path).iterdir()):
            if p.suffix in ('.sh','.py'):
                large[str(p.relative_to(ROOT))]=p
    for name in ['j30_postcheck.py','j30_casebook.py','j30_casebook.html','j30_handoff.py','j28_recover_timing.py',
                 'j28_migration.sh','j28_migration.py']:
        large['scripts/'+name]=ROOT/'scripts'/name
    info=[package(DEST/'J30-brief-20261223.zip',brief),
          package(DEST/'J30-handoff-20261223.zip',{**brief,**large})]
    text=json.dumps(info,indent=2)
    print(text)
    (DEST/'handoff.json').write_text(text+'\n')


if __name__=='__main__':
    main()
