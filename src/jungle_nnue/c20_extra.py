"""Supplemental fixed prefix probes, outside main paired comparisons."""
import re
import time
from .c20_history import (e, f, OUT, read, save, require, position_hash, remaining, Game,
                          adjudicate, legal_moves, act, go, DENS)
from .c20_branches import prefix, probe, ask


def run():
    e.setup()
    roots={r['game_id']:r for r in read(OUT/'roots.json')}
    doc=next((f.ROOT/'docs/external-reviews').glob('2026-12-19-ai-review-c20*'))
    entries=[]
    for line in doc.read_text().splitlines():
        if re.search(r'`[a-f0-9]{14}`',line):
            gid,k,move,nc,rem,sha=map(str.strip,line.strip('|').split('|'))
            entries.append((gid,int(k),int(nc),int(rem),sha.strip('`')))
    require(len(entries)==27,'appendix')
    for gid,r in roots.items():
        if gid.startswith('D10') and r['result']==-1:
            entries.extend((gid,r['n']-j,None,None,None) for j in (19,15,7,3) if r['n']-j>16)
    stamp=str(time.time_ns())
    with f.TeacherSession(f.DROOT,f.TEACHER,OUT/'logs'/('extra'+stamp),time.perf_counter()+760) as teacher:
        for gid,k,nc,rem,sha in entries:
            row=roots[gid]
            path=f'extra/{gid}-{k}.json'
            if (OUT/path).exists():
                continue
            g=read(OUT/'games'/(gid+'.json'))
            game=prefix(g['log'],k-1)
            p=game.position
            h=position_hash(p)
            require(p.side==row['side'] and not adjudicate(p),'wrong turn')
            if sha:
                require(h.startswith(sha) and p.no_capture==nc and remaining(p)==rem,'appendix mismatch')
            if k==row['k']:
                continue
            row=dict(row,k=k,hash=h,nc=p.no_capture,R=remaining(p))
            N=read(OUT/'budget.json')[row['tier']+'-'+row['model']]
            save(path,probe(row,g,game,teacher,N,'extra-'+gid+'-'+str(k)))
            print(gid,k,flush=True)
        for gid,k in [('T100-120',332),('T100-055',211)]:
            game=prefix(read(OUT/'games'/(gid+'.json'))['log'],k-1)
            with f.Misty(f.binary,OUT/'logs'/('role'+gid+stamp+'.err')) as m:
                a=m.choose(game.position,f.TIER)
            b=ask(teacher,game,'role-'+gid,10)
            save('extra/role-'+gid+'.json',dict(k=k,misty=a,D10=b,hash=position_hash(game.position)))


if __name__=='__main__':
    run()
