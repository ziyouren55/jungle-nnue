"""C27 is bounded separately. No scores are used to schedule later stages."""
import traceback
import budget
from .common import (OUT,CFG,read,write,sha,require,ctl,lock,setup,openings,mark,
                     identity,fingerprint,shutil)
from .dispatch import speed,timetable,matches,hardware
from .learn import recover27,train
from .collect import collect,history,forks


def c27(book,policy,tag):
    p=OUT/'c27.json'
    if p.exists():
        return
    limit=mark('c27',10800)
    ctl.tick('C27 旧谱扩训与预定赛程',stage='S1',c27_limit=limit)
    try:
        if not (OUT/'ready27.json').exists():
            recover27(limit)
        models=train({'p16':{1024:'B1',2048:'B2',4096:'B3',8192:'B4'},'p32':{2048:'B5'},
                      'p64':{4096:'B6',8192:'B7'}},limit,'c27')
        matches(timetable(book),models,limit,fingerprint([tag,models]),policy)
        write(p,dict(status='COMPLETE',elapsed=ctl.elapsed()-limit+10800))
    except TimeoutError:
        write(p,dict(status='INCOMPLETE',elapsed=ctl.elapsed()-limit+10800,progress=ctl.s['complete']))
    ctl.tick('C27 已封存',p)


def execute():
    ctl.tick('硬件、历史身份与恢复测试',stage='S0')
    setup()
    ctl.tick('队列排重及调度测速',stage='S1')
    book=openings()
    policy=speed(book)
    metadata={k:sha(OUT/k) for k in ['manifest.json','protocol.json','preflight.json','history.json',
        'prior.json','prior24.json','prior25.json','prior26.json','queues.gz','speed.json']}
    lock(OUT/'freeze.json',dict(inputs=metadata,protocol=CFG,policy=policy))
    tag=sha(OUT/'freeze.json')
    require(ctl.s['freeze_sha256'] in (None,tag),'freeze')
    ctl.tick('主冻结完成',OUT/'freeze.json',freeze_sha256=tag,targets=dict(train=4096,fork=1024,exports=22))
    c27(book,policy,tag)
    h,protected=history(book)
    ctl.tick('C28 双线 G1 自对弈',stage='S2')
    accepted=collect(book,policy,tag,h,protected)
    ctl.tick('C29 覆盖与分支采集',stage='S3')
    if not (OUT/'contrast.json').exists():
        try:
            forks(accepted,h,protected,policy,tag)
        except (InterruptedError,TimeoutError):
            raise
        except Exception:
            write(OUT/'branch-error.txt',traceback.format_exc())
            if (OUT/'samples/W-2522.json').exists():
                train({a:{4096:a} for a in 'DW'},82800,'partial')
            raise
    del h,protected
    ctl.tick('四组训练与导出',stage='S4')
    models=train({a:{4096:a} for a in 'DWUT'},82800,'c30')
    ctl.tick('按计时选档',stage='S5')
    p=OUT/'budget.json'
    if not p.exists():
        rates=[]
        for k,base in [('external',3.084),('main',.735),('standard',4.968)]:
            choice=policy[k]
            v=choice.get('slower',base)
            rates.append(max(base if k=='standard' else .85*base,v))
        now=ctl.elapsed()
        write(p,dict(elapsed=now,rates=rates,**budget.decide(now,*rates)))
    decision=read(p)
    prof=decision['selected']
    if prof=='NONE':
        raise TimeoutError('NONE')
    a=next(t for t in decision['profiles'] if t['profile']==prof)
    table=timetable(book,a)
    schedule=lock(OUT/'schedule.json',dict(profile=prof,**{k:[r['seed'] for r in v[0]] for k,v in table.items()}))
    seal=lock(OUT/'match-freeze.json',dict(freeze=tag,roster=sha(OUT/'c30-roster.json'),schedule=sha(OUT/'schedule.json'),
            budget=sha(p),contrast=sha(OUT/'contrast.json')))
    ctl.tick('C30 换色评测',OUT/'match-freeze.json',profile=prof,games=a['total'])
    matches(table,models,82800,fingerprint(seal),policy)
    ctl.tick('S6 全量棋谱复盘与归档',stage='S6',pending_job=None)
    require(identity()==read(OUT/'manifest.json')['binding'],'changed binding')
    from .review import deliver
    deliver(book,a)


def run():
    try:
        execute()
    except Exception as e:
        if isinstance(e,InterruptedError) and ctl.STOP.exists():
            raise
        status='INCOMPLETE' if isinstance(e,(InterruptedError,TimeoutError)) else 'BLOCKED'
        write(OUT/'incident.txt',traceback.format_exc())
        print(traceback.format_exc(),flush=True)
        ctl.tick('保留现场，核对失败信息与未完成任务',OUT/'incident.txt',status=status,error=str(e)[:220])
        shutil.make_archive(str(OUT/status),'zip',root_dir=OUT,base_dir='blocks') if (OUT/'blocks').exists() else None
