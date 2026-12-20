"""C23 standalone supervisor and durable heartbeat."""
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback

ROOT=Path(__file__).resolve().parents[3]
KIT=ROOT/'docs/external-reviews/attachments/2026-12-20-c23'
OUT=ROOT/'artifacts/runs/rl-c23/20261220-v1'
CMD='bash scripts/c23.sh resume'
START=1797755340
def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):
            h.update(block)
    return h.hexdigest()

def require(v,msg):
    if not v:
        raise ValueError(msg)

def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    buf=x if isinstance(x,bytes) else (x if isinstance(x,str) else json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    tmp=p.with_name(p.name+f'.{os.getpid()}.{threading.get_ident()}.tmp')
    with tmp.open('wb') as h:
        h.write(buf)
        h.flush()
        os.fsync(h.fileno())
    tmp.replace(p)

CFG=read(KIT/'protocol.json')
PROTOCOL=sha(KIT/'protocol.json')
STATE=OUT/'STATE.json'
STOP=OUT/'STOP'
lock=threading.RLock()
s={}
def elapsed():
    value=base+time.monotonic()-start
    if 'deadline' in CFG:
        value=max(value,time.time()-START)
    return round(value,2)

def tick(action=None,artifact=None,**changes):
    with lock:
        now=dt.datetime.now(dt.timezone.utc).isoformat()
        s.update(active_seconds=elapsed(),clock_last_utc=now,heartbeat_utc=now,**changes)
        if action:
            s.update(next_action=action)
        if artifact:
            s.update(last_verified_artifact=str(artifact.relative_to(OUT)),last_verified_sha256=sha(artifact))
        write(STATE,s)
        write(OUT/'NEXT.md',f"""{OUT.name} / {PROTOCOL} / {s['stage']} {s['status']}
{s['profile']} / {elapsed()} 秒 / 剩余 {max(0,CFG.get("active_seconds",43200)-elapsed()):.1f} 秒
{s['last_verified_artifact']} / {s['last_verified_sha256']}
{s['complete']} / {s.get('targets')} / 失败 {len(s['failed_jobs'])}
{s['next_action']}
{CMD}
{s.get('error') or '无阻塞，H0 只读'}
{now} / run.log / PID {os.getpid()}
""")
        with (OUT/'events.jsonl').open('a') as h:
            print(json.dumps([now,elapsed(),s['stage'],s['status'],s['next_action'],s['complete']],ensure_ascii=False),file=h)

def check():
    if STOP.exists() or elapsed()>=CFG.get("no_new_games_after",41400):
        raise InterruptedError('STOP' if STOP.exists() else 'budget')

def heartbeat():
    last=time.monotonic()
    while True:
        time.sleep(60)
        tick()
        if elapsed()>=CFG.get("active_seconds",43200):
            tick('只读核验已完成结果',status='TIME_LIMIT')
            os.killpg(os.getpgrp(),15)
        if time.monotonic()-last>=900:
            print(s['stage'],elapsed(),s['complete'],flush=True)
            last=time.monotonic()

def main(run=None):
    global start,base,s
    OUT.mkdir(exist_ok=True,parents=True)
    mode=sys.argv[1]
    if mode=='status':
        print((OUT/'NEXT.md').read_text())
        return
    if mode=='STOP':
        STOP.touch()
        return
    lease=(OUT/'lock').open('a')
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    start=time.monotonic()
    if STATE.exists():
        s=read(STATE)
        require(s['protocol_sha256']==PROTOCOL,'protocol')
        if s['status']=='COMPLETE':
            return
        base=s['active_seconds']+(60 if s['status']=='RUNNING' else 0)
    else:
        base=max(0,time.time()-START)
        s=read(KIT/'STATE.template.json')
        s.update(protocol_sha256=PROTOCOL,run_id=OUT.name,resume_command=CMD)
    if not (OUT/'manifest.json').exists():
        base=max(base,time.time()-START)
    if mode=='resume':
        STOP.unlink(missing_ok=True)
    tick('核验阶段身份并执行当前任务',status='RUNNING',pid=os.getpid(),cwd=str(ROOT),
         command=sys.argv,started=time.time(),error=None)
    threading.Thread(target=heartbeat,daemon=True).start()
    try:
        if mode=='prepare' or (run is None and mode=='resume' and not (OUT/'manifest.json').exists() and not (OUT/'READY').exists()):
            tick('实现并检验 C23 独立入口，等待本地代码就绪')
            while not (OUT/'READY').exists():
                check()
                time.sleep(5)
        check()
        if run is None:
            from .pipeline import run
        run(mode)
    except InterruptedError as err:
        tick('恢复当前阶段' if STOP.exists() else '复核封存部分结果',status='PAUSED',error=str(err))
    except BaseException as err:
        traceback.print_exc()
        tick('核验错误并在冻结参数下恢复',status='BLOCKED' if CFG.get('id')=='C26-v1' else 'ERROR',error=str(err)[:240].replace('\n',' '))
        raise
