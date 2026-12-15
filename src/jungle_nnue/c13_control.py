"""C13 cumulative budget and pause coordinator. One subprocess per phase."""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from .c12_session import Session
from .restart_matches import _write

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'configs/experiments/rl-c13/v1.json'
FOLLOW = os.environ.get('C13_RETENTION')=='1'
if FOLLOW:
    CONFIG=CONFIG.with_name('retention.json')
CFG = json.loads(CONFIG.read_text())
BASE = ROOT/CFG['output']
TEST = os.environ.get('C13_REHEARSE') == '1'
if TEST:
    BASE = BASE.parent/(BASE.name+'-rehearsal2')


def read(path):
    return json.loads(path.read_text())


def status(pause):
    if not (BASE/'status.json').exists():
        print('尚未启动',BASE)
        return
    with (BASE/'run.lock').open('r') as f:
        try:
            fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
            live=False
        except BlockingIOError:
            live=True
    if pause and live:
        (BASE/'STOP').touch()
        print('已请求暂停，请等待 paused')
    data=read(BASE/'status.json')
    print(BASE, data['state'] if live or data['state']!='running' else 'interrupted',
          'active',live,'剩余秒数',round(data['limit']-data['used']),
          '心跳',time.strftime('%F %T',time.localtime(data['heartbeat'])))
    print(data['progress'])
    if live and (BASE/'STOP').exists():
        print('正在停止，等待工作进程退出')
    if (BASE/'halt.json').exists():
        print(read(BASE/'halt.json'))


def run():
    from .data.supervision_study import committed_config
    committed_config(ROOT,CONFIG)
    git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    phases=['testA','testB'] if TEST else ['sources','split','openings','trial','probe','fitA','tacticsA','A','fitB','tacticsB','B','archive']
    if FOLLOW:
        assert not TEST
        phases=['fitC','tacticsC','C']
    with Session(BASE,dict(git=git,cfg=CFG,test=TEST),600 if TEST else CFG['seconds']) as lease:
        progress=BASE/'progress.json'
        for stage in phases:
            if lease.stop.exists():
                return
            marker=BASE/(stage+'.done.json')
            if marker.exists():
                if read(marker).get('halt'):
                    break
                continue
            if (BASE/'halt.json').exists() and stage!='archive':
                continue
            left=lease.remaining()-(0 if TEST or stage=='archive' else CFG['reserve'])
            if left<15:
                lease.stop.touch()
                print('budget reserve reached',stage)
                return
            print(time.strftime('%F %T'),stage,'remaining',round(lease.remaining()),flush=True)
            _write(progress,dict(stage=stage))
            lease.progress={}
            lease.pulse(stage=stage)
            env=dict(os.environ,C13_DEADLINE=str(time.time()+left),C13_USED=str(lease.limit-lease.remaining()))
            proc=subprocess.Popen([sys.executable,'-Bu','-m','jungle_nnue.c13_pipeline',stage],
                    cwd=ROOT,env=env,pass_fds=(lease.lock.fileno(),))
            while proc.poll() is None:
                lease.pulse(**read(progress))
                if time.time()>=float(env['C13_DEADLINE']):
                    lease.stop.touch()
                time.sleep(.5)
            lease.pulse(**read(progress))
            if proc.returncode!=0:
                raise RuntimeError((stage,proc.returncode))
            if lease.stop.exists():
                return
            if not marker.exists():
                raise RuntimeError('missing stage marker '+stage)
            if TEST and stage=='testA' and lease.attempt==2:
                lease.stop.touch()
                return
        lease.pulse(stage='finished',halted=(BASE/'halt.json').exists())
        print('finished', BASE,flush=True)


if __name__=='__main__':
    action=sys.argv[1]
    if action=='run':
        run()
    elif action in ('status','pause'):
        status(action=='pause')
    else:
        raise SystemExit('run | pause | status')
