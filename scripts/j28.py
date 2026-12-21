"""Isolate J28, including spawned workers, from the earlier runs."""
import sys
import time
from jungle_nnue.c23 import control as ctl

kit=ctl.ROOT/'docs/external-reviews/attachments/2026-12-21-c27-c30'
sys.path.insert(0,str(kit))
ctl.KIT=ctl.ROOT/'docs/experiments/rl-j28'
ctl.OUT=ctl.ROOT/'artifacts/runs/rl-j28/20261221-v1'
ctl.CMD='bash scripts/j28.sh resume'
ctl.START=1797833502
ctl.CFG=ctl.read(kit/'protocol.json')
ctl.PROTOCOL=ctl.sha(kit/'protocol.json')
ctl.CFG.update(deadline=ctl.START+86400,active_seconds=86400,no_new_games_after=82800,id='J28v1',
               c24_sha='6fcb57a111abae942bc9ac5bd78e5be28a152a7ef8cb754f3b73e3fa896aa7a5')
ctl.STATE=ctl.OUT/'STATE.json'
ctl.STOP=ctl.OUT/'STOP'


def launch(mode):
    ctl.tick('准备独立执行代码和测试',first_start=ctl.START,deadline=ctl.CFG['deadline'])
    while not (ctl.OUT/'READY').exists():
        ctl.check()
        time.sleep(5)
    from jungle_nnue.j28.pipeline import run
    run()


if __name__=='__main__':
    if sys.argv[1]=='verify':
        from jungle_nnue.j28.review import check
        print(check())
    else:
        ctl.main(launch)
