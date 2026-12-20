"""Process-local binding for C26 and all spawned workers."""
import sys
from jungle_nnue.c23 import control as ctl

ctl.KIT=ctl.ROOT/'docs/experiments/rl-c26'
ctl.OUT=ctl.ROOT/'artifacts/runs/rl-c26/20261221-v1'
ctl.CMD='bash scripts/c26.sh resume'
ctl.START=1797810021
source=ctl.ROOT/'docs/external-reviews/attachments/2026-12-21-c26/protocol.json'
ctl.CFG=ctl.read(source)
ctl.PROTOCOL=ctl.sha(source)
ctl.CFG.update(deadline=ctl.START+43200,active_seconds=43200,no_new_games_after=41400,
               c24_sha=ctl.CFG['archives']['C24']['sha256'],
               prior='2487e02b771b562c2d8065cf1ee6c06b8b2844248a23438c592bc441b5688642',
               pairs=['B-A'],external_arms=['A','B','Mix'])
ctl.STATE=ctl.OUT/'STATE.json'
ctl.STOP=ctl.OUT/'STOP'

if __name__=='__main__':
    from jungle_nnue.c26.pipeline import run
    if sys.argv[1]=='verify':
        from jungle_nnue.c26.review import check_zip
        print(check_zip())
    else:
        ctl.main(run)
