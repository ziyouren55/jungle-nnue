"""Dedicated C25 process entry. Spawn workers bind the same isolated paths."""
from jungle_nnue.c23 import control as ctl

ctl.KIT=ctl.ROOT/'docs/experiments/rl-c25'
ctl.OUT=ctl.ROOT/'artifacts/runs/rl-c25/20261221-v1'
ctl.CMD='bash scripts/c25.sh resume'
ctl.START=1797784812
ctl.CFG=ctl.read(ctl.KIT/'protocol.json')
ctl.PROTOCOL=ctl.sha(ctl.KIT/'protocol.json')
ctl.STATE=ctl.OUT/'STATE.json'
ctl.STOP=ctl.OUT/'STOP'

if __name__=='__main__':
    from jungle_nnue.c25.pipeline import run
    ctl.main(run)
