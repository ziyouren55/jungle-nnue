"""Dedicated C24 process entry. Spawn workers bind the same isolated paths."""
from jungle_nnue.c23 import control as ctl

ctl.KIT=ctl.ROOT/'docs/experiments/rl-c24'
ctl.OUT=ctl.ROOT/'artifacts/runs/rl-c24/20261220-v1'
ctl.CMD='bash scripts/c24.sh resume'
ctl.START=1797770000
ctl.CFG=ctl.read(ctl.KIT/'protocol.json')
ctl.PROTOCOL=ctl.sha(ctl.KIT/'protocol.json')
ctl.STATE=ctl.OUT/'STATE.json'
ctl.STOP=ctl.OUT/'STOP'

if __name__=='__main__':
    from jungle_nnue.c24.pipeline import run
    ctl.main(run)
