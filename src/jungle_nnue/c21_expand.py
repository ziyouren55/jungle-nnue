"""Run the independently sampled C21 extension in a separate process."""
import fcntl
import sys
from . import c21


if __name__=='__main__':
    previous=c21.OUT
    c21.OUT=previous.parent/'20261220-v2'
    (c21.OUT/'logs').mkdir(parents=True,exist_ok=True)
    with (c21.OUT/'lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1:]==['report']:
            from .c21_analysis import analyze
            analyze()
        elif sys.argv[1:]==['export']:
            from .c21_export import run
            run()
        elif not sys.argv[1:]:
            c21.run(previous)
        else:
            raise SystemExit('expected [report|export]')
