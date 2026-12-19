"""Independently refresh C20 reports at group boundaries. Never launches live games."""
import fcntl
import time
import traceback
from .c20_history import OUT, read, save
from .c20_report import pack
from .c20_pressure import divergences


def complete():
    return sum(all((OUT/'branches'/(r['game_id']+'-'+a+'.json')).is_file() for a in 'ABCD')
               for r in read(OUT/'roots.json'))


def run():
    prior=0
    while True:
        with (OUT/'scheduler.lock').open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                stopped=True
            except BlockingIOError:
                stopped=False
        count=complete()
        if count>prior or stopped:
            try:
                divergences()
            except Exception:
                traceback.print_exc()
            pack()
            prior=count
        if stopped:
            save('finished.json',dict(complete=count,requested=len(read(OUT/'roots.json')),
                                       status='complete' if count==38 else 'partial',
                                       archive=read(OUT/'archive.json')))
            return
        time.sleep(45)


if __name__=='__main__':
    with (OUT/'report.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
