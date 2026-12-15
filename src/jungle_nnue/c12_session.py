"""Local POSIX run lease. Budget counts active intervals, not downtime."""
import fcntl
import json
import os
import signal
import time
from .restart_matches import _write


class Session:
    def __init__(self, folder, identity, seconds, interval=2):
        self.folder = folder
        self.path = folder/'status.json'
        self.stop = folder/'STOP'
        self.identity = identity
        self.limit = seconds
        self.interval = interval

    def __enter__(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = (self.folder/'run.lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            old = json.loads(self.path.read_text()) if self.path.exists() else {}
            if old and (old['identity'] != self.identity or old['limit'] != self.limit):
                raise ValueError('run identity changed')
            self.base = old.get('used', 0)
            self.recovered = old.get('state') == 'running'
            if self.recovered:
                self.base += self.interval
            if self.base >= self.limit:
                raise TimeoutError('no active budget left')
            self.start = time.monotonic()
            self.attempt = old.get('attempt', 0) + 1
            self.stop.unlink(missing_ok=True)
            self.previous = {}
            for sig in (signal.SIGINT, signal.SIGTERM):
                self.previous[sig] = signal.signal(sig, lambda *_: self.stop.touch())
            self.progress = {}
            self.save('running')
            return self
        except BaseException:
            self.lock.close()
            raise

    def remaining(self):
        return self.limit - self.base - (time.monotonic() - self.start)

    def pulse(self, **details):
        self.progress.update(details)
        self.save('running')
        if self.remaining() <= 0:
            self.stop.touch()
        return self.stop.exists()

    def save(self, state):
        data = dict(identity=self.identity, state=state, pid=os.getpid(),
                    limit=self.limit, used=self.limit-self.remaining(), prior=self.base,
                    heartbeat=time.time(), attempt=self.attempt, recovered=self.recovered,
                    progress=self.progress)
        _write(self.path, data)
        if not self.progress or state != 'running':
            with (self.folder/'sessions.jsonl').open('a') as log:
                print(json.dumps(data), file=log)

    def __exit__(self, kind, value, tb):
        try:
            state = 'failed' if kind else 'paused' if self.stop.exists() else 'completed'
            if self.remaining() <= 0:
                state = 'expired'
            self.save(state)
        finally:
            for sig, handler in self.previous.items():
                signal.signal(sig, handler)
            self.lock.close()
