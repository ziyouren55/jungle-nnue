"""Resume J28 after the single approved WSL move without editing frozen inputs."""
from pathlib import Path
import sys
import time

from j28 import ctl

BACKUP = ctl.OUT / 'migration-20261222'
BEFORE = 'bf676bb46079dcedfb7bae044081d1dea721ab7246cb47dedb2ba31a832e9232'
AFTER = 'f6543d0244f2119ed80510f521ee9eeccbf73266578ab40c62af01c42343a360'
CMD = 'bash scripts/j28_migration.sh resume'


def adjustment():
    before = BACKUP / 'STATE.json'
    after = BACKUP / 'first-resume.json'
    ctl.require(ctl.sha(before) == BEFORE and ctl.sha(after) == AFTER, 'migration records')
    old, resumed = ctl.read(before), ctl.read(after)
    pause = ctl.START + old['active_seconds']
    credit = int(resumed['started'] - pause)
    original = ctl.read(ctl.OUT / 'clock.json')
    ctl.require(original['first_start'] == ctl.START and credit == 49912, 'clock')
    return dict(reason='用户授权仅补回 WSL 迁移停机时间，按整秒向下取整。首次恢复后的检查和后续停机均计时。',
                original=original, pause=pause, first_resume=resumed['started'],
                credit_seconds=credit, dispatch_until=original['dispatch_until'] + credit,
                deadline=original['deadline'] + credit, before_sha256=BEFORE, after_sha256=AFTER,
                resume_command=CMD,
                launcher={p.name: p.read_text() for p in (Path(__file__), Path(__file__).with_suffix('.sh'))})


def adjusted_elapsed(base, monotonic_delta, wall, credit, first):
    # The pre-adjustment checkpoint is the only one whose counter includes the move.
    prior = base - credit if first else base
    return round(max(prior + monotonic_delta, wall - ctl.START - credit), 2)


def resume():
    record = adjustment()
    file = ctl.OUT / 'migration.json'
    first = ctl.sha(ctl.STATE) == AFTER
    if file.exists():
        ctl.require(ctl.read(file) == record, 'changed migration record')
    else:
        ctl.require(first and ctl.STOP.exists(), 'unexpected recovery point')
        ctl.write(file, record)
    ctl.require((ctl.OUT / 'READY').exists(), 'not ready')
    ctl.CMD = CMD

    def elapsed():
        return adjusted_elapsed(ctl.base, time.monotonic() - ctl.start, time.time(),
                                record['credit_seconds'], first)

    def launch(mode):
        ctl.tick('已核验迁移时限，继续原冻结任务', first_start=ctl.START,
                 deadline=record['deadline'], dispatch_until=record['dispatch_until'],
                 migration_sha256=ctl.sha(file), resume_command=CMD)
        from jungle_nnue.j28.pipeline import run
        run()

    ctl.elapsed = elapsed
    ctl.main(launch)


if __name__ == '__main__':
    if sys.argv[1:] != ['resume']:
        raise SystemExit(CMD)
    resume()
