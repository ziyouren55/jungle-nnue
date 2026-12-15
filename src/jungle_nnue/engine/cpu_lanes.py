"""One sequential queue per CPU, with results committed by the host thread."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from queue import Queue, Empty
from threading import Event
import time


def run_lanes(tasks, cpus, job, consume, cancel=lambda: False):
    tasks, cpus = list(tasks), list(cpus)
    if not cpus or len(set(cpus)) != len(cpus) or len(set(tasks)) != len(tasks):
        raise ValueError('CPU lanes and task IDs must be unique')
    results, stopping = Queue(), Event()
    stopped = lambda: stopping.is_set() or cancel()

    def lane(cpu, ids):
        for task in ids:
            if stopped():
                raise InterruptedError('CPU lane cancelled')
            start = time.monotonic()
            value = job(task, cpu, stopped)
            end = time.monotonic()
            results.put((value, dict(cpu=cpu, started=start, finished=end)))

    try:
        with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
            pending = {pool.submit(lane, cpu, tasks[i::len(cpus)])
                       for i, cpu in enumerate(cpus) if tasks[i::len(cpus)]}
            try:
                while pending:
                    done, pending = wait(pending, timeout=.05, return_when=FIRST_COMPLETED)
                    while True:
                        try:
                            value, interval = results.get_nowait()
                        except Empty:
                            break
                        consume(value, interval)
                    for future in done:
                        future.result()
                while not results.empty():
                    consume(*results.get_nowait())
            finally:
                stopping.set()
    finally:
        stopping.set()


def verify_intervals(records):
    by_cpu = {}
    for record in records:
        interval = record['lane']
        if interval['started'] >= interval['finished']:
            raise ValueError('invalid CPU interval')
        by_cpu.setdefault(interval['cpu'], []).append(interval)
    for intervals in by_cpu.values():
        ordered = sorted(intervals, key=lambda x: x['started'])
        if any(a['finished'] > b['started'] for a, b in zip(ordered, ordered[1:])):
            raise ValueError('overlapping CPU jobs')
