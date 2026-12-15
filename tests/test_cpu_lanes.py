from collections import defaultdict
from threading import Lock
import time
import unittest

from jungle_nnue.engine.cpu_lanes import run_lanes, verify_intervals


class CPULanesTests(unittest.TestCase):
    def test_uneven_jobs_keep_one_inflight_per_cpu_and_save_every_result(self):
        lock, active, maxima, records = Lock(), defaultdict(int), defaultdict(int), []

        def job(task, cpu, stop):
            with lock:
                active[cpu] += 1
                maxima[cpu] = max(maxima[cpu], active[cpu])
            time.sleep(.02 if task % 3 else .06)
            with lock:
                active[cpu] -= 1
            return {'id': task, 'cpu': cpu}

        def save(item, interval):
            records.append(dict(item, lane=interval))

        run_lanes(range(12), [0, 2, 4], job, save)
        self.assertEqual(sorted(x['id'] for x in records), list(range(12)))
        self.assertEqual(dict(maxima), {0: 1, 2: 1, 4: 1})
        verify_intervals(records)
        records[1]['lane'] = dict(records[0]['lane'])
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            verify_intervals(records)

    def test_lane_fault_is_reported_and_duplicate_cores_are_rejected(self):
        def fail(*_):
            raise RuntimeError('native fault')
        with self.assertRaisesRegex(RuntimeError, 'native fault'):
            run_lanes([0], [2], fail, lambda *_: None)
        with self.assertRaises(ValueError):
            run_lanes([0, 1], [2, 2], fail, lambda *_: None)
