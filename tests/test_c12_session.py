import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from jungle_nnue.c12_session import Session


class SmokeTiming(unittest.TestCase):
    def test_pause_then_resume_after_old_deadline(self):
        with tempfile.TemporaryDirectory() as tmp, patch('time.monotonic') as now:
            folder = Path(tmp)
            now.return_value = 1
            with Session(folder, 'test', 120) as run:
                now.return_value = 11
                with self.assertRaises(BlockingIOError):
                    with Session(folder,'test',120):
                        self.fail('concurrent writer')
                run.stop.touch()
                self.assertTrue(run.pulse(step=1))
            self.assertEqual(json.loads(run.path.read_text())['state'], 'paused')
            now.return_value = 600
            with self.assertRaises(ValueError):
                with Session(folder,'changed',120):
                    self.fail('mismatched identity')
            with Session(folder,'test',120) as run:
                self.assertEqual(run.remaining(),110)
                self.assertFalse(run.stop.exists())
                now.return_value = 711
                self.assertTrue(run.pulse())
            with self.assertRaises(TimeoutError):
                with Session(folder,'test',120):
                    self.fail('expired budget')

    def test_crashed_process_charged_one_tick(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with Session(folder,'test',120) as run:
                run.pulse(step=7)
                prior = run.path.read_text()
            run.path.write_text(prior)
            with Session(folder,'test',120) as run:
                self.assertTrue(run.recovered)
                self.assertAlmostEqual(run.base,json.loads(prior)['used']+2)
