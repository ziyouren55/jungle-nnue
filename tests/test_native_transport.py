import json
import sys
import time
import unittest

from jungle_nnue.engine.native_transport import SCHEMA, request


class NativeTransportTests(unittest.TestCase):
    def command(self, source):
        return [sys.executable,'-c',source]

    def test_crash_and_truncated_response_are_faults(self):
        with self.assertRaisesRegex(RuntimeError,'worker exited 7'):
            request(self.command('import os; os._exit(7)'),{},'test',1)
        with self.assertRaises(ValueError):
            request(self.command("print('{')"),{},'test',1)

    def test_hard_timeout_and_cancel_terminate_worker(self):
        start=time.monotonic()
        with self.assertRaises(TimeoutError):
            request(self.command('import time; time.sleep(5)'),{},'test',.05)
        with self.assertRaises(InterruptedError):
            request(self.command('import time; time.sleep(5)'),{},'test',1,lambda:True)
        self.assertLess(time.monotonic()-start,1)

    def test_forged_identity_is_rejected(self):
        reply=json.dumps(dict(schema=SCHEMA,identity='other',data={}))
        with self.assertRaisesRegex(ValueError,'identity'):
            request(self.command('print('+repr(reply)+')'),{},'test',1)
