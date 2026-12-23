"""No real weights, project data or device required for ledger transactions."""
import importlib.util
import sqlite3
import unittest
from pathlib import Path

def registration():
    script=Path(__file__).resolve().parents[1]/'scripts/j31/ledger.py'
    spec=importlib.util.spec_from_file_location('j31_ledger',script)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.register

class QueueTest(unittest.TestCase):
    def test_reissue_and_conflict(self):
        register=registration()
        with sqlite3.connect(':memory:') as db:
            rows=[('one','a',['k1','k2'])]
            self.assertEqual(register(db,'A','rel','q',rows),1)
            self.assertEqual(register(db,'A','rel','q',rows),0)
            with self.assertRaises(ValueError):
                register(db,'B','rel','q2',[('two','b',['k3']),*rows])
            with self.assertRaises(sqlite3.IntegrityError):
                register(db,'B','rel','q2',[('two','b',['k1'])])
            self.assertEqual(db.execute('select count(*) from issued').fetchone()[0],1)
            self.assertEqual(db.execute('select count(*) from reserved').fetchone()[0],2)
