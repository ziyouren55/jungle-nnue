"""Publication boundaries independent of the C13 training pipeline."""
import csv
from hashlib import sha256
import importlib.util
from pathlib import Path
import tempfile
import unittest
import zipfile


spec = importlib.util.spec_from_file_location(
    'c13_review', Path(__file__).resolve().parents[1] / 'scripts/export_c13_review.py')
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


class C13ReviewTests(unittest.TestCase):
    def fixture(self, path, colours=('black', 'white')):
        rows = [dict(opening_family=7, included=1, score_left=score, wdl=wdl,
                     legal_replay_status='passed', overlap=False, pairing='student/control',
                     color_left=colour)
                for colour, score, wdl in zip(colours, (1, .5), ('W', 'D'))]
        rows += [dict(rows[0], opening_family=9, included=0, overlap=True)]
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        return dict(rejected=[9], valid=2, families=[7], paired={},
                    pairs={'student/control': dict(by_family=[.75], mean=.75,
                                                  wins=1, draws=1, losses=0, ci95=[.5, 1])})

    def test_excluded_collision_is_retained_but_not_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'games.csv'
            result = review.check_stage(path, self.fixture(path))
            self.assertEqual((result['records'], result['valid'], result['excluded']), (3, 2, 1))

    def test_duplicate_colour_and_changed_score_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'games.csv'
            with self.assertRaisesRegex(ValueError, 'duplicate game identity'):
                review.check_stage(path, self.fixture(path, ('black', 'black')))
            summary = self.fixture(path)
            path.write_text(path.read_text().replace('0.5,D', '1.0,D'))
            with self.assertRaisesRegex(ValueError, 'WDL score differs'):
                review.check_stage(path, summary)

    def package(self, path, missing=False, protected=False, bad_hash=False):
        files = {review.REPORT: b'report', review.EVIDENCE: b'{}'}
        files.update({stage + '/evaluation/games.csv': b'csv' for stage in ('A', 'B', 'C')})
        if missing:
            del files['C/evaluation/games.csv']
        if protected:
            files['C/data/sealed.jsonl'] = b'private positions'
        manifest = ''.join(sha256(value).hexdigest() + '  ' + name + '\n'
                           for name, value in sorted(files.items()))
        if bad_hash:
            files[review.REPORT] = b'changed'
        with zipfile.ZipFile(path, 'w') as archive:
            for name, value in files.items():
                archive.writestr(name, value)
            archive.writestr('manifest.sha256', manifest)

    def test_package_requires_C_and_excludes_protected_positions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'review.zip'
            self.package(path, missing=True)
            with self.assertRaisesRegex(ValueError, 'missing stage: C'):
                review.verify_package(path)
            self.package(path, protected=True)
            with self.assertRaisesRegex(ValueError, 'protected payload'):
                review.verify_package(path)

    def test_manifest_detects_changed_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'review.zip'
            self.package(path, bad_hash=True)
            with self.assertRaisesRegex(ValueError, 'member hash differs'):
                review.verify_package(path)
