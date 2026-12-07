"""Score the frozen BrainKing pack on WSL and retain unassigned, resumable labels."""

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import time
import uuid
import zlib

from .development import sha256_file
from .label_production import audit_saved, immutable_jsonl, jsonl, teacher_binding
from .label_store import canonical_json, request_key
from .teacher_session import TeacherSession
from ..engine.game import position_hash
from ..engine.rules import adjudicate
from ..engine.teacher import checked_request


PROTOCOL = 'configs/experiments/teacher-cuda-production-v1.json'
PACK = 'artifacts/data/brainking-50k/2026-12-06/prepared-v2'
OUTPUT = 'artifacts/data/brainking-50k/2026-12-06/cuda-labels-v1'
PILOT = 64
TOTAL = 50000
SEGMENT = 512
DISK_RESERVE = 8 * 1024**3


def new_plan(root):
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=root, text=True).strip():
        raise ValueError('Run from the committed BrainKing labeling checkout.')
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    cfg, spec = teacher_binding(root, PROTOCOL)
    pack = root / PACK
    manifest = json.loads((pack / 'manifest.json').read_text())
    if manifest['schema'] != 'jungle-brainking-materialized-v1' or manifest['counts']['positions'] != TOTAL:
        raise ValueError('Unexpected BrainKing pack.')
    hashes = {name: sha256_file(pack / name) for name in ('candidates.jsonl', 'native-inspect-requests.jsonl')}
    if any(manifest['files'][name]['sha256'] != digest for name, digest in hashes.items()):
        raise ValueError('BrainKing pack no longer matches its manifest.')
    gate = [row['id'] for row in jsonl(pack / 'native-inspect-requests.jsonl')]
    if len(gate) != len(set(gate)) or not 0 < len(gate) <= PILOT:
        raise ValueError('Invalid native inspection inventory.')
    return cfg, {
        'schema': 'jungle-brainking-gpu-labels-v1', 'revision': revision, 'teacher_spec': spec,
        'pack_manifest_sha256': sha256_file(pack / 'manifest.json'), 'files': hashes,
        'pilot_rows': PILOT, 'total_rows': TOTAL, 'native_inspection_ids': gate,
    }


def ordered_candidates(path, gate_ids):
    gate_ids = set(gate_ids)
    selected, extras = [], []
    for row in jsonl(path):
        if row['request']['id'] in gate_ids:
            selected.append(row)
        elif len(extras) < PILOT - len(gate_ids):
            extras.append(row)
    gate = selected + extras
    used = {row['request']['id'] for row in gate}
    if len(selected) != len(gate_ids) or len(gate) != PILOT or len(used) != PILOT:
        raise ValueError('Cannot construct a complete and unique pilot.')
    yield from gate
    for row in jsonl(path):
        if row['request']['id'] not in used:
            yield row


def connect(folder, binding=None):
    path = folder / 'labels.sqlite3'
    if binding is None:
        return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=10)
    db = sqlite3.connect(path, timeout=10)
    try:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('PRAGMA synchronous=FULL')
        # A failed first setup leaves no partial schema or binding.
        db.execute('BEGIN IMMEDIATE')
        db.execute('CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY CHECK(id=1), binding TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS labels (ordinal INTEGER PRIMARY KEY, candidate_id TEXT UNIQUE NOT NULL, '
                   'request_key TEXT UNIQUE NOT NULL, teacher_wld TEXT NOT NULL, audit TEXT NOT NULL, raw_response BLOB NOT NULL)')
        metadata = canonical_json(binding)
        db.execute('INSERT OR IGNORE INTO manifest VALUES (1,?)', (metadata,))
        if db.execute('SELECT binding FROM manifest WHERE id=1').fetchone() != (metadata,):
            raise ValueError('The DB is bound to another input pack or teacher.')
        db.commit()
        return db
    except BaseException:
        db.close()
        raise


def progress(db):
    count, last = db.execute('SELECT COUNT(*),COALESCE(MAX(ordinal),-1) FROM labels').fetchone()
    if count != last + 1 or count > TOTAL:
        raise ValueError('Unexpected label sequence.')
    return count


@contextmanager
def single_worker(folder):
    with (folder / 'worker.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('A BrainKing worker is already running.') from exc
        yield


def checked_candidate(row):
    req = row['request']
    proof = row['provenance']
    if (row['schema'] != 'jungle-brainking-unassigned-request-v1' or row['role'] != 'unassigned' or
            row['teacher_wld'] is not None or req['mode'] != 'root' or req['visits'] != 64 or
            proof['source'] != 'brainking' or proof['candidate_id'] != req['id']):
        raise ValueError('Unexpected source, candidate identity, or scoring protocol.')
    pos = checked_request({k: v for k, v in req.items() if k != 'mode'}).position
    if pos.to_dict() != row['position'] or position_hash(pos) != row['position_sha256'] or adjudicate(pos) is not None:
        raise ValueError('Scoring request does not replay to the verified nonterminal state.')
    return req


def export(db, queue, binding, output, count):
    spec = binding['teacher_spec']

    def rows():
        saved = db.execute('SELECT ordinal,candidate_id,request_key,teacher_wld,audit FROM labels '
                           'WHERE ordinal<? ORDER BY ordinal', (count,))
        produced = 0
        for (ordinal, cid, key, wld, evidence), row in zip(saved, queue):
            if (ordinal != produced or cid != row['request']['id'] or key != request_key(row['request'], spec)):
                raise ValueError('Stored label differs from its original request identity.')
            evidence = json.loads(evidence)
            if evidence['native']['position_sha256'] != row['position_sha256']:
                raise ValueError('Audited response differs from the original position.')
            produced += 1
            yield {**row, 'schema': 'jungle-brainking-unassigned-label-v1', 'teacher_wld': json.loads(wld),
                   'teacher_spec': spec, 'request_key': key, 'response_sha256': evidence['response_sha256']}
        if produced != count:
            raise ValueError('Incomplete label export.')

    return immutable_jsonl(output, rows())


def device_probe():
    smi = shutil.which('nvidia-smi') or '/usr/lib/wsl/lib/nvidia-smi'
    result = subprocess.run([smi, '-L'], capture_output=True, text=True, timeout=15)
    if result.returncode or not result.stdout.strip():
        details = (result.stderr or result.stdout).strip()
        raise ValueError('CUDA GPU unavailable in this shell. Run from a WSL terminal where nvidia-smi -L succeeds. ' + details)


def score(root, cfg, binding, folder, mode, seconds):
    folder.mkdir(parents=True, exist_ok=True)
    path = root / PACK / 'candidates.jsonl'
    target = PILOT if mode == 'pilot' else TOTAL
    pilot_file = folder / 'pilot-labels.jsonl'
    target_file = pilot_file if mode == 'pilot' else folder / 'labeled-50000.jsonl'
    # Probe before touching the DB or launching the actual teacher subprocess.
    device_probe()
    deadline = time.monotonic() + seconds
    with single_worker(folder), closing(connect(folder, binding)) as db:
        done = progress(db)
        if mode == 'run' and (done < PILOT or not pilot_file.is_file()):
            raise ValueError('Complete the audited pilot before running the rest of the pack.')
        if done < target and target_file.exists():
            raise ValueError('The export exists but the associated labels are missing from the database.')
        if done >= target and target_file.exists():
            return {'completed': done, 'target': target, 'export': str(target_file)}
        queue = enumerate(ordered_candidates(path, binding['native_inspection_ids']))
        for _ in range(min(done, target)):
            next(queue)
        stop_reason = 'complete'
        last_error = None
        while done < target:
            if time.monotonic() + 10 >= deadline:
                stop_reason = 'time_budget'
                break
            if shutil.disk_usage(folder).free < DISK_RESERVE:
                stop_reason = 'disk_reserve'
                break
            now = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            transport = folder / 'transport' / f'{done:05d}-{now}-{uuid.uuid4().hex[:8]}'
            segment_end = min(done + SEGMENT, target)
            # TeacherSession uses perf_counter for its absolute deadline.
            session_deadline = time.perf_counter() + min(600, deadline - time.monotonic())
            try:
                with TeacherSession(root, cfg, transport, session_deadline) as session:
                    while done < segment_end:
                        ordinal, row = next(queue)
                        if ordinal != done:
                            raise ValueError('Scoring queue order changed.')
                        request = checked_candidate(row)
                        offset = session.responses.tell()
                        try:
                            session.ask(request)
                        except ValueError as exc:
                            if str(exc) != 'immobile source requires immediate surrender':
                                raise
                        with (transport / 'responses.jsonl').open(encoding='utf-8') as response_stream:
                            response_stream.seek(offset)
                            raw = response_stream.readline()
                        wld, evidence = audit_saved(request, raw)
                        if evidence['native']['position_sha256'] != row['position_sha256']:
                            raise ValueError('Scored position differs from the source state.')
                        with db:
                            db.execute('INSERT INTO labels VALUES (?,?,?,?,?,?)', (
                                ordinal, request['id'], request_key(request, binding['teacher_spec']), canonical_json(wld),
                                canonical_json(evidence), zlib.compress(raw.encode('utf-8'), level=3)))
                        done += 1
                        if mode == 'pilot' or done % 64 == 0:
                            print(f'{done:,} / {target:,} labels committed', flush=True)
            except TimeoutError as exc:
                stop_reason, last_error = 'timeout', str(exc)
                break
            except KeyboardInterrupt:
                stop_reason = 'interrupted'
                break
            except (OSError, ValueError, StopIteration) as exc:
                stop_reason, last_error = 'error', str(exc)
                if (transport / 'stderr.log').exists():
                    print('Teacher stderr:', transport / 'stderr.log', flush=True)
                break
        result = {'completed': done, 'target': target, 'stop_reason': stop_reason,
                  'last_error': last_error, 'updated_utc': datetime.now(timezone.utc).isoformat()}
        if done >= target:
            fresh_queue = ordered_candidates(path, binding['native_inspection_ids'])
            result['export'] = export(db, fresh_queue, binding, target_file, target)
        # Status readers see the completed SQLite transactions even after a forced stop.
        state = folder / 'last-run.json'
        temporary = folder / 'last-run.tmp'
        temporary.write_text(json.dumps(result, indent=2) + '\n')
        temporary.replace(state)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'pilot', 'run', 'status'))
    parser.add_argument('--seconds', type=int, help='Per-invocation budget in seconds')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    folder = root / OUTPUT
    if args.action == 'status':
        done = 0
        if (folder / 'labels.sqlite3').exists():
            with closing(connect(folder)) as db:
                done = progress(db)
        result = {'completed': done, 'pending': TOTAL - done, 'total': TOTAL}
    else:
        cfg, binding = new_plan(root)
        if args.action == 'check':
            gate = ordered_candidates(root / PACK / 'candidates.jsonl', binding['native_inspection_ids'])
            for _ in range(PILOT):
                checked_candidate(next(gate))
            result = {'source_rows': TOTAL, 'pilot_requests_checked': PILOT, 'gpu_labels': 0,
                      'teacher_binary_sha256': binding['teacher_spec']['binary_sha256'], 'revision': binding['revision']}
        else:
            ceiling = 600 if args.action == 'pilot' else 28800
            seconds = ceiling if args.seconds is None else args.seconds
            if not 15 <= seconds <= ceiling:
                parser.error(f'--seconds must be between 15 and {ceiling}')
            result = score(root, cfg, binding, folder, args.action, seconds)
    print(json.dumps(result, indent=2), flush=True)
    return 1 if result.get('stop_reason') in ('error', 'timeout', 'time_budget', 'disk_reserve') else 0
