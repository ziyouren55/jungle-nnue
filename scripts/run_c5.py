"""Run a frozen phase of the C5 independent-experience experiment."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from jungle_nnue.c5_collection import production, run_receipt
from jungle_nnue.c3_rollouts import bound, read
from jungle_nnue.data.supervision_study import committed_config
from jungle_nnue.restart_matches import _write


def wait_collection(root, base, cfg, clock):
    final = base / 'production/result.json'
    limit = min(clock['deadline'], clock['started'] + cfg['production']['maximum_collection_seconds'] + 1200)
    while not final.exists():
        if time.time() >= limit:
            raise TimeoutError('C5 collection did not produce a verified receipt within its operating allowance')
        log = base / 'collection.log'
        if log.exists():
            with log.open('rb') as stream:
                stream.seek(max(0, log.stat().st_size - 8000))
                if b'Traceback (most recent call last):' in stream.read():
                    raise RuntimeError('C5 collection reported a failure; inspect collection.log')
        time.sleep(15)
    result = read(final)
    if not result['passed']:
        raise ValueError('C5 recorded incomplete collection')
    return bound(root, final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('phase', choices=('pilot', 'collect', 'train', 'evaluate', 'search', 'pipeline'))
    args = parser.parse_args()
    path = ROOT / args.config
    cfg = committed_config(ROOT, path)
    if cfg['schema'] != 'jungle-c5-independent-experience-v1':
        raise ValueError('invalid C5 configuration')
    base = ROOT / cfg['output']
    run = run_receipt(ROOT, base, cfg, path)
    if args.phase in ('pilot', 'collect'):
        result = production(ROOT, base, cfg, run, pilot_only=args.phase == 'pilot')
    elif args.phase == 'train':
        from jungle_nnue.c5_training import prepare
        result = prepare(ROOT, base, cfg, run, path)
    elif args.phase == 'evaluate':
        from jungle_nnue.c5_evaluation import develop
        result = develop(ROOT, base, cfg, run)
    elif args.phase == 'search':
        from jungle_nnue.c5_evaluation import search_validation
        result = search_validation(ROOT, base, cfg, run)
    else:
        from jungle_nnue.c5_evaluation import develop, search_validation
        from jungle_nnue.c5_training import prepare
        evidence = wait_collection(ROOT, base, cfg, run)
        print('C5 production verified', evidence['sha256'], flush=True)
        trained = prepare(ROOT, base, cfg, run, path)
        developed = develop(ROOT, base, cfg, run)
        result = {'passed': trained['passed'] and developed['passed'], 'production': evidence,
                  'training': bound(ROOT, base / 'training/result.json'), 'champion': 'H0'}
        if (base / 'development.json').is_file():
            result['development'] = bound(ROOT, base / 'development.json')
            _write(base / 'result.json', result)
            if developed['direct'] is None and not developed['candidates']:
                search = search_validation(ROOT, base, cfg, run)
                result['search_status'] = 'complete' if search['passed'] else search.get('status', 'incomplete')
                if (base / 'search/result.json').is_file():
                    result['search_validation'] = bound(ROOT, base / 'search/result.json')
        _write(base / 'result.json', result)
    print(json.dumps({key: value for key, value in result.items() if key not in ('groups', 'games', 'players', 'arms')},
                     ensure_ascii=False))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
