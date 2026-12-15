"""Close C13 from saved evidence, without changing its frozen runs."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import zipfile


RUNS = {'A': '20261215-v1', 'B': '20261215-v1', 'C': '20261215-c'}
EXPECTED = {'A': 1600, 'B': 2880, 'C': 1920}
REPORT = 'docs/experiments/rl-c13/results.md'
EVIDENCE = 'docs/experiments/rl-c13/summary.json'
OUTPUT = 'artifacts/runs/rl-c13/20261215-final'


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_stage(path, summary):
    """Independently check game scores and paired-colour family means."""
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(dict)
    counts = defaultdict(Counter)
    rejected = set(summary['rejected'])
    excluded = 0
    for row in rows:
        family = int(row['opening_family'])
        included = row['included'] == '1'
        require(row['included'] in ('0', '1'), 'invalid inclusion flag')
        require(included == (family not in rejected), 'family exclusion differs')
        if not included:
            excluded += 1
            continue
        score = float(row['score_left'])
        require(row['wdl'] in ('W', 'D', 'L'), 'invalid WDL')
        require(score == {'W': 1., 'D': .5, 'L': 0.}[row['wdl']], 'WDL score differs')
        require(row['legal_replay_status'] == 'passed', 'unverified game')
        require(row['overlap'] == 'False', 'included training overlap')
        pair, colour = row['pairing'], row['color_left']
        require(colour in ('black', 'white'), 'invalid colour')
        key = family, colour
        require(key not in groups[pair], 'duplicate game identity')
        groups[pair][key] = score
        counts[pair][row['wdl']] += 1
    require(len(rows) - excluded == summary['valid'], 'valid count differs')
    require(set(groups) == set(summary['pairs']), 'pair roster differs')
    families = summary['families']
    require(len(families) == len(set(families)), 'duplicate family')
    for pair, games in groups.items():
        require(set(games) == {(f, c) for f in families for c in ('black', 'white')},
                'missing colour or family')
        values = [(games[f, 'black'] + games[f, 'white']) / 2 for f in families]
        saved = summary['pairs'][pair]
        require(values == saved['by_family'], 'family scores differ')
        require(math.isclose(sum(values) / len(values), saved['mean'], abs_tol=1e-12),
                'mean score differs')
        for label, field in [('W', 'wins'), ('D', 'draws'), ('L', 'losses')]:
            require(counts[pair][label] == saved[field], 'WDL counts differ')
    external = {p.split('/')[0]: v['by_family'] for p, v in summary['pairs'].items()
                if p.endswith('/Misty-D4') or p.endswith('/Misty-T100')}
    require(set(summary['paired']) == {a + '/' + b for a in external for b in external if a != b},
            'external pair roster differs')
    for pair, saved in summary['paired'].items():
        a, b = pair.split('/')
        values = [x - y for x, y in zip(external[a], external[b])]
        require(values == saved['by_family'], 'external family differences differ')
        require(math.isclose(sum(values) / len(values), saved['mean'], abs_tol=1e-12),
                'external mean differs')
    for section in ('pairs', 'paired'):
        for saved in summary[section].values():
            lo, hi = saved['ci95']
            require(all(math.isfinite(x) for x in (lo, hi, saved['mean'])) and lo <= hi,
                    'invalid saved interval')
    return {'records': len(rows), 'valid': len(rows) - excluded, 'excluded': excluded,
            'families': len(families), 'rejected_families': sorted(rejected)}


def compact(summary):
    return {section: {name: {k: v for k, v in value.items() if k != 'by_family'}
                      for name, value in summary[section].items()}
            for section in ('pairs', 'paired')}


def collect(root):
    evidence = {'experiment_date': '2026-12-15', 'official': 'H0', 'total_valid': 0,
                'verification': 'saved CSV scores, colours, exclusions and family means; '
                                'confidence intervals retained from frozen runs', 'stages': {}}
    files = {}
    for stage, run in RUNS.items():
        base = root / 'artifacts/runs/rl-c13' / run
        status = read(base / 'status.json')
        require(status['state'] == 'completed', 'unfinished run: ' + run)
        folder = base / 'evaluation' / stage
        summary = read(folder / 'summary.json')
        checked = check_stage(folder / 'games.csv', summary)
        require(checked['valid'] == EXPECTED[stage], 'unexpected stage size')
        require(read(base / (stage + '.done.json'))['valid'] == checked['valid'],
                'completion marker differs')
        evidence['stages'][stage] = dict(run=run, git=status['identity']['git'],
                                        **checked, **compact(summary))
        evidence['total_valid'] += checked['valid']
        for name in ('games.csv', 'paired.csv', 'colour.csv', 'summary.json'):
            files[stage + '/evaluation/' + name] = (folder / name).read_bytes()
        for name in (stage + '.done.json', 'fit' + stage + '.done.json',
                     'tactics' + stage + '.done.json'):
            files[stage + '/' + name] = (base / name).read_bytes()
        for name in ('config.json', 'roster.json'):
            files[stage + '/protocol/' + name] = (base / 'protocol' / name).read_bytes()
        for directory in sorted((base / 'training' / ('fit' + stage)).iterdir()):
            if directory.is_dir() and directory.name != 'tactics':
                for name in ('config.json', 'result.json'):
                    files[stage + '/training/' + directory.name + '/' + name] = (directory / name).read_bytes()
    ab = root / 'artifacts/runs/rl-c13/20261215-v1'
    evidence['probe_valid'] = read(ab / 'probe.done.json')['valid']
    split = read(ab / 'split.done.json')
    evidence['data'] = {'counts': split['counts'], 'training_sources': split['sources'],
                        'excluded_legacy_rows': read(ab / 'sources.done.json')['excluded']}
    verdict = read(ab / 'B.done.json')
    evidence['B_checks'] = verdict['checks']
    evidence['B_review'] = verdict['review']
    evidence['B_interaction'] = {k: {x: y for x, y in v.items() if x != 'by_family'}
                                 for k, v in verdict['interaction'].items()}
    files['A-B/C13-AI-brief.md'] = (ab / 'C13-AI-brief.md').read_bytes()
    files['C/brief.md'] = (root / 'artifacts/runs/rl-c13/20261215-c/brief.md').read_bytes()
    files['A-B/split.done.json'] = (ab / 'split.done.json').read_bytes()
    return evidence, files


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()


def verify_package(path):
    with zipfile.ZipFile(path) as archive:
        require(archive.testzip() is None, 'ZIP CRC mismatch')
        names = archive.namelist()
        require(len(names) == len(set(names)), 'duplicate ZIP member')
        manifest = {}
        for line in archive.read('manifest.sha256').decode().splitlines():
            digest, name = line.split('  ', 1)
            require(name not in manifest, 'duplicate manifest member')
            manifest[name] = digest
        require(set(manifest) == set(names) - {'manifest.sha256'}, 'manifest coverage differs')
        for name, digest in manifest.items():
            parts = Path(name).parts
            require(not Path(name).is_absolute() and '..' not in parts, 'unsafe ZIP path')
            require(not any(x in ('data', 'sealed', 'portable.json') for x in parts)
                    and not name.endswith(('.pt', '.pth', '.nnue')), 'protected payload')
            require(sha256(archive.read(name)).hexdigest() == digest, 'member hash differs: ' + name)
        for stage in RUNS:
            require(stage + '/evaluation/games.csv' in manifest, 'missing stage: ' + stage)
        require(REPORT in manifest and EVIDENCE in manifest, 'missing final conclusion')
    return len(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    destination = root / OUTPUT
    package = destination / 'C13-final-AI-lite.zip'
    evidence, files = collect(root)
    if args.verify:
        require(read(root / EVIDENCE) == evidence, 'current evidence differs')
        count = verify_package(package)
        with zipfile.ZipFile(package) as archive:
            for name, data in files.items():
                require(archive.read(name) == data, 'current source differs: ' + name)
            for name in (REPORT, EVIDENCE):
                require(archive.read(name) == (root / name).read_bytes(), 'current document differs')
        print(json.dumps({'verified_files': count, 'valid_games': evidence['total_valid']}, ensure_ascii=False))
        return
    destination.mkdir(parents=True, exist_ok=True)
    raw = json_bytes(evidence)
    (root / EVIDENCE).write_bytes(raw)
    files[EVIDENCE] = raw
    files[REPORT] = (root / REPORT).read_bytes()
    for name in ('plan.md', 'retention.md'):
        path = 'docs/experiments/rl-c13/' + name
        files[path] = (root / path).read_bytes()
    for name in ('v1.json', 'retention.json'):
        path = 'configs/experiments/rl-c13/' + name
        files[path] = (root / path).read_bytes()
    files['manifest.sha256'] = ''.join(sha256(data).hexdigest() + '  ' + name + '\n'
                                       for name, data in sorted(files.items())).encode()
    temporary = package.with_suffix('.part')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(name, data)
    count = verify_package(temporary)
    temporary.replace(package)
    receipt = {'path': str(package.relative_to(root)), 'sha256': sha256(package.read_bytes()).hexdigest(),
               'size': package.stat().st_size, 'files': count, 'valid_games': evidence['total_valid']}
    (destination / 'archive.json').write_bytes(json_bytes(receipt))
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
