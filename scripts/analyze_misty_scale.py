"""Summarize verified saved Misty games; never rerun search or read labels."""
from collections import Counter, defaultdict
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jungle_nnue.data.development import sha256_file
from jungle_nnue.engine.verification import replay
from jungle_nnue.restart_matches import _binding, _write
from jungle_nnue.engine.misty_match_experiment import load_openings


def score(item):
    winner = item['result']['winner']
    return .5 if not winner else float((item['black'] if winner == 1 else item['white']) == item['student'])


def summary(rows):
    scores = [score(item) for item in rows if item['complete']]
    return {'games': len(scores), 'wins': scores.count(1.), 'draws': scores.count(.5),
            'losses': scores.count(0.), 'score_fraction': statistics.mean(scores) if scores else None}


def condition(item):
    name = item['student'].rsplit('-seed', 1)[0]
    for value in ('C100-L', 'C10-L', 'R10'):
        if name.endswith('-' + value): return value
    raise ValueError('unexpected scale condition')


def paired(rows, other):
    index = {(g['opening_index'], g['tier'], int(g['student'].rsplit('seed', 1)[1]),
              g['swap'], condition(g)): g for g in rows if g['complete']}
    deltas = []; by_tier = defaultdict(list); by_seed = defaultdict(list); by_opening = defaultdict(list)
    for (opening, tier, seed, swap, name), item in index.items():
        if name != 'C100-L':
            continue
        control = index.get((opening, tier, seed, swap, other))
        if control is None:
            continue
        delta = score(item) - score(control)
        deltas.append({'opening': opening, 'tier': tier, 'seed': seed, 'swap': swap,
                       'new_game': item['id'], 'control_game': control['id'], 'score_delta': delta})
        by_tier[tier].append(delta); by_seed[str(seed)].append(delta); by_opening[str(opening)].append(delta)
    def reduce(values):
        return {'comparisons': len(values), 'improved': sum(v > 0 for v in values),
                'same': values.count(0.), 'worse': sum(v < 0 for v in values),
                'mean_score_delta': statistics.mean(values) if values else None}
    return {'control': other, **reduce([r['score_delta'] for r in deltas]),
            'by_tier': {k: reduce(v) for k, v in by_tier.items()},
            'by_seed': {k: reduce(v) for k, v in by_seed.items()},
            'by_opening': {k: reduce(v) for k, v in by_opening.items()}, 'rows': deltas}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/misty-scale-v1.json')
    args = parser.parse_args(); protocol = ROOT / args.config
    configuration = json.loads(protocol.read_text())
    base = ROOT / configuration['output']; target = base / 'analysis.json'
    if target.exists():
        raise ValueError('preserve previous analysis')
    result_path = base / 'matches.json'; receipt_path = base / 'verification.json'
    result = json.loads(result_path.read_text()); receipt = json.loads(receipt_path.read_text())
    if not receipt['verified_saved_records'] or receipt['result_sha256'] != sha256_file(result_path):
        raise ValueError('require matching saved verification')
    cfg = result['protocol']; rows = result['games']
    if cfg != configuration or result['protocol_sha256'] != sha256_file(protocol):
        raise ValueError('analysis protocol differs from saved match')
    architecture = 'PT-H128' if cfg['schema'] == 'jungle-misty-pt-scale-v1' else 'F1-H512'
    groups = ('C100-L', 'C10-L') if architecture == 'PT-H128' else ('C100-L', 'C10-L', 'R10')
    exclusion = json.loads(_binding(ROOT, cfg['forbidden']).read_text())
    saved_openings = json.loads((base / 'openings.json').read_text())
    if load_openings(ROOT, cfg) != saved_openings:
        raise ValueError('saved openings differ from frozen metadata/RNG recipe')
    for k, student in cfg['students'].items():
        if receipt['summary'][k + ' / Misty-D1']['games'] != summary([
                g for g in rows if g['student'] == k and g['tier'] == 'Misty-D1'])['games']:
            raise ValueError('saved summary coverage differs')
    games = []; buckets = defaultdict(lambda: {'depths': [], 'nodes': [], 'times': [], 'node_caps': 0})
    events = defaultdict(Counter); losses = []; played = 0; nodes = 0
    for item in rows:
        record = json.loads(_binding(ROOT, item).read_text()); states = replay(record['log'])
        offset = len(states) - len(record['turns']) - 1; captures = Counter(); previous_student = None
        for i, turn in enumerate(record['turns'], offset):
            p = states[i]; s = turn['search']; actual = s['move']; captured = bool(p['board'][actual[1]])
            who = condition(item) if turn['player'] == item['student'] else item['tier']
            if who != item['tier'] and any(s.get(k, 0) != 0 for k in (
                    'den_extension_plies', 'extension_triggers', 'extension_nodes')):
                raise ValueError('unexpected den extension in frozen scale comparison')
            b = buckets[who]; b['depths'].append(s['completed_depth']); b['nodes'].append(s['nodes'])
            b['times'].append(s['seconds']); b['node_caps'] += int(s['nodes'] >= turn['limits']['nodes']) if who == item['tier'] else 0
            nodes += s['nodes']; played += 1
            if turn['player'] == item['student']:
                previous_student = turn
                if captured:
                    captures['student_takes'] += 1; events[condition(item)]['student_takes'] += 1
            elif captured:
                captures['student_lost'] += 1; e = events[condition(item)]; e['student_lost'] += 1
                if previous_student:
                    e['lost_after_positive_search'] += int(previous_student['search']['value'] > 0)
                    pv = previous_student['search']['pv']
                    e['actual_capture_was_in_previous_pv'] += int(len(pv) > 1 and pv[1] == actual)
        if item['complete'] and score(item) == 0:
            losses.append({'id': item['id'], 'student': item['student'], 'tier': item['tier'],
                           'opening': item['opening_index'], 'played_plies': item['turns'],
                           'captures': dict(captures), 'reason': item['result']['reason'],
                           'last_student_ply': previous_student['ply_before'],
                           'last_student_value': previous_student['search']['value']})
        games.append({**{k: item[k] for k in ('id', 'student', 'tier', 'opening_index', 'swap', 'turns', 'path', 'sha256', 'complete')},
                      'condition': condition(item), 'seed': int(item['student'].rsplit('seed', 1)[1]),
                      'student_color': 'black' if item['swap'] == 0 else 'white',
                      'score': score(item) if item['complete'] else None,
                      'reason': item['result']['reason'] if item['complete'] else None, **dict(captures)})
    if played != receipt['played_moves'] or nodes != result['nodes']:
        raise ValueError('actual turn/node totals differ')
    stats = {k: {'moves': len(b['nodes']), 'median_depth': statistics.median(b['depths']),
                 'depth_distribution': dict(Counter(b['depths'])), 'median_nodes': statistics.median(b['nodes']),
                 'median_seconds': statistics.median(b['times']), 'max_seconds': max(b['times']),
                 'node_capped_calls': b['node_caps']} for k, b in buckets.items()}
    training = json.loads(_binding(ROOT, cfg['training_result']).read_text()); model_rows = []
    for t in training['trials'] + training['historical']:
        if t['architecture'] != architecture:
            continue
        s = t['selections']['L'] if 'selections' in t else t; name = f"{s['condition']}-seed{t['seed']}"
        if name not in cfg['students']:
            continue
        model_rows.append({'model': name, 'seed': t['seed'], 'selected_step': s['binding']['step'],
            'dev_kl': s['scores']['dev']['metrics']['teacher_kl'],
            'selected_restart_unique_rows': s['exposure']['restart']['unique_rows_seen'] if 'selections' in t else None,
            'historical_exposure_scope': None if 'selections' in t else 'full training trajectory; selected exposure unavailable',
            **summary([g for g in rows if g['student'] == name])})
    analysis = {'schema': 'jungle-misty-scale-analysis-v1', 'record_date': '2026-12-05',
        'complete': result['complete'], 'architecture': architecture, 'result_sha256': sha256_file(result_path),
        'verification_sha256': sha256_file(receipt_path), 'analyzer_sha256': sha256_file(Path(__file__)),
        'run_git_head': result['git_head'], 'opening_seeds': [o['seed'] for o in saved_openings['games']],
        'exclusion_families': len(exclusion['families']), 'independent_opening_recipe_verified': True,
        'additional_previous_matches_excluded': cfg.get('previous_matches', []),
        'groups': {c: {'overall': summary([g for g in rows if condition(g) == c]),
            'tiers': {tier: summary([g for g in rows if condition(g) == c and g['tier'] == tier]) for tier in cfg['tiers']},
            'seeds': {str(seed): summary([g for g in rows if condition(g) == c and g['student'].endswith(f'seed{seed}')])
                      for seed in (1729, 1730, 1731)},
            'openings': {str(o): summary([g for g in rows if condition(g) == c and g['opening_index'] == o]) for o in range(4)},
            'terminal_reasons': dict(Counter(g['result']['reason'] for g in rows if condition(g) == c and g['complete']))}
                   for c in groups},
        'paired': {c: paired(rows, c) for c in groups if c != 'C100-L'},
        'search_stats': stats, 'capture_events': {k: dict(v) for k, v in events.items()},
        'losses': losses, 'models': model_rows, 'played_moves': played, 'nodes': nodes,
        'match_seconds': result['seconds'], 'probe_seconds': json.loads((base / 'probe.json').read_text())['seconds'],
        'verification_seconds': receipt['seconds'], 'artifact_bytes_before_analysis': sum(p.stat().st_size for p in base.rglob('*') if p.is_file()),
        'teacher_calls': 0, 'training_steps': 0, 'new_confirmation_labels_read': False}
    _write(target, analysis)
    for filename, records in (('games.csv', games), ('models.csv', model_rows)):
        keys = list(dict.fromkeys(k for row in records for k in row))
        with (base / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader(); writer.writerows(records)
    print(json.dumps({k: v['overall'] for k, v in analysis['groups'].items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
