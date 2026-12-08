"""Check expanded C3 evidence and prepare paired analysis and replay sources."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from jungle_nnue.c3_evaluation import opening_interval
from jungle_nnue.c3_expansion import summarize_games
from jungle_nnue.c3_rollouts import bound, label, read
from jungle_nnue.engine.search import MATE
from jungle_nnue.engine.verification import replay
from jungle_nnue.restart_matches import _binding, _path, _write

COMPARISONS = (
    ('h512_root_vs_terminal', 'C3/H0', 'C1/H0'),
    ('h512_anchor_direct', 'C3A/H0', 'C3/H0'),
    ('h512_early_direct', 'C3/H0', 'C3Late/H0'),
    ('h128_early_direct', 'R128Early/R128', 'R128Late/R128'),
    ('h512_anchor_misty', 'C3A/Misty-D4', 'C3/Misty-D4'),
    ('h512_anchor_baseline_misty', 'C3A/Misty-D4', 'H0/Misty-D4'),
    ('h512_early_misty', 'C3/Misty-D4', 'C3Late/Misty-D4'),
    ('h128_early_misty', 'R128Early/Misty-D4', 'R128Late/Misty-D4'),
)
REPLAY_PAIRS = (
    ('C3A/Misty-D4', 'H0/Misty-D4'),
    ('R128Early/Misty-D4', 'R128Late/Misty-D4'),
)


def point(item):
    first = item['assignment']['pair'][0]
    winner = item['result']['winner']
    return 0.5 if not winner else float(item['assignment']['players'][0 if winner == 1 else 1] == first)


def rollout_diagnostics(root, directory):
    dataset = read(directory / 'production/dataset.json')
    rollouts = read(_binding(root, dataset['rollouts']))
    by_source = defaultdict(Counter)
    for split, ref in dataset['splits'].items():
        with _binding(root, ref).open(encoding='utf-8') as stream:
            for row in map(json.loads, stream):
                by_source[row['game_id']][split] += 1
    details = {}
    kept = {item['assignment']['id']: item for item in rollouts['games']
            if item['assignment']['id'] not in dataset['collisions']}
    totals = defaultdict(Counter)
    for item in kept.values():
        opponent = item['assignment']['opponent']
        record = read(_binding(root, item))
        moves = record['turns']
        learner = [turn for turn in moves if turn['player'] == 'H0']
        counts = by_source[item['assignment']['id']]
        if sum(counts.values()) != len(learner) or len(counts) != 1:
            raise ValueError('expanded dataset crosses game boundaries or contains opponent roots')
        totals[opponent].update(counts)
        for turn in learner:
            totals[opponent][f"depth_{turn['search']['completed_depth']}"] += 1
        if record['log']['result']['winner'] == 0:
            totals[opponent]['draw_roots'] += len(learner)
        if len(learner) >= 1:
            totals[opponent]['root_nodes'] += sum(turn['search']['nodes'] for turn in learner)
    per_game = {key: read(_binding(root, item)) for key, item in kept.items()}
    for split, ref in dataset['splits'].items():
        with _binding(root, ref).open(encoding='utf-8') as stream:
            for row in map(json.loads, stream):
                record = per_game[row['game_id']]
                offset = len(record['log']['moves']) - len(record['turns'])
                turn = record['turns'][row['position']['ply'] - offset]
                winner = record['log']['result']['winner']
                raw = turn['search']['value']
                if row['root_kind'] == 'terminal' and abs(raw) == MATE - len(turn['search']['pv']):
                    q = 1.0 if raw > 0 else -1.0
                elif -1 <= raw <= 1:
                    q = raw
                else:
                    raise ValueError('unrecognized root score scale in the analyzed dataset')
                if (turn['player'] != 'H0' or q != row['root_q']
                        or label(winner, row['position']['side']) != row['target_wld']):
                    raise ValueError('dataset outcome perspective or H0 search binding differs')
    for name, item in rollouts['by_opponent'].items():
        decisive = item['complete'] - item.get('draw', 0)
        details[name] = {**item, **totals[name], 'decisive': decisive}
        if name == 'H0':
            details[name]['self_decisive'] = decisive
            for key in ('win', 'loss'):
                details[name].pop(key, None)
    return details


def evaluations(root, evaluation, cfg):
    grouped = defaultdict(dict)
    loss_plies = defaultdict(list)
    for item in evaluation['games']:
        record = read(_binding(root, item))
        task = item['assignment']
        if record['assignment'] != task or record['log']['result'] != item['result'] or record['status'] != 'terminal':
            raise ValueError('analyzed game does not match its verified result')
        name = '/'.join(task['pair'])
        slot = (task['opening'], task['swap'])
        if slot in grouped[name]:
            raise ValueError('duplicate paired opening/color')
        grouped[name][slot] = item
        if point(item) == 0:
            loss_plies[name].append(len(record['turns']))
    passed, pairings = summarize_games(evaluation['games'], cfg['evaluation'], cfg['seed'], evaluation['expected'])
    if not passed or pairings != evaluation['pairings']:
        raise ValueError('evaluation comparison is incomplete or differs')
    comparisons = {}
    for tag, alternative, reference in COMPARISONS:
        by_opening = defaultdict(list)
        first, second = grouped[alternative], grouped[reference]
        if first.keys() != second.keys():
            raise ValueError('comparison uses different opening-color assignments')
        for key in sorted(first):
            by_opening[key[0]].append(point(first[key]) - point(second[key]))
        flat = [v for group in by_opening.values() for v in group]
        comparisons[tag] = {'comparison': [alternative, reference], 'matched_games': len(flat),
                            'gap': sum(flat) / len(flat), 'better': sum(v > 0 for v in flat),
                            'same': flat.count(0.0), 'worse': sum(v < 0 for v in flat),
                            'gap_bootstrap_95': opening_interval(by_opening, cfg['seed'], 10000)}
    cases = []
    for first, second in REPLAY_PAIRS:
        shared = grouped[first].keys() & grouped[second].keys()
        opening, swap = min(shared, key=lambda key: (
            -abs(point(grouped[first][key]) - point(grouped[second][key])),
            grouped[first][key]['audit']['moves'] + grouped[second][key]['audit']['moves'], key))
        games = []
        for name in (second, first):
            item = grouped[name][opening, swap]
            record = read(_binding(root, item))
            states = replay(record['log'])
            offset = len(record['log']['moves']) - len(record['turns'])
            games.append({'pair': name, 'players': item['assignment']['players'], 'result': item['result'],
                          'point': point(item), 'source': {'path': item['path'], 'sha256': item['sha256']},
                          'frames': [{'board': p['board'], 'side': p['side'], 'ply': p['ply'],
                                      'last': None if index == 0 else record['log']['moves'][index - 1]['move']}
                                     for index, p in enumerate(states[offset:], offset)]})
        cases.append({'opening': opening + 1, 'seed': evaluation['opening_seeds'][opening],
                      'first_player_black': swap == 0, 'games': games})
    return {'matched_differences': comparisons, 'loss_plies': {
        name: {'median_after_opening': median(counts), 'losses_by_ply_32': sum(x <= 32 for x in counts)}
        for name, counts in loss_plies.items()}}, cases


def write_games_csv(path, games):
    columns = ('pair', 'opening', 'seed', 'model_color', 'score', 'played_plies', 'ending', 'path', 'sha256')
    seeds = games['opening_seeds']
    ordered = sorted(games['games'], key=lambda item: (item['assignment']['pair'], item['assignment']['opening'],
                                                     item['assignment']['swap']))
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for item in ordered:
            task = item['assignment']
            index = task['opening']
            writer.writerow(('/'.join(task['pair']), index + 1, seeds[index], 'black' if task['swap'] == 0 else 'white',
                             point(item), item['audit']['moves'], item['result']['reason'], item['path'], item['sha256']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = read(ROOT / args.config)
    directory = _path(ROOT, cfg['output'])
    evaluation_path = directory / 'evaluation/result.json'
    original = read(evaluation_path)
    if not original['passed']:
        evaluation_path = directory / 'evaluation/recovery/result.json'
    evaluation = read(evaluation_path)
    playback = directory / 'analysis'
    playback.mkdir(exist_ok=True)
    comparisons, cases = evaluations(ROOT, evaluation, cfg)
    report = {'evaluation': bound(ROOT, evaluation_path), 'collection': rollout_diagnostics(ROOT, directory),
              **comparisons}
    write_games_csv(playback / 'games.csv', evaluation)
    _write(playback / 'analysis.json', report)
    _write(playback / 'replay-cases.json', {'cases': cases})
    template = ROOT / 'web/playground/c3-replay.html'
    encoded = json.dumps({'cases': cases}, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')
    (playback / 'replay.html').write_text(template.read_text().replace('/* PLAYBACK_DATA */ {}', encoded),
                                          encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
