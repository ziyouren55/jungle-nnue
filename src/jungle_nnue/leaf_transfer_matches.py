"""Frozen 0028 NumPy evaluators and bounded, independently audited depth-two games."""

from collections import Counter
import json
import math
from pathlib import Path
import platform
import random
import statistics
import subprocess
import time

import numpy as np

from .data.development import sha256_file
from .data.supervision_study import committed_config
from .engine.context import observation
from .engine.decision_verification import TerminalProof
from .engine.depth_match import deep_accepted
from .engine.depth_match_verification import audit_turn
from .engine.evaluation import handcrafted
from .engine.game import Game, position_hash
from .engine.rules import Position, Rules, adjudicate, initial_position, legal_moves
from .engine.search import search
from .engine.teacher import write_json
from .engine.verification import digest, independent_moves, independent_outcome, independent_play, replay
from .features import FEATURE_SCHEMA, extract_features
from .inference import CPUModel
from .pikafish_transfer.features import extract as transfer_features, validate_spec
from .pikafish_transfer.inference import NUMERICS, TransferCPU

NAMES = ('O', 'L', 'P', 'PT', 'CAP')
PAIRS = [('O', 'L'), ('P', 'PT'), ('PT', 'CAP'),
         *[(name, 'handcrafted') for name in NAMES]]
FREEZE_SCHEMA = 'jungle-search-leaf-frozen-models-v1'
PROTOCOL_SCHEMA = 'jungle-search-leaf-match-protocol-v1'
RESULT_SCHEMA = 'jungle-search-leaf-matches-v1'
OPENING_SEED = 73130400
OPENING_COUNT = 8
OPENING_PLIES = 16


def _path(root, value):
    path = Path(value)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('match paths must be project-relative')
    return root / path


def _time(deadline):
    if time.perf_counter() >= deadline:
        raise TimeoutError('cumulative match budget exceeded')


def _bindings(root, cfg):
    for item in cfg['inputs'].values():
        path = _path(root, item['path'])
        if sha256_file(path) != item['sha256']:
            raise ValueError('frozen match input changed: ' + item['path'])


def frozen_models(root, cfg):
    """Check all fifteen frozen identities, including seeds not used in games."""
    _bindings(root, cfg)
    freeze = json.loads(_path(root, cfg['inputs']['freeze']['path']).read_text())
    if (freeze.get('schema') != FREEZE_SCHEMA or set(freeze.get('conditions', {})) != set(NAMES)
            or len(set(freeze['conditions'].values())) != len(NAMES)):
        raise ValueError('frozen condition mapping differs')
    conditions = freeze['conditions']; trials = freeze.get('models', [])
    expected = {(conditions[name], seed) for name in NAMES for seed in (1729, 1730, 1731)}
    actual = [(m['condition'], m['seed']) for m in trials]
    if len(trials) != 15 or len(set(actual)) != 15 or set(actual) != expected:
        raise ValueError('all fifteen models must be frozen before games')
    selected = {}
    for item in trials:
        name = next(k for k, v in conditions.items() if v == item['condition'])
        spec = item['spec']
        if name in ('O', 'L'):
            if spec != {'kind': 'f1'}:
                raise ValueError('sampling condition must remain F1-H64')
        else:
            if spec.get('kind') != 'transfer':
                raise ValueError('complete condition must use transfer architecture')
            s = validate_spec({k: v for k, v in spec.items() if k != 'kind'})
            if (not s['mirror'] or s['relations'] != ('both' if name == 'PT' else 'none')
                    or name != 'CAP' and s['hidden'] != 128
                    or name == 'CAP' and s['hidden'] not in (256, 3592)):
                raise ValueError('frozen complete/capacity condition differs')
        if (type(item['selected_step']) is not int or item['selected_step'] < 0
                or type(item['seed']) is not int):
            raise ValueError('invalid frozen model identity')
        for field, hash_field in (('path', 'sha256'), ('checkpoint_path', 'checkpoint_sha256')):
            if field in item and sha256_file(_path(root, item[field])) != item[hash_field]:
                raise ValueError('frozen model changed: ' + item[field])
        if item['seed'] == 1729:
            selected[name] = item
    for path, expected_hash in freeze.get('code_sha256', {}).items():
        if sha256_file(_path(root, path)) != expected_hash:
            raise ValueError('preserve frozen source: ' + path)
    return freeze, selected


class FastEvaluator:
    """Float64 sparse sums and nonthreaded contractions; no per-call weight copies."""
    transfer_cpu = TransferCPU
    transfer_extract = staticmethod(transfer_features)

    def __init__(self, document, expected_spec, expected_provenance):
        if document.get('provenance') != expected_provenance:
            raise ValueError('portable model provenance differs')
        self.spec = dict(expected_spec)
        if self.spec == {'kind': 'f1'}:
            checked = CPUModel(document)
            if checked.hidden != 64 or checked.feature_schema != FEATURE_SCHEMA:
                raise ValueError('match baseline must be F1-H64')
            self.weights = {k: np.asarray(v, dtype=np.float64) for k, v in document['weights'].items()}
        else:
            checked = self.transfer_cpu(document)
            if checked.spec != {k: v for k, v in self.spec.items() if k != 'kind'}:
                raise ValueError('portable transfer specification differs')
            self.weights = {k: np.asarray(v, dtype=np.float64) for k, v in checked.weights.items()}

    @staticmethod
    def _affine(matrix, bias, values):
        # Avoid many BLAS worker threads for a single narrow search-leaf vector.
        return np.einsum('ij,j->i', matrix, values, optimize=False) + bias

    def predict(self, record):
        w = self.weights
        if self.spec['kind'] == 'f1':
            item = extract_features(record)
            a = w['hidden_bias'] + w['pieces'][list(item.active_ids)].sum(axis=0)
            a += self._affine(w['context'], np.zeros(64), item.common_globals)
            logits = self._affine(w['output'], w['output_bias'], np.clip(a, 0., 1.))
        else:
            spec = {k: v for k, v in self.spec.items() if k != 'kind'}
            item = self.transfer_extract(record, spec); half = spec['hidden'] // 2
            product = []
            for ids in item.views:
                a = w['hidden_bias'] + w['pieces.weight'][list(ids)].sum(axis=0)
                a = np.clip(a, 0., NUMERICS['front_clip'])
                product.append(a[:half] * a[half:] / NUMERICS['product_divisor'])
            first = self._affine(w['fc0.weight'], w['fc0.bias'],
                                 np.concatenate((*product, np.asarray(item.context))))
            def activated(values, scale):
                x = values / scale
                return np.concatenate((np.minimum(x * x, NUMERICS['activation_clip']),
                                       np.clip(x, 0., NUMERICS['activation_clip'])))
            h0 = activated(first, NUMERICS['first_scale'])
            h1 = activated(self._affine(w['fc1.weight'], w['fc1.bias'], h0), NUMERICS['second_scale'])
            logits = self._affine(w['fc2.weight'], w['fc2.bias'], np.concatenate((h0, h1)))
            skip = first[-2] - first[-1]
            logits[0] += skip; logits[1] -= skip
        if not np.isfinite(logits).all():
            raise ValueError('nonfinite match evaluator logits')
        exponents = np.exp(logits - logits.max())
        return tuple(float(v) for v in exponents / exponents.sum())

    def probabilities(self, position):
        return self.predict(observation(position, check_terminal=False))

    def __call__(self, position):
        win, loss, _ = self.probabilities(position)
        return win - loss


def evaluators(root, selected, check_positions=(), deadline=math.inf):
    models = {'handcrafted': handcrafted}; checks = []
    for name in NAMES:
        _time(deadline); item = selected[name]
        document = json.loads(_path(root, item['path']).read_text())
        expected = {'protocol_sha256': item['protocol_sha256'], 'condition': item['condition'],
                    'seed': item['seed'], 'step': item['selected_step']}
        model = FastEvaluator(document, item['spec'], expected); models[name] = model
        if check_positions:
            oracle = CPUModel(document) if item['spec']['kind'] == 'f1' else TransferCPU(document)
            for index, p in enumerate(check_positions):
                _time(deadline); record = observation(p, check_terminal=False)
                actual = model.predict(record); independent = oracle.predict(record)
                error = max(abs(a-b) for a, b in zip(actual, independent))
                checks.append({'evaluator': name, 'case': index, 'position': p.to_dict(),
                               'probabilities': list(actual), 'portable_probabilities': list(independent),
                               'maximum_difference': error})
                if error > 1e-10:
                    raise ValueError('fast NumPy/portable equations differ')
        del document
    return models, checks


def make_openings():
    games = []
    for index in range(OPENING_COUNT):
        game = Game(initial_position()); rng = random.Random(OPENING_SEED + index)
        for _ in range(OPENING_PLIES):
            moves = legal_moves(game.position)
            if not moves or adjudicate(game.position) is not None:
                raise ValueError('metadata opening ended before sixteen moves')
            game.push(rng.choice(moves))
        if adjudicate(game.position) is not None:
            raise ValueError('metadata opening is already terminal')
        games.append(game.to_dict())
    return games


def check_openings(games):
    if len(games) != OPENING_COUNT:
        raise ValueError('requires eight metadata openings')
    count = 0
    for index, log in enumerate(games):
        states = replay(log)
        if states[0] != initial_position(Rules()).to_dict() or len(states) != OPENING_PLIES + 1:
            raise ValueError('opening standard state/length differs')
        p = states[0]; rng = random.Random(OPENING_SEED + index)
        for state in states[1:]:
            p = independent_play(p, rng.choice(sorted(independent_moves(p))))
            if p != state:
                raise ValueError('opening differs from metadata RNG recipe')
            count += 1
    return count


def inventory():
    rows = []
    for pair_index, (first, second) in enumerate(PAIRS):
        for opening in range(OPENING_COUNT):
            for swap in (0, 1):
                black, white = (first, second) if swap else (second, first)
                rows.append({'id': f'pair{pair_index}-opening{opening}-swap{swap}',
                             'pair': [first, second], 'opening_index': opening, 'swap': swap,
                             'black': black, 'white': white})
    return rows


def summary(games):
    result = {}
    for first, second in PAIRS:
        rows = [r for r in games if r['pair'] == [first, second]]
        scores = []
        for r in rows:
            if not r['complete']:
                continue
            winner = r['result']['winner']
            scores.append(.5 if not winner else float((r['black'] if winner == 1 else r['white']) == first))
        result[first + ' / ' + second] = {
            'recorded': len(rows), 'games': len(scores), 'wins': scores.count(1.),
            'draws': scores.count(.5), 'losses': scores.count(0.),
            'score_fraction': sum(scores)/len(scores) if scores else None,
            'terminal_reasons': dict(Counter(r['result']['reason'] for r in rows if r['complete']))}
    return result


def play_game(opening, assignment, models, settings, deadline, node_remaining, checkpoint=None):
    game = Game.replay(opening); turns = []; rejected = None; reason = None; used = 0
    def record():
        return {'schema': 'jungle-search-leaf-game-v1', **assignment, 'log': game.to_dict(),
                'opening_plies': len(opening['moves']), 'opening_sha256': position_hash(Position.from_dict(opening['final'])),
                'turns': turns, 'rejected_search': rejected, 'stop_reason': reason,
                'complete': adjudicate(game.position) is not None,
                'board_side_repeats': sum(n-1 for n in Counter((p.board, p.side) for p in game.positions).values())}
    while adjudicate(game.position) is None:
        remaining = deadline - time.perf_counter()
        if remaining <= 0 or used >= node_remaining:
            reason = 'batch_time_budget' if remaining <= 0 else 'batch_node_budget'; break
        p = game.position; label = assignment['black'] if p.side == 1 else assignment['white']
        limits = {**settings, 'max_nodes': min(settings['max_nodes'], node_remaining-used),
                  'time_limit': min(settings['time_limit'], remaining)}
        s = search(p, models[label], **limits); used += s.nodes
        row = {'ply_before': p.ply, 'side': p.side, 'evaluator': label, 'tier': 'common',
               'position_sha256': position_hash(p), 'limits': limits, 'search': s.to_dict()}
        if not deep_accepted(s, 2):
            rejected = row; reason = 'incomplete_depth'; break
        if s.move not in legal_moves(p):
            raise ValueError('common search chose an illegal move')
        turns.append(row); game.push(s.move)
        if checkpoint and len(turns) % 25 == 0:
            checkpoint(record())
    return record(), used


def game_metrics(record):
    rejected = record['rejected_search']
    return {'complete': record['complete'], 'result': record['log']['result'], 'turns': len(record['turns']),
            'nodes': sum(t['search']['nodes'] for t in record['turns']) + (rejected['search']['nodes'] if rejected else 0),
            'seconds': sum(t['search']['seconds'] for t in record['turns']) + (rejected['search']['seconds'] if rejected else 0),
            'rejected_nodes': rejected['search']['nodes'] if rejected else 0,
            'completed_depth_counts': dict(Counter(str(t['search']['completed_depth']) for t in record['turns'])),
            'board_side_repeats': record['board_side_repeats']}


def audit_game(record, opening, assignment, settings, models, deadline):
    """All-target independent replay and every accepted PV, including early mates."""
    _time(deadline); states = replay(record['log']); offset = len(opening['moves'])
    if (any(record[k] != v for k, v in assignment.items())
            or record['schema'] != 'jungle-search-leaf-game-v1' or record['opening_plies'] != offset
            or record['log']['initial'] != opening['initial'] or record['log']['moves'][:offset] != opening['moves']
            or states[offset] != opening['final'] or record['opening_sha256'] != digest(states[offset])
            or len(states)-1-offset != len(record['turns'])):
        raise ValueError('match color/opening/turn binding differs')
    proof = TerminalProof(deadline); counts = Counter(); maximum = 0.
    for index, t in enumerate(record['turns']):
        _time(deadline); p = states[offset+index]
        name = assignment['black'] if p['side'] == 1 else assignment['white']
        if not deep_accepted(t['search'], 2) or t['search']['stop_reason'] not in ('max_depth', 'proven_win'):
            raise ValueError('match turn lacks completed depth two or a proven win')
        a = audit_turn(p, t, name, 'common', settings, models[name], proof,
                       record['log']['moves'][offset+index]['move'])
        counts['turns'] += 1; counts['pv_moves'] += a['pv_moves']; counts['terminal_proofs'] += a['terminal_proofs']
        maximum = max(maximum, a['score_error'])
    rejected = record['rejected_search']
    if rejected is not None:
        p = states[-1]; s = rejected['search']; limits = rejected['limits']
        name = assignment['black'] if p['side'] == 1 else assignment['white']
        if (record['complete'] or record['stop_reason'] != 'incomplete_depth' or deep_accepted(s, 2)
                or rejected['position_sha256'] != digest(p) or rejected['side'] != p['side']
                or rejected['ply_before'] != p['ply'] or rejected['evaluator'] != name
                or limits['max_depth'] != 2 or not 0 <= s['evaluations'] <= s['nodes'] <= limits['max_nodes'] <= settings['max_nodes']
                or not 0 < limits['time_limit'] <= settings['time_limit']
                or not 0 <= s['completed_depth'] < 2 or s['stop_reason'] not in ('node_budget', 'time_budget')
                or s['seconds'] < 0 or not math.isfinite(s['seconds'])):
            raise ValueError('rejected search was played or has inconsistent state/budget')
        counts['rejected_searches'] += 1
    elif not record['complete'] and record['stop_reason'] not in ('batch_time_budget', 'batch_node_budget'):
        raise ValueError('partial game has no recorded budget reason')
    elif record['complete'] and record['stop_reason'] is not None:
        raise ValueError('completed game carries an interruption reason')
    repeats = sum(n-1 for n in Counter((tuple(p['board']), p['side']) for p in states).values())
    if record['complete'] != (independent_outcome(states[-1]) is not None) or repeats != record['board_side_repeats']:
        raise ValueError('saved final result/repetition count differs')
    return {'checks': dict(counts), 'maximum_score_error': maximum, 'proof_states': proof.states}


def _config(root, protocol):
    protocol = protocol if protocol.is_absolute() else root/protocol
    cfg = committed_config(root, protocol)
    settings = cfg['search']; limits = cfg['limits']
    if (cfg.get('schema') != PROTOCOL_SCHEMA or set(cfg['inputs']) != {'freeze'}
            or cfg.get('openings') != {'seed': OPENING_SEED, 'count': OPENING_COUNT, 'plies': OPENING_PLIES}
            or set(settings) != {'max_depth', 'max_nodes', 'time_limit'} or settings['max_depth'] != 2
            or type(settings['max_nodes']) is not int or not 1 <= settings['max_nodes'] <= 250000
            or not math.isfinite(settings['time_limit']) or not 0 < settings['time_limit'] <= 30
            or not 0 < limits['seconds'] <= 2400 or not 0 < limits['probe_seconds'] < limits['seconds']
            or not 0 < limits['verification_seconds'] < limits['seconds']
            or limits['probe_seconds'] + limits['verification_seconds'] >= limits['seconds']
            or type(limits['nodes']) is not int or limits['nodes'] < 1
            or type(limits['artifact_bytes']) is not int or limits['artifact_bytes'] < 1):
        raise ValueError('frozen match recipe/resource limit differs')
    _path(root, cfg['output'])
    return cfg, protocol


def _provenance(root, protocol):
    files = [*sorted((root/'src/jungle_nnue/engine').glob('*.py')),
             *sorted((root/'src/jungle_nnue/pikafish_transfer').glob('*.py')),
             *[root/'src/jungle_nnue'/p for p in ('leaf_transfer_matches.py', 'features.py', 'inference.py', 'captures.py')]]
    return {'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
            'protocol_path': protocol.relative_to(root).as_posix(), 'protocol_sha256': sha256_file(protocol),
            'code_sha256': {p.relative_to(root).as_posix(): sha256_file(p) for p in files},
            'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                            'platform': platform.platform(), 'evaluator': 'float64-numpy-einsum; single contraction worker'}}


def _size(output, limit):
    size = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    if size > limit:
        raise ValueError('match artifact budget exceeded; preserve existing output')
    return size


def probe(root, protocol):
    root = Path(root); started = time.perf_counter(); cfg, protocol = _config(root, Path(protocol))
    deadline = started + cfg['limits']['probe_seconds']; freeze, selected = frozen_models(root, cfg)
    base = _path(root, cfg['output']); base.mkdir(parents=True, exist_ok=False)
    output = base/'probe'; output.mkdir(); games = make_openings(); check_openings(games)
    write_json(output/'openings.json', {'schema': 'jungle-search-leaf-match-openings-v1', 'games': games})
    positions = [p for g in games for p in Game.replay(g).positions[-2:]]
    models, forward = evaluators(root, selected, positions, deadline)
    write_json(output/'forward.json', {'checks': forward})
    rows = []
    for index, log in enumerate(games):
        p = Position.from_dict(log['final'])
        for name, model in models.items():
            _time(deadline)
            limits = {**cfg['search'], 'time_limit': min(cfg['search']['time_limit'], deadline-time.perf_counter())}
            s = search(p, model, **limits)
            rows.append({'opening_index': index, 'evaluator': name, 'position': p.to_dict(), 'limits': limits, 'search': s.to_dict()})
    write_json(output/'searches.json', {'rows': rows})
    medians = {name: statistics.median(r['search']['seconds'] for r in rows if r['evaluator'] == name) for name in models}
    appearances = Counter(name for row in inventory() for name in (row['black'], row['white']))
    forecast = sum(appearances[name]*192*medians[name] for name in medians)
    passed = all(deep_accepted(r['search'], 2) for r in rows)
    result = {'schema': 'jungle-search-leaf-match-probe-v1', **_provenance(root, protocol),
              'freeze_sha256': cfg['inputs']['freeze']['sha256'], 'passed': passed,
              'forward_checks': len(forward), 'maximum_forward_difference': max(r['maximum_difference'] for r in forward),
              'searches': len(rows), 'median_search_seconds': medians, 'evaluator_game_appearances': dict(appearances),
              'forecast_maximum_length_games_seconds': forecast, 'forecast_scope': 'descriptive; 192 turns per evaluator appearance; no depth change',
              'files_sha256': {p.name: sha256_file(p) for p in output.iterdir() if p.is_file()},
              'training_performed': False, 'confirmation_opened': False}
    frozen_models(root, cfg); _size(base, cfg['limits']['artifact_bytes'])
    result['elapsed_seconds'] = time.perf_counter()-started
    result['passed'] = passed and result['elapsed_seconds'] <= cfg['limits']['probe_seconds']
    write_json(output/'result.json', result); _size(base, cfg['limits']['artifact_bytes'])
    return result


def _probe_report(root, cfg, protocol):
    base = _path(root, cfg['output']); folder = base/'probe'
    report = json.loads((folder/'result.json').read_text())
    if (report['schema'] != 'jungle-search-leaf-match-probe-v1' or not report['passed']
            or report['protocol_sha256'] != sha256_file(protocol) or report['freeze_sha256'] != cfg['inputs']['freeze']['sha256']
            or set(report['files_sha256']) != {'openings.json', 'forward.json', 'searches.json'}):
        raise ValueError('valid fixed-depth portable probe required before matches')
    for path, expected in report['code_sha256'].items():
        if sha256_file(_path(root, path)) != expected:
            raise ValueError('probe source changed: ' + path)
    for name, expected in report['files_sha256'].items():
        if sha256_file(folder/name) != expected:
            raise ValueError('probe evidence changed')
    games = json.loads((folder/'openings.json').read_text())['games']; check_openings(games)
    return report, games


def run(root, protocol):
    root = Path(root); started = time.perf_counter(); cfg, protocol = _config(root, Path(protocol))
    probe_result, openings = _probe_report(root, cfg, protocol)
    _, selected = frozen_models(root, cfg); base = _path(root, cfg['output'])
    if (base/'result.json').exists() or (base/'progress.json').exists():
        raise ValueError('preserve previous match results')
    remaining = cfg['limits']['seconds'] - probe_result['elapsed_seconds'] - cfg['limits']['verification_seconds']
    deadline = started + remaining; _time(deadline)
    models, _ = evaluators(root, selected, deadline=deadline); folder = base/'games'; folder.mkdir()
    games = []; used = 0
    for assignment in inventory():
        path = folder/(assignment['id']+'.json')
        def checkpoint(record):
            write_json(path, record); _size(base, cfg['limits']['artifact_bytes'])
        record, nodes = play_game(openings[assignment['opening_index']], assignment, models, cfg['search'],
                                  deadline, cfg['limits']['nodes']-used, checkpoint)
        write_json(path, record); used += nodes
        item = {**assignment, 'path': path.relative_to(root).as_posix(), 'sha256': sha256_file(path), **game_metrics(record)}
        games.append(item); write_json(base/'progress.json', {'games': games, 'nodes': used})
        _size(base, cfg['limits']['artifact_bytes'])
        print(assignment['id'], item['result'], 'turns', item['turns'], flush=True)
        if not record['complete']:
            break
    result = {'schema': RESULT_SCHEMA, **_provenance(root, protocol),
              'freeze_sha256': cfg['inputs']['freeze']['sha256'], 'probe_sha256': sha256_file(base/'probe/result.json'),
              'settings': cfg['search'], 'pairs': [list(p) for p in PAIRS], 'games': games,
              'expected_games': 128, 'complete': len(games) == 128 and all(g['complete'] for g in games),
              'summary': summary(games), 'nodes': used,
              'verification_seconds_reserved': cfg['limits']['verification_seconds'],
              'training_performed': False, 'confirmation_opened': False}
    frozen_models(root, cfg); _size(base, cfg['limits']['artifact_bytes'])
    result['elapsed_seconds'] = time.perf_counter()-started
    result['cumulative_seconds'] = probe_result['elapsed_seconds'] + result['elapsed_seconds']
    write_json(base/'result.json', result)
    _size(base, cfg['limits']['artifact_bytes']); return result


def verify(root, protocol):
    root = Path(root); started = time.perf_counter(); cfg, protocol = _config(root, Path(protocol))
    base = _path(root, cfg['output']); destination = base/'verification.json'
    if destination.exists():
        raise ValueError('preserve previous independent verification')
    report = json.loads((base/'result.json').read_text())
    probe_result, openings = _probe_report(root, cfg, protocol)
    remaining = cfg['limits']['seconds'] - probe_result['elapsed_seconds'] - report['elapsed_seconds']
    deadline = started + min(remaining, cfg['limits']['verification_seconds']); _time(deadline)
    if (report['schema'] != RESULT_SCHEMA or report['protocol_sha256'] != sha256_file(protocol)
            or report['freeze_sha256'] != cfg['inputs']['freeze']['sha256']
            or report['probe_sha256'] != sha256_file(base/'probe/result.json')
            or report['settings'] != cfg['search'] or report['pairs'] != [list(p) for p in PAIRS]
            or report['expected_games'] != 128 or report['training_performed'] or report['confirmation_opened']):
        raise ValueError('match report/protocol identity differs')
    for path, expected in report['code_sha256'].items():
        if sha256_file(_path(root, path)) != expected:
            raise ValueError('match source changed: ' + path)
    expected = inventory(); items = report['games']
    if (not items or len(items) > 128 or any(not r['complete'] for r in items[:-1])
            or len(items) < 128 and items[-1]['complete']
            or report['complete'] != (len(items) == 128 and all(r['complete'] for r in items))
            or any(any(item[k] != row[k] for k in row) for item, row in zip(items, expected))):
        raise ValueError('complete or interrupted match inventory differs')
    _, selected = frozen_models(root, cfg); models, _ = evaluators(root, selected, deadline=deadline)
    totals = Counter(); maximum = 0.
    forward = json.loads((base/'probe/forward.json').read_text())['checks']
    positions = [p.to_dict() for log in openings for p in Game.replay(log).positions[-2:]]
    forward_inventory = [(name, index, p) for name in NAMES for index, p in enumerate(positions)]
    if len(forward) != len(forward_inventory) or len(forward) != probe_result['forward_checks']:
        raise ValueError('probe forward summary differs')
    for row, (name, index, p) in zip(forward, forward_inventory):
        _time(deadline)
        if (row['evaluator'], row['case'], row['position']) != (name, index, p):
            raise ValueError('probe forward metadata differs')
        actual, oracle = row['probabilities'], row['portable_probabilities']
        if any(len(q) != 3 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in q)
               or abs(sum(q)-1) > 1e-6 for q in (actual, oracle)):
            raise ValueError('invalid saved forward probabilities')
        error = max(abs(a-b) for a, b in zip(actual, oracle))
        if error != row['maximum_difference'] or error > 1e-10:
            raise ValueError('probe portable difference differs')
        if max(abs(a-b) for a, b in zip(models[name].probabilities(Position.from_dict(p)), actual)) > 1e-12:
            raise ValueError('probe fast forward differs from saved probabilities')
        totals['forward_vectors'] += 1
    if max(r['maximum_difference'] for r in forward) != probe_result['maximum_forward_difference']:
        raise ValueError('probe forward aggregate differs')
    search_rows = json.loads((base/'probe/searches.json').read_text())['rows']
    search_inventory = [(index, name) for index in range(OPENING_COUNT) for name in ('handcrafted', *NAMES)]
    if [(r['opening_index'], r['evaluator']) for r in search_rows] != search_inventory or probe_result['searches'] != len(search_rows):
        raise ValueError('probe search inventory differs')
    for row in search_rows:
        _time(deadline); p = row['position']; name = row['evaluator']
        turn = {'ply_before': p['ply'], 'side': p['side'], 'evaluator': name, 'search': row['search'],
                'tier': 'common', 'limits': row['limits'], 'position_sha256': digest(p)}
        if p != openings[row['opening_index']]['final'] or not deep_accepted(row['search'], 2):
            raise ValueError('saved probe has an incomplete depth')
        a = audit_turn(p, turn, name, 'common', cfg['search'], models[name], TerminalProof(deadline))
        totals['probe_searches'] += 1; totals['probe_pv_moves'] += a['pv_moves']; maximum = max(maximum, a['score_error'])
    medians = {name: statistics.median(r['search']['seconds'] for r in search_rows if r['evaluator'] == name) for name in models}
    appearances = Counter(name for row in expected for name in (row['black'], row['white']))
    forecast = sum(appearances[name]*192*medians[name] for name in medians)
    if (probe_result['median_search_seconds'] != medians or probe_result['evaluator_game_appearances'] != dict(appearances)
            or probe_result['forecast_maximum_length_games_seconds'] != forecast):
        raise ValueError('probe cost accounting differs')
    for item, assignment in zip(items, expected):
        _time(deadline); path = _path(root, item['path'])
        if path.parent != base/'games' or path.name != assignment['id']+'.json' or sha256_file(path) != item['sha256']:
            raise ValueError('match file identity changed')
        record = json.loads(path.read_text())
        a = audit_game(record, openings[assignment['opening_index']], assignment, cfg['search'], models, deadline)
        if any(item[k] != v for k, v in game_metrics(record).items()):
            raise ValueError('saved match summary differs from replay')
        totals.update(a['checks']); totals['proof_states'] += a['proof_states']; maximum = max(maximum, a['maximum_score_error'])
    cumulative = probe_result['elapsed_seconds'] + report['elapsed_seconds']
    if (report['summary'] != summary(items) or report['nodes'] != sum(g['nodes'] for g in items)
            or report['nodes'] > cfg['limits']['nodes'] or report['cumulative_seconds'] != cumulative
            or cumulative > cfg['limits']['seconds']):
        raise ValueError('aggregate match summary or resource accounting differs')
    _time(deadline); elapsed = time.perf_counter()-started
    result = {'schema': 'jungle-search-leaf-match-verification-v1', 'passed': True,
              'result_sha256': sha256_file(base/'result.json'), 'games': len(items), 'complete': report['complete'],
              'checks': dict(totals), 'maximum_score_error': maximum, 'elapsed_seconds': elapsed,
              'cumulative_seconds': cumulative + elapsed, 'training_performed': False, 'confirmation_opened': False,
              'scope': 'independent all-target replay, every PV and terminal AND/OR claim; no exhaustive full-game minimax'}
    write_json(destination, result); _size(base, cfg['limits']['artifact_bytes']); return result
