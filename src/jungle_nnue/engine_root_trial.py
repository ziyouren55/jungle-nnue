"""Frozen E2a whole-root trial and fresh-opening development screen."""
from datetime import datetime
import csv
import fcntl
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
from statistics import mean, median
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np

from .c12_session import Session
from .engine.benchmark import audit, require, paths
from .engine.cpu_lanes import run_lanes, verify_intervals
from .engine.game import Game
from .engine.native_search import ABI, NativeRules, NativeSearcher, audit_native, build
from .engine.native_terra import ABI as EVAL_ABI, NativeEvaluator, digest, export_model
from .engine.native_transport import SCHEMA, request
from .engine.optimized_search import search
from .engine.rules import Move, Position, adjudicate, legal_moves, play
from .engine.verification import independent_moves, independent_outcome, replay
from .engine_native_trial import read, write
from .engine_native_screen import check_record as check_old_record
from .pikafish_transfer.relation_inference import RelationCPU
from .restart_matches import _family, make_openings

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/experiments/engine-search/e2a.json'
CFG = read(CONFIG)
BASE = ROOT / CFG['out']
ARMS = ('python-native', 'root-native')
SOURCES = ('engine/native/terra_f64.cpp', 'engine/native/search_f64.cpp',
           'src/jungle_nnue/engine/native_search.py', 'src/jungle_nnue/engine/native_terra.py',
           'src/jungle_nnue/engine/native_transport.py', 'src/jungle_nnue/engine/optimized_search.py',
           'src/jungle_nnue/engine/search.py', 'src/jungle_nnue/engine/rules.py',
           'src/jungle_nnue/engine/game.py', 'src/jungle_nnue/engine/verification.py',
           'src/jungle_nnue/engine/benchmark.py', 'src/jungle_nnue/engine/search_experiment.py',
           'src/jungle_nnue/engine/context.py', 'src/jungle_nnue/engine/cpu_lanes.py',
           'src/jungle_nnue/engine_root_trial.py', 'src/jungle_nnue/engine_native_trial.py',
           'src/jungle_nnue/engine_native_screen.py', 'src/jungle_nnue/engine_native_matches.py',
           'src/jungle_nnue/c12_session.py', 'src/jungle_nnue/restart_matches.py',
           'src/jungle_nnue/captures.py', 'src/jungle_nnue/pikafish_transfer/relation_inference.py',
           'src/jungle_nnue/pikafish_transfer/inference.py', 'src/jungle_nnue/pikafish_transfer/relations_v3.py',
           'src/jungle_nnue/pikafish_transfer/terrain_lookup.py', 'src/jungle_nnue/pikafish_transfer/features.py',
           'src/jungle_nnue/pikafish_transfer/geometry.py', 'src/jungle_nnue/pikafish_transfer/vocabulary.py')


def bound(path):
    return dict(path=str(path.relative_to(ROOT)), sha256=digest(path.read_bytes()))


def expected_identity(protocol, name, native=True):
    ref = protocol['models'][name]
    result = dict(abi=EVAL_ABI, source_sha256=ref['source']['sha256'], artifact_sha256=ref['artifact']['sha256'],
                  library_sha256=protocol['build']['library_sha256'])
    if native:
        result['search_abi'] = ABI
    return result


def prepare(lease):
    if (BASE / 'protocol.json').exists():
        return check_protocol()
    cases_path = ROOT / 'artifacts/runs/engine-search/e0-v1/cases.json'
    require(digest(cases_path.read_bytes()) == CFG['base_cases_sha256'], 'E0 cases changed')
    library, receipt = build(ROOT, BASE / 'build')
    write(BASE / 'build/build.json', receipt)
    cases = read(cases_path); models = {}
    for name, ref in cases['players'].items():
        artifact = export_model(ROOT / ref['path'], BASE / 'models' / name, ref['sha256'])
        models[name] = dict(source=ref, artifact=bound(artifact))
    source = [bound(cases_path), bound(ROOT / 'docs/experiments/engine-search-v1/e2a.md')]
    old = ROOT / 'artifacts/runs/engine-search/e1b-screen-v2'
    blocked = set(read(old / 'blocked.json')); source.append(bound(old / 'blocked.json'))
    for folder in (ROOT / 'artifacts/runs/engine-search/e1b-v1/screen', old):
        source.extend([bound(folder / 'protocol.json'), bound(folder / 'openings.json')])
        identity = digest((folder / 'protocol.json').read_bytes())
        for path in sorted(folder.glob('game-*.json')):
            item = read(path); check_old_record(item, identity); source.append(bound(path))
            blocked.update(_family(Position.from_dict(s)) for s in replay(item['log'])[9:])
        for opening in read(folder / 'openings.json')['games']:
            blocked.update(_family(Position.from_dict(s)) for s in replay(opening['log'])[9:])
        if lease.pulse(stage='exclude_parent', sources=len(source)):
            raise InterruptedError('preparation cancelled')
    for i in range(8):
        source.append(bound(ROOT / f'artifacts/runs/engine-search/e0-v1/game-{i:03}.json'))
    source.append(bound(ROOT / 'artifacts/runs/engine-search/e1b-v1/features.json'))
    blocked.update(_family(Position.from_dict(r['position'])) for r in cases['roots'] + cases['tactics'])
    openings = make_openings(dict(opening_seed=CFG['opening_seed'], opening_count=24, opening_plies=16), blocked)
    write(BASE / 'openings.json', openings); write(BASE / 'blocked.json', sorted(blocked))
    topology = {}
    for cpu in CFG['cores'] + [CFG['host_cpu']]:
        folder = Path('/sys/devices/system/cpu') / f'cpu{cpu}/topology'
        topology[str(cpu)] = [(folder / 'physical_package_id').read_text().strip(), (folder / 'core_id').read_text().strip()]
    require(len({tuple(v) for v in topology.values()}) == len(topology), 'CPUs share a physical core')
    protocol = dict(version=CFG['version'], experiment_date=datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat(),
                    revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                    config=bound(CONFIG), code=[bound(ROOT / p) for p in SOURCES], source=source, models=models,
                    library=bound(library), build=receipt, openings=bound(BASE / 'openings.json'), blocked=bound(BASE / 'blocked.json'),
                    topology=topology, python=sys.version)
    write(BASE / 'protocol.json', protocol)
    return protocol


def check_protocol():
    protocol = read(BASE / 'protocol.json')
    refs = [protocol[k] for k in ('config', 'library', 'openings', 'blocked')] + protocol['code'] + protocol['source']
    refs.extend(ref for model in protocol['models'].values() for ref in (model['source'], model['artifact']))
    for ref in refs:
        require(digest((ROOT / ref['path']).read_bytes()) == ref['sha256'], 'protocol source changed: ' + ref['path'])
    return protocol


def load(protocol):
    start = time.perf_counter(); models, searchers, portable = {}, {}, {}
    for name, ref in protocol['models'].items():
        model = NativeEvaluator(ROOT / ref['artifact']['path'], ROOT / protocol['library']['path'],
                                ref['source']['sha256'], ref['artifact']['sha256'])
        models[name] = model; searchers[name] = NativeSearcher(model)
        require(searchers[name].identity == expected_identity(protocol, name), 'loaded identity differs')
        portable[name] = RelationCPU(read(ROOT / ref['source']['path']))
    return models, searchers, portable, time.perf_counter() - start


def measure(p, model, searcher, arm, limits):
    enabled = gc.isenabled(); gc.disable()
    try:
        start = time.perf_counter()
        result = (search(p, model, **limits) if arm == ARMS[0] else searcher.search(p, **limits)).to_dict()
        elapsed = time.perf_counter() - start
        return dict(result=result, elapsed=elapsed, native_identity=model.identity if arm == ARMS[0] else searcher.identity)
    finally:
        if enabled:
            gc.enable()
        gc.collect(0)


def compare_fixed(a, b):
    require(a['completed_depth'] > 0 and b['completed_depth'] > 0, 'zero completed iteration')
    maximum = abs(a['value'] - b['value'])
    require(maximum <= 1e-12, 'fixed score differs')
    ignored = {'value', 'algorithm', 'seconds', 'iterations', 'native_abi', 'root_restored'}
    require({k: v for k, v in a.items() if k not in ignored} == {k: v for k, v in b.items() if k not in ignored},
            'fixed move/PV/counters/stop differ')
    require(len(a['iterations']) == len(b['iterations']), 'iteration count differs')
    for left, right in zip(a['iterations'], b['iterations']):
        maximum = max(maximum, abs(left['value'] - right['value']))
        ignored = {'value', 'seconds', 'cumulative_seconds'}
        require({k: v for k, v in left.items() if k not in ignored} == {k: v for k, v in right.items() if k not in ignored},
                'fixed iteration differs')
    require(maximum <= 1e-12, 'iteration score differs')
    return maximum


def audit_decision(state, decision, limits, portable, protocol, name='M1'):
    if decision['arm'] == ARMS[1]:
        return audit_native(state, decision, limits, portable, expected_identity(protocol, name))
    require(decision['arm'] == ARMS[0] and decision['native_identity'] == expected_identity(protocol, name, False),
            'Python native evaluator identity differs')
    return audit(state, decision, limits, portable)


def rule_check(protocol):
    native = NativeRules(ROOT / protocol['library']['path'])
    cases = read(ROOT / 'artifacts/runs/engine-search/e0-v1/cases.json')
    states, logs = [], []
    for i in range(8):
        old = read(ROOT / f'artifacts/runs/engine-search/e0-v1/game-{i:03}.json')
        require(old['check'] == digest(json.dumps(old['data'], sort_keys=True, allow_nan=False).encode()), 'E0 game checksum')
        log = old['data']['log']; states.extend(replay(log)); logs.append(log)
    states.extend(row['position'] for row in cases['roots'] + cases['tactics'])
    h = sha256(); transitions = 0
    for state in states:
        p = Position.from_dict(state); out = native.inspect(p); end = independent_outcome(state)
        expected = () if end else tuple(Move(*m) for m in independent_moves(state))
        require(out['position'] == p and out['moves'] == expected and out['outcome'] == end, 'native rules differ')
        h.update(json.dumps(state, sort_keys=True).encode())
        for m in expected:
            child = native.inspect(p, (m,)); wanted = play(p, m)
            require(child['position'] == wanted and child['moves'] == legal_moves(wanted), 'native transition differs')
            outcome = adjudicate(wanted)
            require(child['outcome'] == (outcome.to_dict() if outcome else None), 'native child verdict differs')
            h.update(json.dumps(child['position'].to_dict(), sort_keys=True).encode()); transitions += 1
    for log in logs:
        out = native.inspect(Position.from_dict(log['initial']), tuple(Move(*row['move']) for row in log['moves']))
        require(out['position'].to_dict() == log['final'] and out['outcome'] == log['result'], 'native full trajectory differs')
    counts = []
    for row in cases['tactics'][:4]:
        p = Position.from_dict(row['position'])
        for depth in (1, 2):
            a, b = paths(Game(p), depth), native.paths(p, depth)
            require(a == b, 'native path count differs'); counts.append(dict(depth=depth, count=a))
    return dict(states=len(states), transitions=transitions, trajectories=len(logs), path_counts=counts, digest=h.hexdigest())


def tactics(protocol, models, searchers, portable):
    cases = read(ROOT / 'artifacts/runs/engine-search/e0-v1/cases.json')
    parent = read(ROOT / 'artifacts/runs/engine-search/e1b-v1/features.json')['results']['tactic_records']
    records, scores = [], {}
    for name in ('H0', 'M1'):
        answers = []
        for i, row in enumerate(cases['tactics']):
            p = Position.from_dict(row['position']); data = []
            for arm in ARMS:
                decision = dict(arm=arm, **measure(p, models[name], searchers[name], arm, dict(max_nodes=960)))
                audit_decision(row['position'], decision, dict(max_nodes=960), portable[name], protocol, name)
                data.append(decision)
            compare_fixed(data[0]['result'], data[1]['result'])
            old = next(item['native']['result'] for item in parent if item['model'] == name and item['index'] == i)
            compare_fixed(old, data[0]['result'])
            answers.append(data[1]['result']['move'] in row['answers'])
            records.append(dict(model=name, index=i, data=data))
        scores[name] = [sum(answers[:18]), sum(answers[18:])]
    return dict(scores=scores, records=records)


def root_records(indices, models, searchers):
    cases = read(ROOT / 'artifacts/runs/engine-search/e0-v1/cases.json'); rows = []
    for i in indices:
        p = Position.from_dict(cases['roots'][i]['position'])
        models['M1'](p); searchers['M1'].search(p, max_nodes=64)
        data, error = [], 0.
        for rep in range(CFG['repeats']):
            for profile, limits in CFG['profiles'].items():
                group = {}
                for arm in ARMS[::(-1 if (i + rep) % 2 else 1)]:
                    decision = dict(arm=arm, rep=rep, profile=profile, **measure(p, models['M1'], searchers['M1'], arm, limits))
                    data.append(decision); group[arm] = decision['result']
                if profile in ('nodes960', 'depth3'):
                    error = max(error, compare_fixed(group[ARMS[0]], group[ARMS[1]]))
        rows.append(dict(root=i, data=data, max_score_error=error))
    return rows


def validate_game(item, protocol, portable):
    opening = read(BASE / 'openings.json')['games'][item['id'] // 2]
    states = replay(item['log']); offset = len(opening['log']['moves']); sides = list(ARMS[::-1])[::(-1 if item['id'] % 2 else 1)]
    require(item['sides'] == sides and item['opening_family'] == item['id'] // 2 and item['opening_seed'] == opening['seed'], 'wrong game pairing')
    require(item['native_identity'] == expected_identity(protocol, 'M1'), 'game native identity differs')
    require(item['log']['initial'] == opening['log']['initial'] and item['log']['moves'][:offset] == opening['log']['moves']
            and item['log']['result'] is not None and len(item['turns']) == len(states) - 1 - offset, 'wrong opening or partial game')
    for i, decision in enumerate(item['turns'], offset):
        require(decision['arm'] == sides[0 if states[i]['side'] == 1 else 1], 'wrong game actor')
        r = audit_decision(states[i], decision, dict(time_limit=CFG['screen_time_limit']), portable, protocol)
        require(r['move'] == item['log']['moves'][i]['move'], 'wrong played move')
    winner = item['log']['result']['winner']
    score = .5 if not winner else float(sides[0 if winner == 1 else 1] == ARMS[1])
    require(item['score_native'] == score, 'wrong game score')
    blocked = set(read(BASE / 'blocked.json'))
    return any(_family(Position.from_dict(s)) in blocked for s in states[9:])


def game_record(index, protocol, models, searchers):
    opening = read(BASE / 'openings.json')['games'][index // 2]
    game = Game.replay(opening['log']); sides = list(ARMS[::-1])[::(-1 if index % 2 else 1)]; turns = []
    while adjudicate(game.position) is None:
        arm = sides[0 if game.position.side == 1 else 1]
        decision = dict(arm=arm, **measure(game.position, models['M1'], searchers['M1'], arm, dict(time_limit=CFG['screen_time_limit'])))
        require(decision['result']['completed_depth'] > 0, 'zero completed game decision')
        game.push(Move(*decision['result']['move'])); turns.append(decision)
    winner = game.to_dict()['result']['winner']
    return dict(id=index, opening_family=index // 2, opening_seed=opening['seed'], sides=sides, log=game.to_dict(), turns=turns,
                native_identity=expected_identity(protocol, 'M1'),
                score_native=.5 if not winner else float(sides[0 if winner == 1 else 1] == ARMS[1]))


def worker():
    raw = sys.stdin.read(1024 * 1024 + 1); require(len(raw) <= 1024 * 1024, 'oversized request')
    message = json.loads(raw)
    require(set(message) == {'action', 'indices', 'cpu', 'identity'} and message['action'] in ('rules', 'roots', 'game'), 'bad worker request')
    require(type(message['cpu']) is int and message['cpu'] in CFG['cores'] + [CFG['host_cpu']], 'bad worker CPU')
    require(type(message['indices']) is list and all(type(i) is int and 0 <= i < 128 for i in message['indices'])
            and len(set(message['indices'])) == len(message['indices']), 'bad worker IDs')
    require(message['action'] != 'game' or len(message['indices']) == 1 and message['indices'][0] < 48, 'bad game ID')
    require(digest((BASE / 'protocol.json').read_bytes()) == message['identity'], 'worker protocol differs')
    os.sched_setaffinity(0, {message['cpu']}); protocol = check_protocol()
    with (BASE / f"cpu-{message['cpu']}.lock").open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        models, searchers, portable, cold = load(protocol)
        if message['action'] == 'rules':
            data = dict(rules=rule_check(protocol), tactics=tactics(protocol, models, searchers, portable))
        elif message['action'] == 'roots':
            data = root_records(message['indices'], models, searchers)
        else:
            data = game_record(message['indices'][0], protocol, models, searchers)
        reply = dict(results=data, load_seconds=cold, affinity=sorted(os.sched_getaffinity(0)),
                     identities={name: s.identity for name, s in searchers.items()}, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print(json.dumps(dict(schema=SCHEMA, identity=message['identity'], data=reply), allow_nan=False))


def invoke(action, indices, cpu, identity, protocol, cancel=None):
    reply = request([sys.executable, '-B', '-m', 'jungle_nnue.engine_root_trial', 'worker'],
                    dict(action=action, indices=list(indices), cpu=cpu, identity=identity), identity, CFG['worker_timeout'], cancel)
    require(reply['affinity'] == [cpu] and reply['identities'] == {name: expected_identity(protocol, name) for name in protocol['models']},
            'worker CPU or native identity differs')
    if action == 'roots':
        require([r['root'] for r in reply['results']] == list(indices), 'worker roots differ')
    if action == 'game':
        require(reply['results']['id'] == list(indices)[0], 'worker game differs')
    return reply


def save_record(path, item, identity):
    write(path, dict(identity=identity, check=digest(json.dumps(item, sort_keys=True, allow_nan=False).encode()), **item))


def load_record(path, identity):
    item = read(path); body = {k: v for k, v in item.items() if k not in ('identity', 'check')}
    require(item['identity'] == identity and item['check'] == digest(json.dumps(body, sort_keys=True, allow_nan=False).encode()), 'saved checksum or identity differs')
    return item


def summarize(rows):
    result = {}
    for profile in CFG['profiles']:
        stats = {}
        for arm in ARMS:
            data = [d for row in rows for d in row['data'] if d['arm'] == arm and d['profile'] == profile]
            times = sorted(d['elapsed'] for d in data)
            stats[arm] = dict(count=len(data), median_ms=1000 * median(times), p95_ms=1000 * times[int(.95 * len(times))],
                              nps=sum(d['result']['nodes'] for d in data) / sum(times), mean_nodes=mean(d['result']['nodes'] for d in data),
                              depth_rates={str(depth): mean(d['result']['completed_depth'] >= depth for d in data) for depth in (3, 4, 5)},
                              depth64_count=sum(d['result']['completed_depth'] == 64 for d in data),
                              unfinished_node_fraction=sum(d['result']['nodes'] - sum(it['nodes'] for it in d['result']['iterations']) for d in data) / sum(d['result']['nodes'] for d in data))
        ratios = [median(d['elapsed'] for d in row['data'] if d['profile'] == profile and d['arm'] == ARMS[1]) /
                  median(d['elapsed'] for d in row['data'] if d['profile'] == profile and d['arm'] == ARMS[0]) for row in rows]
        stats.update(paired_median_ratio=median(ratios), faster_roots=sum(r < 1 for r in ratios), p95_ratio=stats[ARMS[1]]['p95_ms'] / stats[ARMS[0]]['p95_ms'])
        result[profile] = stats
    result['speed_screen'] = result['nodes960']['paired_median_ratio'] <= .9 and result['nodes960']['p95_ratio'] <= 1.05
    return result


def summarize_games(records, accepted, rejected):
    values = np.array([sum(r['score_native'] for r in records if r['opening_family'] == f) / 2 for f in accepted])
    rng = np.random.default_rng(CFG['statistics_seed'])
    means = values[rng.integers(len(values), size=(20000, len(values)))].mean(axis=1)
    return dict(valid_games=len(records), accepted=accepted, rejected=rejected, score=float(values.mean()),
                ci95=np.quantile(means, [.025, .975]).tolist(), wins=sum(r['score_native'] == 1 for r in records),
                draws=sum(r['score_native'] == .5 for r in records), losses=sum(r['score_native'] == 0 for r in records),
                by_colour={c: mean(r['score_native'] for r in records if r['sides'][0 if c == 'black' else 1] == ARMS[1]) for c in ('black', 'white')},
                mean_depth={a: mean(d['result']['completed_depth'] for r in records for d in r['turns'] if d['arm'] == a) for a in ARMS},
                mean_seconds={a: mean(d['elapsed'] for r in records for d in r['turns'] if d['arm'] == a) for a in ARMS},
                terminal_reasons={k: sum(r['log']['result']['reason'] == k for r in records) for k in sorted({r['log']['result']['reason'] for r in records})})


def export_games(records):
    with (BASE / 'games.csv').open('w', newline='') as stream:
        fields = ['id', 'opening_family', 'opening_seed', 'native_colour', 'winner', 'reason', 'score_native', 'plies', 'cpu']
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for r in records:
            writer.writerow(dict(id=r['id'], opening_family=r['opening_family'], opening_seed=r['opening_seed'],
                                 native_colour='black' if r['sides'][0] == ARMS[1] else 'white', winner=r['log']['result']['winner'],
                                 reason=r['log']['result']['reason'], score_native=r['score_native'], plies=len(r['log']['moves']), cpu=r['lane']['cpu']))


def run():
    require(not subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT).strip(), 'E2a requires a clean worktree')
    BASE.mkdir(parents=True, exist_ok=True); os.sched_setaffinity(0, {CFG['host_cpu']})
    if (BASE / 'summary.json').exists():
        check_protocol(); print('E2a completed; use verify', flush=True); return
    lease_identity = digest(CONFIG.read_bytes() + b''.join((ROOT / p).read_bytes() for p in SOURCES))
    with Session(BASE, lease_identity, CFG['seconds']) as lease:
        try:
            protocol = prepare(lease); identity = digest((BASE / 'protocol.json').read_bytes())
            cancel = lambda: lease.stop.exists() or lease.remaining() <= CFG['reserve']
            if not (BASE / 'rules.json').exists():
                reply = invoke('rules', [], CFG['host_cpu'], identity, protocol, cancel)
                save_record(BASE / 'rules.json', reply, identity)
            checked = load_record(BASE / 'rules.json', identity)
            require(checked['results']['rules']['states'] == 1954, 'missing rule states')
            lease.pulse(stage='rules', states=1954)
            _, _, portable, _ = load(protocol)
            cases = read(ROOT / 'artifacts/runs/engine-search/e0-v1/cases.json')
            for group in (range(16), range(16, 128)):
                missing = [i for i in group if not (BASE / f'root-{i:03}.json').exists()]
                tasks = [tuple(missing[i::len(CFG['cores'])]) for i in range(len(CFG['cores'])) if missing[i::len(CFG['cores'])]]
                def job(indices, cpu, stop):
                    return invoke('roots', indices, cpu, identity, protocol, stop)
                def consume(reply, interval):
                    for row in reply['results']:
                        for d in row['data']:
                            audit_decision(cases['roots'][row['root']]['position'], d, CFG['profiles'][d['profile']], portable['M1'], protocol)
                        save_record(BASE / f"root-{row['root']:03}.json", row, identity)
                    first = reply['results'][0]['root']
                    save_record(BASE / f'worker-{first:03}.json', dict(lane=interval, roots=[r['root'] for r in reply['results']],
                                **{k: v for k, v in reply.items() if k != 'results'}), identity)
                    lease.pulse(stage='performance', roots=len(list(BASE.glob('root-*.json'))))
                run_lanes(tasks, CFG['cores'], job, consume, cancel)
                print('verified roots', len(list(BASE.glob('root-*.json'))), flush=True)
            rows = [load_record(BASE / f'root-{i:03}.json', identity) for i in range(128)]
            stats = summarize(rows); save_record(BASE / 'performance.json', dict(stats=stats, roots=128), identity)
            print(json.dumps(stats, indent=2), flush=True)
            if not stats['speed_screen']:
                save_record(BASE / 'summary.json', dict(status='speed_screen_failed', stats=stats, rules=checked['results']['rules']), identity)
                lease.pulse(stage='completed', speed_screen=False); return
            accepted, rejected = [], []
            for families in (range(4), range(4, 16), *[(f,) for f in range(16, 24)]):
                if len(accepted) == 16:
                    break
                missing = [2*f + swap for f in families for swap in (0, 1) if not (BASE / f'game-{2*f+swap:03}.json').exists()]
                def game_job(index, cpu, stop):
                    return invoke('game', [index], cpu, identity, protocol, stop)
                def game_consume(reply, interval):
                    item = reply['results']; item['overlap'] = validate_game(item, protocol, portable['M1'])
                    item['lane'] = interval; item['affinity'] = reply['affinity']; item['load_seconds'] = reply['load_seconds']; item['peak_kib'] = reply['peak_kib']
                    save_record(BASE / f"game-{item['id']:03}.json", item, identity)
                    lease.pulse(stage='games', games=len(list(BASE.glob('game-*.json'))))
                run_lanes(missing, CFG['cores'], game_job, game_consume, cancel)
                for f in families:
                    pair = [load_record(BASE / f'game-{2*f+swap:03}.json', identity) for swap in (0, 1)]
                    (rejected if any(r['overlap'] for r in pair) else accepted).append(f)
                print('verified families', len(accepted), 'rejected', rejected, flush=True)
            require(len(accepted) == 16, 'insufficient reserve openings')
            records = [load_record(BASE / f'game-{2*f+swap:03}.json', identity) for f in accepted for swap in (0, 1)]
            verify_intervals([load_record(p, identity) for p in BASE.glob('worker-*.json')])
            verify_intervals([load_record(p, identity) for p in BASE.glob('game-*.json')])
            screen = summarize_games(records, accepted, rejected); export_games(records)
            save_record(BASE / 'summary.json', dict(status='completed', stats=stats, rules=checked['results']['rules'],
                        tactics=checked['results']['tactics']['scores'], screen=screen, max_score_error=max(r['max_score_error'] for r in rows)), identity)
            lease.pulse(stage='completed', valid_games=32); print(json.dumps(screen, indent=2), flush=True)
        except InterruptedError:
            lease.stop.touch(); return
        except BaseException as error:
            lease.stop.touch(); write(BASE / 'failure.json', dict(error=repr(error))); raise


def verify():
    protocol = check_protocol(); identity = digest((BASE / 'protocol.json').read_bytes())
    checked = load_record(BASE / 'rules.json', identity)
    require(rule_check(protocol) == checked['results']['rules'], 'recomputed rules differ')
    _, _, portable, _ = load(protocol); cases = read(ROOT / 'artifacts/runs/engine-search/e0-v1/cases.json')
    answers = {'H0': [], 'M1': []}; records = checked['results']['tactics']['records']
    require({(r['model'], r['index']) for r in records} == {(name, i) for name in answers for i in range(50)} and len(records) == 100, 'missing tactics')
    for item in records:
        require([d['arm'] for d in item['data']] == list(ARMS), 'wrong tactical arms')
        compare_fixed(*(d['result'] for d in item['data']))
        row = cases['tactics'][item['index']]
        for decision in item['data']:
            audit_decision(row['position'], decision, dict(max_nodes=960), portable[item['model']], protocol, item['model'])
        answers[item['model']].append((item['index'], item['data'][1]['result']['move'] in row['answers']))
    scores = {name: [sum(v for i, v in data if i < 18), sum(v for i, v in data if i >= 18)] for name, data in answers.items()}
    require(scores == checked['results']['tactics']['scores'], 'tactic score differs')
    rows = []
    for i in range(128):
        row = load_record(BASE / f'root-{i:03}.json', identity); require(row['root'] == i, 'wrong root ID')
        expected = {(rep, profile, arm) for rep in range(CFG['repeats']) for profile in CFG['profiles'] for arm in ARMS}
        require({(d['rep'], d['profile'], d['arm']) for d in row['data']} == expected and len(row['data']) == len(expected), 'missing or duplicate search')
        maximum = 0.
        for d in row['data']:
            audit_decision(cases['roots'][i]['position'], d, CFG['profiles'][d['profile']], portable['M1'], protocol)
        for rep in range(CFG['repeats']):
            for profile in ('nodes960', 'depth3'):
                group = {d['arm']: d['result'] for d in row['data'] if d['rep'] == rep and d['profile'] == profile}
                maximum = max(maximum, compare_fixed(group[ARMS[0]], group[ARMS[1]]))
        require(maximum == row['max_score_error'], 'fixed score error differs'); rows.append(row)
    workers = [load_record(p, identity) for p in BASE.glob('worker-*.json')]
    verify_intervals(workers)
    require(sorted(i for w in workers for i in w['roots']) == list(range(128)), 'worker coverage differs')
    summary = load_record(BASE / 'summary.json', identity); stats = summarize(rows)
    require(summary['stats'] == stats and summary['rules'] == checked['results']['rules'], 'performance summary differs')
    require(load_record(BASE / 'performance.json', identity)['stats'] == stats, 'performance record differs')
    if summary['status'] == 'completed':
        s = summary['screen']; records, all_games = [], []
        require(len(s['accepted']) == 16 and not set(s['accepted']) & set(s['rejected']), 'wrong accepted families')
        for f in s['accepted'] + s['rejected']:
            pair = [load_record(BASE / f'game-{2*f+swap:03}.json', identity) for swap in (0, 1)]
            overlaps = []
            for item in pair:
                require(item['affinity'] == [item['lane']['cpu']], 'saved game CPU differs')
                overlap = validate_game(item, protocol, portable['M1'])
                require(item['overlap'] == overlap, 'saved overlap differs'); overlaps.append(overlap); all_games.append(item)
            require(any(overlaps) == (f in s['rejected']), 'family inclusion differs')
            if f in s['accepted']:
                records.extend(pair)
        verify_intervals(all_games)
        require(s == summarize_games(records, s['accepted'], s['rejected']) and summary['tactics'] == scores, 'game summary differs')
        require(summary['max_score_error'] == max(r['max_score_error'] for r in rows), 'maximum error differs')
        with (BASE / 'games.csv').open() as stream:
            csv_rows = list(csv.DictReader(stream))
        require(len(csv_rows) == 32 and sum(float(r['score_native']) for r in csv_rows) / 32 == s['score'], 'CSV score differs')
    print('verified E2a rules, 100 tactical pairs, 3072 searches and development games', flush=True)


if __name__ == '__main__':
    action = sys.argv[1]
    if action == 'worker':
        worker()
    elif action == 'run':
        run()
    elif action == 'verify':
        verify()
    elif action == 'pause':
        BASE.mkdir(parents=True, exist_ok=True); (BASE / 'STOP').touch()
    elif action == 'status':
        if (BASE / 'status.json').exists():
            s = read(BASE / 'status.json'); print(s['state'], s['progress'], 'used', round(s['used']))
    else:
        raise SystemExit('run | verify | status | pause | worker')
