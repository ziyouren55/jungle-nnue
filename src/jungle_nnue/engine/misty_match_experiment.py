"""Predeclared Misty search-budget ladder, with native transport and project referee."""
import ast
from collections import Counter
import gc
import json
import math
from pathlib import Path
import statistics
import subprocess
import time

from ..data.development import sha256_file
from ..data.supervision_study import committed_config
from ..capacity_restart_matches import WideF1Evaluator
from ..inference import CPUModel
from ..leaf_transfer_matches import FastEvaluator
from ..pikafish_transfer.inference import TransferCPU
from ..restart_matches import _binding, _write, _family, make_openings, summarize
from .game import Game, position_hash
from .native_misty import Misty, fen, parse_reply
from .optimized_search import search as optimized
from .optimized_search import ALGORITHM
from .rules import Move, Position, adjudicate, legal_moves
from .relation_misty import (SCHEMA as RELATION_SCHEMA, TIME_SCHEMA, load_relation_models,
                             validate_protocol, timed_openings)
from ..relation_width_matches import (MISTY_SCHEMA as WIDTH_SCHEMA, load_width_models,
                                     load_width_openings, validate_protocol as validate_width_protocol)
from ..brainking_terra_matches import (MISTY_SCHEMA as BRAINKING_SCHEMA, load_brainking_models,
                                     load_brainking_openings, validate_protocol as validate_brainking_protocol)
from ..wsl_pt_matches import (MISTY_SCHEMA as WSL_PT_SCHEMA, load_models as load_wsl_pt_models,
                             load_openings as load_wsl_pt_openings, validate_misty as validate_wsl_pt_misty)
from .search import search as legacy
from .search_experiment import identity, line_audit, load
from .verification import independent_play, independent_moves, independent_outcome, replay


def scale_players(result):
    """Use every preselected long-budget wide F1, including historical controls."""
    players = {}
    for trial in result['trials'] + result['historical']:
        if trial['architecture'] != 'F1-H512':
            continue
        seed = trial['seed']
        item = trial['selections']['L'] if 'selections' in trial else trial
        condition = item['condition']
        name = f'{condition}-seed{seed}'
        if (name in players or trial['spec'] != {'kind': 'f1', 'hidden': 512}
                or item['binding']['seed'] != seed or item['binding']['condition'] != condition):
            raise ValueError('scale selected model identity differs')
        players[name] = {**{k: item[k] for k in ('path', 'sha256', 'binding')},
                         'spec': trial['spec'], 'state_sha256': item['selected_sha256']}
    expected = {f'F1-H512-{condition}-seed{seed}'
                for seed in (1729, 1730, 1731) for condition in ('C10-L', 'C100-L', 'R10')}
    if set(players) != expected:
        raise ValueError('all nine preselected scale models are required')
    return players


def long_players(result, architecture, seeds=(1729, 1730, 1731)):
    """Bind nested C10/C100 long selections without choosing a new checkpoint."""
    players = {}
    expected = {f'{architecture}-{c}-seed{s}' for s in seeds for c in ('C10-L', 'C100-L')}
    for trial in result['trials']:
        if trial['architecture'] != architecture or trial['seed'] not in seeds:
            continue
        item = trial['selections']['L']; name = f"{item['condition']}-seed{trial['seed']}"
        if (name not in expected or name in players or item['binding']['seed'] != trial['seed']
                or item['binding']['condition'] != item['condition']):
            raise ValueError('long selected model identity differs')
        players[name] = {**{k: item[k] for k in ('path', 'sha256', 'binding')},
                         'spec': trial['spec'], 'state_sha256': item['selected_sha256']}
    if set(players) != expected:
        raise ValueError('all preselected long models are required')
    return players


def load_scale_models(root, cfg):
    result = json.loads(_binding(root, cfg['training_result']).read_text())
    checked = json.loads(_binding(root, cfg['training_verification']).read_text())
    selected = (long_players(result, 'PT-H128') if cfg.get('schema') == 'jungle-misty-pt-scale-v1'
                else scale_players(result))
    if (result['schema'] != 'jungle-large-data-training-result-v1' or not checked['passed']
            or checked['training_result_sha256'] != cfg['training_result']['sha256']
            or cfg['players'] != selected):
        raise ValueError('scale models must match the verified frozen selections')
    evaluators = {}; portable = {}
    for name, item in cfg['players'].items():
        document = json.loads(_binding(root, item).read_text())
        cls = WideF1Evaluator if item['spec']['kind'] == 'f1' else FastEvaluator
        evaluators[name] = cls(document, item['spec'], item['binding'])
        portable[name] = (CPUModel(document) if item['spec']['kind'] == 'f1'
                          else TransferCPU(document))
    return evaluators, portable


def binding(root, protocol, cfg):
    native = _binding(root,cfg['native_binary'])
    provenance = json.loads(_binding(root,cfg['native_provenance']).read_text())
    if provenance['snapshot_commit'] != cfg['snapshot_commit'] or not provenance['success']:
        raise ValueError('native snapshot provenance differs')
    sources = provenance['source_sha256']
    for path in ('jungle-engine/src/main.rs','jungle_rust/src/engine.rs','LICENSE'):
        if sha256_file(root/'reference-sources/misty-jungle'/path) != sources[path]:
            raise ValueError('native snapshot source differs')
    if cfg['schema'] == BRAINKING_SCHEMA:
        evaluators, portable = load_brainking_models(root, cfg)
    elif cfg['schema'] == WSL_PT_SCHEMA:
        evaluators, portable = load_wsl_pt_models(root, cfg)
    elif cfg['schema'] == WIDTH_SCHEMA:
        evaluators, portable = load_width_models(root, cfg)
    elif cfg['schema'] in (RELATION_SCHEMA, TIME_SCHEMA):
        evaluators, portable = load_relation_models(root, cfg)
    elif cfg['schema'] in ('jungle-misty-scale-v1', 'jungle-misty-pt-scale-v1'):
        evaluators, portable = load_scale_models(root, cfg)
    else:
        scfg = json.loads(_binding(root,cfg['student_protocol']).read_text())
        evaluators, portable = load(root,scfg)
    ident = {**identity(root,protocol),'native_binary':cfg['native_binary'],
             'native_provenance':cfg['native_provenance'],'snapshot_commit':cfg['snapshot_commit'],
             'native_source_sha256':sources,
             'oracle_source_sha256':sha256_file(root/'engine/misty/probe.rs')}
    return native,evaluators,portable,ident


def inventory(cfg):
    return [{'id':f'o{oi}-{tier}-{student}-swap{swap}','opening_index':oi,
             'tier':tier,'student':student,'swap':swap,'pair':[student,tier],
             'black':student if swap==0 else tier,'white':tier if swap==0 else student}
            for oi in range(cfg['opening_count']) for tier in cfg['tiers']
            for student in cfg['students'] for swap in (0,1)]


def load_openings(root,cfg):
    if cfg['schema'] == BRAINKING_SCHEMA:
        return load_brainking_openings(root, cfg)
    if cfg['schema'] == WSL_PT_SCHEMA:
        return load_wsl_pt_openings(root, cfg)
    if cfg['schema'] == WIDTH_SCHEMA:
        return load_width_openings(root, cfg)
    forbidden=set()
    if 'forbidden' in cfg:
        document = json.loads(_binding(root, cfg['forbidden']).read_text())
        if (document['schema'] != 'jungle-misty-scale-opening-exclusion-v1'
                or document['public_prefix_plies'] != 8 or document['confirmation_opened']):
            raise ValueError('scale opening exclusions differ')
        forbidden.update(document['families'])
    for bound in cfg.get('previous_matches', []):
        previous=json.loads(_binding(root,bound).read_text())
        for item in previous['games']:
            if item['complete']:
                record=json.loads(_binding(root,item).read_text())
                forbidden.update(_family(Position.from_dict(p)) for p in replay(record['log'])[9:])
    if cfg['schema'] == TIME_SCHEMA:
        return timed_openings(root, cfg, forbidden)
    return make_openings(cfg,forbidden)


def oracle_cases(openings):
    cases=[]
    for i,item in enumerate(openings['games']):
        cases.extend((f'opening{i}-ply{j}',Position.from_dict(p)) for j,p in enumerate(replay(item['log'])))
    fixtures=[({15:1,22:-1,6:-7},1),({22:1,15:-1,6:-7},1),({51:8,52:-1},1),
              ({8:8,9:-1},1),({10:1,17:-8},1),({21:6,24:-2},1),
              ({21:6,24:-2,22:1},1),({21:6,24:-2,22:-1},1),({15:-7,43:2},-1)]
    for i,(pieces,side) in enumerate(fixtures):
        board=[0]*63
        for square,piece in pieces.items():board[square]=piece
        cases.append((f'fixture{i}',Position(tuple(board),side,39,17)))
    return cases


def probe(root,protocol,cfg,compiler):
    started=time.perf_counter();deadline=started+cfg['probe_seconds'];base=root/cfg['output'];base.mkdir(parents=True,exist_ok=True)
    target=base/'probe.json'
    if target.exists():raise ValueError('preserve previous probe')
    native,evaluators,portable,ident=binding(root,protocol,cfg)
    openings=load_openings(root,cfg);_write(base/'openings.json',openings)
    oracle=base/'movegen-probe'
    built=subprocess.run([compiler,'--edition=2021','-C','opt-level=2',
                          str(root/'engine/misty/probe.rs'),'-o',str(oracle)],
                         capture_output=True,text=True,timeout=min(20,max(.1,deadline-time.perf_counter())),cwd=root)
    if built.returncode:raise ValueError('native oracle compile failed: '+built.stderr)
    cases=oracle_cases(openings)
    output=subprocess.run([str(oracle)],input=chr(10).join(fen(p) for _,p in cases)+chr(10),
                          capture_output=True,text=True,timeout=min(10,max(.1,deadline-time.perf_counter())))
    (base/'oracle-stdout.txt').write_text(output.stdout)
    (base/'oracle-stderr.txt').write_text(output.stderr)
    lines=output.stdout.splitlines();checked=[]
    if output.returncode or len(lines)!=len(cases):raise ValueError('native oracle response differs')
    for (name,p),line in zip(cases,lines):
        fields=line.split('|');codes=ast.literal_eval(fields[4]);moves=ast.literal_eval(fields[5])
        decoded=[0 if c==0 else (-c if c<=8 else c-8) for c in codes]
        if (fields[0]!=fen(p) or int(fields[1])!=(1 if p.side==1 else 0)
                or int(fields[2])!=p.no_capture or int(fields[3])!=p.ply//2+1
                or decoded!=list(p.board) or sorted(moves)!=sorted(independent_moves(p.to_dict()))):
            raise ValueError('native FEN/legal-set mismatch at '+name)
        checked.append({'id':name,'position':p.to_dict(),'position_sha256':position_hash(p),
                        'native_codes':codes,'native_moves':[list(m) for m in moves],'legal_count':len(moves)})
    forwards=[]
    if cfg['schema'] in ('jungle-misty-scale-v1', 'jungle-misty-pt-scale-v1', RELATION_SCHEMA, TIME_SCHEMA,
                         WIDTH_SCHEMA, BRAINKING_SCHEMA, WSL_PT_SCHEMA):
        from .context import observation
        for i,item in enumerate(openings['games']):
            for p in Game.replay(item['log']).positions[-2:]:
                for name, evaluator in evaluators.items():
                    obs=observation(p,check_terminal=False)
                    error=max(abs(a-b) for a,b in zip(evaluator.predict(obs),portable[name].predict(obs)))
                    if error>1e-10:raise ValueError('scale opening forward differs')
                    forwards.append({'opening':i,'ply':p.ply,'model':name,'error':error})
    rows=[]
    with Misty(native,base/'probe-stderr.txt') as engine:
        handshake=engine.handshake
        for i,item in enumerate(openings['games']):
            p=Game.replay(item['log']).position
            for side_index in range(2):
                q=p if side_index==0 else Game.replay(item['log']).push(legal_moves(p)[0])
                for tier,limits in cfg['tiers'].items():
                    if time.perf_counter()+3-started>=cfg['probe_seconds']:
                        raise TimeoutError('probe budget exhausted before next search')
                    try:
                        s=engine.choose(q,limits,deadline)
                        if limits['movetime']==0 and s['completed_depth']!=limits['depth'] and s['score_cp']<1000000-24:
                            raise ValueError('fixed-depth probe did not reach declared depth or native winning score')
                    except (ValueError,OSError,TimeoutError) as exc:
                        _write(base/'probe-failure.json',{'opening':i,'side_index':side_index,'tier':tier,
                               'error':str(exc),'response':getattr(engine,'latest',None),'rows':rows})
                        raise
                    rows.append({'opening':i,'side_index':side_index,'tier':tier,
                                 'position':q.to_dict(),'position_sha256':position_hash(q),'search':s})
                    _write(base/'probe-progress.json',{'complete':False,'rows':rows,'seconds':time.perf_counter()-started})
    if time.perf_counter()-started > cfg['probe_seconds']:raise TimeoutError('probe exceeded total budget')
    result={**ident,'schema':'jungle-misty-ladder-probe-v1','record_date':cfg['record_date'],
            'complete':True,'seconds':time.perf_counter()-started,'oracle_cases':checked,
            'oracle_binary_sha256':sha256_file(oracle),'compile_command':built.args,
            'handshake':handshake,'rows':rows,'forward_checks':forwards,
            'openings_sha256':sha256_file(base/'openings.json'),
            'oracle_stdout_sha256':sha256_file(base/'oracle-stdout.txt'),
            'probe_stderr_sha256':sha256_file(base/'probe-stderr.txt')}
    _write(target,result);return result


def check_probe(root,cfg,ident):
    base=root/cfg['output'];p=json.loads((base/'probe.json').read_text())
    if not p['complete'] or any(p[k]!=ident[k] for k in ('protocol_sha256','code_sha256','native_binary','oracle_source_sha256')):
        raise ValueError('require completed frozen probe')
    if sha256_file(base/'openings.json')!=p['openings_sha256']:
        raise ValueError('frozen openings differ')
    return p


def student_search(position, evaluator, spec, *, collect_between_moves=False):
    engine = optimized if spec['search'] == 'optimized' else legacy
    if not collect_between_moves:
        return engine(position, evaluator, **spec['limits']).to_dict()
    enabled = gc.isenabled()
    gc.disable()
    try:
        return engine(position, evaluator, **spec['limits']).to_dict()
    finally:
        if enabled:
            gc.enable()
        # The recursive search retains a cycle until collection. Reclaim it with no active move clock.
        gc.collect(0)


def matches(root,protocol,cfg):
    base=root/cfg['output'];target=base/'matches.json'
    if target.exists() or (base/'match-progress.json').exists():raise ValueError('preserve existing match batch')
    native,evaluators,portable,ident=binding(root,protocol,cfg);check_probe(root,cfg,ident)
    openings=json.loads((base/'openings.json').read_text())
    started=time.perf_counter();deadline=started+cfg['match_seconds'];used=0;items=[];stop=None
    for assignment in inventory(cfg):
        game=Game.replay(openings['games'][assignment['opening_index']]['log']);turns=[];failure=None
        path=base/(assignment['id']+'.json');stderr=base/(assignment['id']+'-stderr.txt')
        with Misty(native,stderr) as engine:
            while adjudicate(game.position) is None:
                if time.perf_counter()+12>=deadline or (base/'STOP').exists():
                    stop='batch_time' if not (base/'STOP').exists() else 'external_stop';break
                if used+2000001>cfg['max_nodes']:
                    stop='batch_nodes';break
                p=game.position;player=assignment['black'] if p.side==1 else assignment['white']
                s=None
                try:
                    if player==assignment['tier']:
                        limits=cfg['tiers'][player];s=engine.choose(p,limits,deadline);kind='native_misty'
                    else:
                        spec=cfg['students'][player];limits=spec['limits'];kind=spec['search']
                        s=student_search(p,evaluators[spec['model']],spec,
                                         collect_between_moves=cfg.get('student_gc_outside_search',False))
                    used+=s['nodes']
                    if kind!='native_misty' and s['completed_depth']<1:
                        raise ValueError('student did not complete first iteration')
                    expected=independent_play(p.to_dict(),s['move'])
                    turns.append({'ply_before':p.ply,'player':player,'position_sha256':position_hash(p),
                                  'limits':limits,'kind':kind,'search':s})
                    game.push(Move(*s['move']))
                    if game.position.to_dict()!=expected:raise ValueError('independent transition differs')
                except (ValueError,OSError,TimeoutError) as exc:
                    rejected=s if s is not None else getattr(engine,'latest',None)
                    if s is None and rejected:
                        for line in rejected.get('response_lines',[]):
                            words=line.split()
                            if 'nodes' in words:
                                used+=max(0,int(words[words.index('nodes')+1]))
                    stop='correctness_or_protocol_failure';failure={'type':type(exc).__name__,'message':str(exc),
                                 'position':p.to_dict(),'player':player,'rejected_response':rejected};break
                if len(turns)%20==0:
                    _write(path,{**assignment,'complete':False,'log':game.to_dict(),'turns':turns})
                    _write(base/'match-progress.json',{'complete':False,'games':items,'active':assignment['id'],
                                                       'active_plies':len(turns),'nodes':used,'seconds':time.perf_counter()-started})
            record={**assignment,'complete':adjudicate(game.position) is not None,'log':game.to_dict(),
                    'turns':turns,'result':game.to_dict()['result'],'failure':failure,'handshake':engine.handshake}
        _write(path,record)
        item={**assignment,'complete':record['complete'],'result':record['result'],'turns':len(turns),
              'path':path.relative_to(root).as_posix(),'sha256':sha256_file(path),
              'stderr_path':stderr.relative_to(root).as_posix(),'stderr_sha256':sha256_file(stderr)}
        items.append(item)
        _write(base/'match-progress.json',{'complete':False,'games':items,'nodes':used,'seconds':time.perf_counter()-started})
        print(json.dumps({'finished_game':assignment['id'],'complete':item['complete'],'result':item['result'],
                          'games':len(items),'seconds':time.perf_counter()-started}),flush=True)
        if not item['complete']:break
        if sum(p.stat().st_size for p in base.iterdir() if p.is_file())>cfg['artifact_bytes']:
            stop='artifact_budget';break
    pairs=[[s,t] for s in cfg['students'] for t in cfg['tiers']]
    result={**ident,'schema':'jungle-misty-ladder-matches-v1','record_date':cfg['record_date'],
            'complete':len(items)==len(inventory(cfg)) and all(i['complete'] for i in items),
            'expected_games':len(inventory(cfg)),'protocol':cfg,'games':items,'stop_reason':stop,
            'nodes':used,'seconds':time.perf_counter()-started,'summary':summarize(items,pairs),
            'openings_sha256':sha256_file(base/'openings.json'),'teacher_calls':0,'training_steps':0}
    _write(target,result);return result


def verify(root,protocol,cfg):
    base=root/cfg['output'];target=base/'verification.json'
    if target.exists():raise ValueError('preserve existing verification')
    native,evaluators,portable,ident=binding(root,protocol,cfg);preflight=check_probe(root,cfg,ident)
    result=json.loads((base/'matches.json').read_text())
    if any(result[k]!=ident[k] for k in ('protocol_sha256','code_sha256','native_binary')):
        raise ValueError('verification identity differs')
    openings=json.loads((base/'openings.json').read_text());expected=inventory(cfg)
    started=time.perf_counter();deadline=started+cfg['verification_seconds']
    if sha256_file(base/'oracle-stdout.txt')!=preflight['oracle_stdout_sha256'] or (base/'probe-stderr.txt').stat().st_size:
        raise ValueError('saved native oracle/probe transport differs')
    for case in preflight['oracle_cases']:
        if sorted(case['native_moves'])!=sorted(map(list,independent_moves(case['position']))):
            raise ValueError('saved native legal-set differs')
    for row in preflight['rows']:
        s=row['search'];parsed=parse_reply(s['response_lines'],Position.from_dict(row['position']),cfg['tiers'][row['tier']])
        if any(parsed[k]!=s[k] for k in parsed):raise ValueError('saved probe response differs')
    played=pvs=native_count=student_count=0;error=0.;nodes=0;stats={}
    for index,item in enumerate(result['games']):
        if any(item[k]!=expected[index][k] for k in expected[index]):raise ValueError('match schedule differs')
        record=json.loads(_binding(root,item).read_text());states=replay(record['log'])
        if any(record[k]!=item[k] for k in expected[index]) or item['turns']!=len(record['turns']):
            raise ValueError('record assignment/turn length differs')
        prefix=openings['games'][item['opening_index']]['log'];offset=len(prefix['moves'])
        if record['log']['initial']!=prefix['initial'] or record['log']['moves'][:offset]!=prefix['moves'] or states[offset]!=prefix['final']:
            raise ValueError('match opening differs')
        if record['complete']!=item['complete'] or record['result']!=item['result'] or len(record['turns'])!=len(states)-offset-1:
            raise ValueError('match completion/turn count differs')
        if record['complete']!=(independent_outcome(states[-1]) is not None):
            raise ValueError('self-reported completion differs from independent terminal')
        for state_index,(p,turn) in enumerate(zip(states[offset:-1],record['turns']),offset):
            if time.perf_counter()>=deadline:raise TimeoutError('verification budget exceeded')
            position=Position.from_dict(p);player=item['black'] if p['side']==1 else item['white'];s=turn['search']
            if player!=turn['player'] or position_hash(position)!=turn['position_sha256'] or turn['ply_before']!=p['ply']:
                raise ValueError('actual turn state/player differs')
            if player==item['tier']:
                limits=cfg['tiers'][player];parsed=parse_reply(s['response_lines'],position,limits)
                if any(parsed[k]!=s[k] for k in parsed) or turn['limits']!=limits or turn['kind']!='native_misty':
                    raise ValueError('saved native response differs')
                go=f"go depth {limits['depth']} movetime {limits['movetime']} nodes {limits['nodes']} noise 0 seed 1729"
                if s['request_fen']!=fen(position) or s['request_go']!=go or s['reps_supplied']:
                    raise ValueError('saved native request differs')
                if s['reported_milliseconds']>s['seconds']*1000+2 or s['seconds']>2+limits['movetime']/1000+.05:
                    raise ValueError('native measured time differs from transport bound')
                native_count+=1
            else:
                spec=cfg['students'][player]
                if turn['limits']!=spec['limits'] or turn['kind']!=spec['search']:raise ValueError('student limits differ')
                limits=spec['limits']
                if not 0<s['nodes']<=limits['max_nodes'] or not 0<=s['evaluations']<=s['nodes'] or not 0<s['completed_depth']<=limits['max_depth']:
                    raise ValueError('student actual node/depth budget differs')
                if not math.isfinite(s['seconds']) or not 0<=s['seconds']<=limits['time_limit']+.2:
                    raise ValueError('student actual time differs')
                error=max(error,line_audit(p,s,portable[spec['model']]));pvs+=len(s['pv']);student_count+=1
                if spec['search']=='optimized':
                    if (s['algorithm']!=ALGORITHM or [i['depth'] for i in s['iterations']]!=list(range(1,s['completed_depth']+1))
                            or s['tt_entries']>50000 or s['hint_entries']>50000 or s['tt_capacity']!=50000 or not s['use_ordering']):
                        raise ValueError('student algorithm/iteration/table contract differs')
                    last=s['iterations'][-1]
                    if any(last[k]!=s[k] for k in ('move','value','pv')) or last['depth']!=s['completed_depth']:
                        raise ValueError('student published partial iteration')
                elif s['completed_depth']!=2 and s['stop_reason']!='proven_win':
                    raise ValueError('legacy did not complete two layers or proven win')
            expected_child=independent_play(p,s['move'])
            if expected_child!=states[state_index+1]:raise ValueError('saved chosen move differs from real transition')
            bucket=stats.setdefault(player,{'moves':0,'nodes':0,'seconds':0.,'depths':Counter(),'wall_times':[]})
            bucket['moves']+=1;bucket['nodes']+=s['nodes'];bucket['seconds']+=s['seconds']
            bucket['depths'][s['completed_depth']]+=1;bucket['wall_times'].append(s['seconds'])
            nodes+=s['nodes'];played+=1
        stderr=root/item['stderr_path']
        if sha256_file(stderr)!=item['stderr_sha256'] or stderr.stat().st_size:
            raise ValueError('native stderr was not empty or changed')
    pairs=[[s,t] for s in cfg['students'] for t in cfg['tiers']]
    if summarize(result['games'],pairs)!=result['summary'] or nodes!=result['nodes']:
        raise ValueError('aggregate results/nodes differ')
    complete=len(result['games'])==len(expected) and all(i['complete'] for i in result['games'])
    if complete!=result['complete'] or nodes>cfg['max_nodes'] or result['seconds']>cfg['match_seconds']+2:
        raise ValueError('batch coverage or resource budget differs')
    for bucket in stats.values():
        times=bucket.pop('wall_times');bucket['median_seconds']=statistics.median(times);bucket['max_seconds']=max(times)
        bucket['median_depth']=statistics.median([d for d,n in bucket['depths'].items() for _ in range(n)])
    output={'schema':'jungle-misty-ladder-verification-v1','record_date':cfg['record_date'],
            'verified_saved_records':True,'complete':result['complete'],'games':sum(i['complete'] for i in result['games']),
            'result_sha256':sha256_file(base/'matches.json'),'played_moves':played,'native_responses':native_count,
            'student_searches':student_count,'student_pv_plies':pvs,'max_portable_pv_error':error,
            'stats':stats,'summary':result['summary'],'seconds':time.perf_counter()-started,
            'scope':'Independent transitions, native transport, student PV values; no native full-PV/proven-score assertion.'}
    _write(target,output);return output


def run(root,protocol,phase,compiler='rustc'):
    cfg=committed_config(root,protocol)
    if cfg['schema'] == BRAINKING_SCHEMA:
        validate_brainking_protocol(cfg)
    elif cfg['schema'] == WSL_PT_SCHEMA:
        validate_wsl_pt_misty(cfg)
    elif cfg['schema'] == WIDTH_SCHEMA:
        validate_width_protocol(cfg)
    elif cfg['schema'] in (RELATION_SCHEMA, TIME_SCHEMA):
        validate_protocol(cfg)
    elif cfg['schema'] in ('jungle-misty-scale-v1', 'jungle-misty-pt-scale-v1'):
        limits={'max_depth':64,'max_nodes':2000000,'time_limit':0.1}
        expected={f'F1-H512-{c}-seed{s}' for s in (1729,1730,1731) for c in ('C10-L','C100-L','R10')}
        if cfg['schema'] == 'jungle-misty-pt-scale-v1':
            expected={f'PT-H128-{c}-seed{s}' for s in (1729,1730,1731) for c in ('C10-L','C100-L')}
        count = 192 if cfg['schema'] == 'jungle-misty-pt-scale-v1' else 288
        if (len(inventory(cfg))!=count or set(cfg['students'])!=expected or cfg['opening_count']!=4
                or cfg['opening_plies']!=16 or any(v!={'model':k,'search':'optimized','limits':limits}
                                                    for k,v in cfg['students'].items())
                or cfg['tiers']!={'Misty-D1':{'depth':1,'movetime':0,'nodes':200000},
                                 'Misty-D2':{'depth':2,'movetime':0,'nodes':200000},
                                 'Misty-D4':{'depth':4,'movetime':0,'nodes':200000},
                                 'Misty-T100':{'depth':24,'movetime':100,'nodes':200000}}
                or not 0<cfg['match_seconds']<=2340 or not 0<cfg['max_nodes']<=600000000
                or not 0<cfg['artifact_bytes']<=300000000):
            raise ValueError('unexpected scale comparison inventory or budget')
    elif cfg['schema']!='jungle-misty-ladder-v1' or len(inventory(cfg))!=96:
        raise ValueError('unexpected predeclared ladder protocol')
    if cfg['noise']!=0 or cfg['seed']!=1729:
        raise ValueError('native randomness contract differs')
    return probe(root,protocol,cfg,compiler) if phase=='probe' else {'matches':matches,'verify':verify}[phase](root,protocol,cfg)
