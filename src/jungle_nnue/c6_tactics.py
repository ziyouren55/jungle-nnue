"""Construct independent bounded terminal tactics from the C5 held-out pool."""
from collections import Counter
import random
import time

from .c3_rollouts import bound, evaluators, read, search_target, search_turn, write_rows
from .c3_training import read_jsonl
from .c4_audit import tactical_oracle
from .c6_labels import root_id
from .engine.decision_verification import TerminalProof
from .engine.rules import Position
from .engine.verification import independent_moves, independent_play
from .restart_matches import _binding, _write


def near_either_den(state):
    for i,value in enumerate(state['board']):
        if value:
            den=3 if value>0 else 59
            if abs(i//7-den//7)+abs(i%7-den%7)<=2:
                return True
    return False


def prove_tactic(state, root_deadline):
    side=state['side']
    proof=TerminalProof(root_deadline)
    moves=independent_moves(state)
    children=[(move,independent_play(state,move)) for move in moves]
    wins=[list(move) for move,after in children if proof.can_force(after,side,2)]
    if wins:
        return {'kind':'force_win_in_three_plies','horizon_plies':3,'acceptable':wins,'states':proof.states}
    safe=[list(move) for move,after in children if not proof.can_force(after,-side,3)]
    if safe and len(safe)<len(moves):
        return {'kind':'avoid_proven_loss_in_four_plies','horizon_plies':4,'acceptable':safe,'states':proof.states}
    return None


def complex_tactics(root, base, cfg, players):
    folder=base/'tactics'
    folder.mkdir(exist_ok=True)
    result=folder/'result.json'
    if result.exists():
        document=read(result)
        if document['players']!=players:
            raise ValueError('C6 tactic evaluation weights changed')
        return document
    source=read(_binding(root,cfg['c5_dataset']))['dev']
    held=[row for row in read_jsonl(_binding(root,source))
          if 4<=sum(bool(x) for x in row['position']['board'])<=8 and near_either_den(row['position'])]
    random.Random(cfg['seed']+60).shuffle(held)
    cases=[];kinds=Counter();games=Counter();seen=set();timeouts=0
    deadline=time.perf_counter()+420
    for row in held[:1200]:
        if time.perf_counter()>=deadline or len(cases)>=32:
            break
        state=row['position']
        family=row['board_family']
        if family in seen or games[row['game_id']]>=2 or tactical_oracle(state) is not None:
            continue
        seen.add(family)
        try:
            proof=prove_tactic(state,min(deadline,time.perf_counter()+2))
        except ValueError as error:
            if 'budget exceeded' not in str(error):
                raise
            timeouts+=1
            continue
        if proof is not None and kinds[proof['kind']]<16:
            kinds[proof['kind']]+=1
            games[row['game_id']]+=1
            cases.append({'id':root_id(row),'position':state,'family':family,'proof':proof})
    write_rows(folder/'cases.jsonl',cases)
    fast,portable=evaluators(root,players)
    comparisons=Counter()
    for row in cases:
        state=row['position'];p=Position.from_dict(state)
        row['results']={}
        for name in players:
            budgets=(768,960,6144) if name=='H0' else (960,)
            row['results'][name]={}
            for budget in budgets:
                sr=search_turn(p,fast[name],budget,15,None)
                q,kind,error=search_target(state,sr,portable[name])
                correct=sr['move'] in row['proof']['acceptable']
                comparisons[f'{name}@{budget}']+=correct
                row['results'][name][str(budget)]={'move':sr['move'],'pv':sr['pv'],'q':q,'kind':kind,
                                                    'correct':correct,'verify_error':error}
    write_rows(folder/'answers.jsonl',cases)
    report={'passed':True,'players':players,'cases':len(cases),'kind_counts':dict(kinds),'source_games':len(games),
            'timeouts':timeouts,'correct':dict(comparisons),'cases_ref':bound(root,folder/'cases.jsonl'),
            'answers':bound(root,folder/'answers.jsonl'),'source':source}
    _write(result,report)
    return report


def proof_lane(rows, cpu):
    import os
    os.sched_setaffinity(0, {cpu})
    outcomes = []
    for row in rows:
        state = row['position']
        if tactical_oracle(state) is not None:
            continue
        try:
            proof = prove_tactic(state, time.perf_counter() + 1.5)
        except ValueError as error:
            if 'budget exceeded' not in str(error):
                raise
            outcomes.append((row, None, True))
            continue
        if proof is not None:
            outcomes.append((row, proof, False))
    return outcomes


def supplement(root, base, cfg):
    """Broaden the held-out proof search while the fixed-endpoint matches run."""
    from concurrent.futures import ProcessPoolExecutor
    start=time.time()
    target=base/'tactics'/'supplement'
    target.mkdir(parents=True,exist_ok=True)
    src=read(_binding(root,cfg['c5_dataset']))['dev']
    already={r['family'] for r in read_jsonl(base/'tactics/cases.jsonl')}
    first=read(base/'tactics/result.json')
    rows=[row for row in read_jsonl(_binding(root,src))
          if sum(bool(x) for x in row['position']['board'])>=3 and near_either_den(row['position'])
          and row['board_family'] not in already]
    random.Random(cfg['seed']+61).shuffle(rows)
    pool=[]
    seen=set(already)
    for row in rows:
        if row['board_family'] not in seen:
            seen.add(row['board_family'])
            pool.append(row)
    pool=pool[:1000]
    order={root_id(row):i for i,row in enumerate(pool)}
    cpus=cfg['early_cpus']
    outcomes=[]
    with ProcessPoolExecutor(max_workers=len(cpus)) as exe:
        jobs=[exe.submit(proof_lane,pool[i::len(cpus)],cpu) for i,cpu in enumerate(cpus)]
        for item in jobs:
            outcomes.extend(item.result())
    outcomes.sort(key=lambda item:order[root_id(item[0])])
    cases=[]
    kinds=Counter()
    by_game=Counter()
    timeouts=sum(x[2] for x in outcomes)
    for row,proof,timeout in outcomes:
        if timeout or kinds[proof['kind']]>=16 or by_game[row['game_id']]>=2:
            continue
        kinds[proof['kind']]+=1
        by_game[row['game_id']]+=1
        cases.append({'id':root_id(row),'position':row['position'],'family':row['board_family'],'proof':proof})
    write_rows(target/'cases.jsonl',cases)
    players=first['players']
    fast,portable=evaluators(root,players)
    correct=Counter()
    for row in cases:
        state=row['position']
        p=Position.from_dict(state)
        row['results']={}
        for name in players:
            row['results'][name]={}
            for budget in ((768,960,3072,6144) if name=='H0' else (960,)):
                decision=search_turn(p,fast[name],budget,15,None)
                q,kind,error=search_target(state,decision,portable[name])
                passed=decision['move'] in row['proof']['acceptable']
                correct[f'{name}@{budget}']+=passed
                row['results'][name][str(budget)]={'move':decision['move'],'pv':decision['pv'],'q':q,'kind':kind,
                                                 'correct':passed,'verify_error':error}
    write_rows(target/'answers.jsonl',cases)
    regressions={name:sum(row['results']['H0']['960']['correct'] and not row['results'][name]['960']['correct']
                           for row in cases) for name in players}
    report={'passed':True,'tried':len(pool),'timeouts':timeouts,'cases':len(cases),
            'kind_counts':dict(kinds),'correct':dict(correct),'regressions_against_h0_960':regressions,
            'wall_seconds':time.time()-start,'source':src,'answers':bound(root,target/'answers.jsonl')}
    _write(target/'result.json',report)
    return report
