"""Frozen E6 external protection: original E4a and SIMD versus fixed Misty tiers."""
from datetime import datetime
from zoneinfo import ZoneInfo
import csv
import fcntl
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import uuid
import numpy as np
from .c12_session import Session
from .engine_simd_trial import SimdTrial
from .engine_root_trial import ROOT,read,write,require
from .engine.cpu_lanes import run_lanes,verify_intervals
from .engine.game import Game
from .engine.rules import Move,Position,adjudicate
from .engine.verification import replay
from .engine.native_terra import digest
from .engine.native_transport import SCHEMA,request
from .engine.native_misty import Misty,fen,parse_reply
from .restart_matches import _family,make_openings
CONFIG=ROOT/'configs/experiments/engine-search/e6-external.json'
TIERS=('Misty-D4','Misty-T100')
ARMS=('direct_den-native','simd-native')
HANDSHAKE=('id name MistyJungle 0.0.7','info string progress_limit 200','info string draw_contempt 80','info string classical_skill 1')

def condition(index):
    require(type(index) is int and index>=0,'external game ID')
    slot=index%8
    return dict(family=index//8,arm=ARMS[slot//4],tier=TIERS[(slot%4)//2],student_side=1 if slot%2==0 else -1)

def parse_message(v,cpus,total,identity):
    require(type(v) is dict and set(v)=={'id','cpu','identity'},'external request shape')
    require(type(v['id']) is int and 0<=v['id']<8*total and type(v['cpu']) is int and v['cpu'] in cpus
            and v['identity']==identity,'external request identity/CPU/ID')
    return v

def include_groups(records,families,accepted,rejected,target):
    accepted,rejected=list(accepted),list(rejected)
    for family in families:
        group=[records[8*family+i] for i in range(8)]
        require([g['id'] for g in group]==list(range(8*family,8*family+8)),'external family coverage')
        (rejected if any(g['overlap'] for g in group) else accepted).append(family)
    require(len(accepted)<=target,'external excess eligible families')
    return accepted,rejected

def paired_statistics(records,accepted,rejected,seed):
    require(len(records)==8*len(accepted) and len(accepted)>0 and len(set(accepted))==len(accepted)
            and not set(accepted)&set(rejected),'external statistics coverage')
    by_id={r['id']:r for r in records};require(len(by_id)==len(records),'external duplicate games')
    for r in records:
        c=condition(r['id']);require(r['opening_family']==c['family'] and all(r[k]==c[k] for k in ('arm','tier','student_side')),'external statistical condition identity')
    out={};rng=np.random.default_rng(seed);sample=rng.integers(len(accepted),size=(20000,len(accepted)))
    for tier in TIERS:
        values={arm:[] for arm in ARMS};details={}
        for family in accepted:
            for arm in ARMS:
                group=[by_id[8*family+i] for i in range(8) if condition(8*family+i)['tier']==tier and condition(8*family+i)['arm']==arm]
                require(len(group)==2 and {r['student_side'] for r in group}=={1,-1},'external color pair')
                scores=[r['score_student'] for r in group];require(all(s in (0.,.5,1.) for s in scores),'external score')
                values[arm].append(sum(scores)/2)
        for arm in ARMS:
            group=[r for r in records if r['tier']==tier and r['arm']==arm];scores=[r['score_student'] for r in group];v=np.array(values[arm])
            require(len(group)==2*len(accepted),'external condition labels differ')
            details[arm]=dict(games=len(scores),wins=scores.count(1.),draws=scores.count(.5),losses=scores.count(0.),
                score=float(v.mean()),ci95=np.quantile(v[sample].mean(axis=1),[.025,.975]).tolist(),
                by_colour={c:sum(r['score_student'] for r in group if r['student_side']==side)/len(accepted) for c,side in (('black',1),('white',-1))},
                terminal_reasons={reason:sum(r['log']['result']['reason']==reason for r in group) for reason in sorted({r['log']['result']['reason'] for r in group})})
        delta=np.array(values[ARMS[1]])-np.array(values[ARMS[0]]);ci=np.quantile(delta[sample].mean(axis=1),[.025,.975]).tolist()
        out[tier]=dict(arms=details,new_minus_old=float(delta.mean()),difference_ci95=ci,
                      protection_pass=ci[0]>-.05 if tier=='Misty-D4' else None,
                      interpretation='same-family same-color paired difference; T100 diagnostic only')
    return dict(valid_games=len(records),accepted=list(accepted),rejected=list(rejected),tiers=out,D4_protection_pass=out['Misty-D4']['protection_pass'])

class External(SimdTrial):
    protocol_path='docs/experiments/engine-search-v1/e6.md'
    def __init__(self,config=CONFIG):
        super().__init__(config);self.worker_module='jungle_nnue.engine_simd_external';self.SOURCE=ROOT/self.CFG['source']
        self.SOURCES=tuple(dict.fromkeys((*[p for p in self.SOURCES if not p.startswith('engine/native/')],
                        'src/jungle_nnue/engine_simd_external.py','src/jungle_nnue/engine/native_misty.py')))
    def prepare(self,lease):
        if (self.BASE/'protocol.json').exists():return self.check_protocol()
        parent=read(self.SOURCE/'protocol.json');source=[];blocked=set()
        require(read(self.SOURCE/'status.json')['state']=='completed','SIMD pilot incomplete')
        for folder in (ROOT/p for p in self.CFG['exclude_runs']):
            require(read(folder/'status.json')['state']=='completed','external exclusion incomplete: '+str(folder))
            source.extend(self.bound(folder/p) for p in ('protocol.json','summary.json','blocked.json','openings.json'))
            identity=digest((folder/'protocol.json').read_bytes());blocked.update(read(folder/'blocked.json'))
            for path in sorted(folder.glob('game-*.json')):
                item=self.load_record(path,identity);source.append(self.bound(path));blocked.update(_family(Position.from_dict(s)) for s in replay(item['log'])[9:])
            for opening in read(folder/'openings.json')['games']:blocked.update(_family(Position.from_dict(s)) for s in replay(opening['log'])[9:])
        if lease.pulse(stage='exclude_history',runs=len(self.CFG['exclude_runs'])):raise InterruptedError('external preparation cancelled')
        openings=make_openings(dict(opening_seed=self.CFG['opening_seed'],opening_count=self.CFG['families']+self.CFG['reserve_families'],opening_plies=16),blocked)
        write(self.BASE/'openings.json',openings);write(self.BASE/'blocked.json',sorted(blocked))
        misty_path=ROOT/self.CFG['misty_config'];misty=read(misty_path)
        for ref in (misty['native_binary'],misty['native_provenance']):require(digest((ROOT/ref['path']).read_bytes())==ref['sha256'],'Misty binary/provenance changed')
        provenance=read(ROOT/misty['native_provenance']['path']);require(provenance['success'] and provenance['snapshot_commit']==misty['snapshot_commit'],'Misty snapshot differs')
        refs=[]
        for path,sha in provenance['source_sha256'].items():
            item=self.bound(ROOT/'reference-sources/misty-jungle'/path);require(item['sha256']==sha,'Misty source changed');refs.append(item)
        source.extend((self.bound(misty_path),misty['native_binary'],misty['native_provenance'],*refs,self.bound(ROOT/self.protocol_path),
                       self.bound(self.SOURCE/'protocol.json'),parent['library'],parent['baseline_library']))
        for ref in parent['code']:
            if ref['path'].startswith(('src/jungle_nnue/engine/','src/jungle_nnue/pikafish_transfer/')):
                require(digest((ROOT/ref['path']).read_bytes())==ref['sha256'],'frozen inference/rules changed')
        topology={}
        for cpu in self.CFG['cores']+[self.CFG['host_cpu']]:
            folder=Path('/sys/devices/system/cpu')/f'cpu{cpu}/topology';topology[str(cpu)]=[(folder/'physical_package_id').read_text().strip(),(folder/'core_id').read_text().strip()]
        require(len({tuple(v) for v in topology.values()})==len(topology),'external CPUs share core')
        protocol=dict(version=self.CFG['version'],experiment_date=datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat(),
            revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),config=self.bound(self.CONFIG),
            code=[self.bound(ROOT/p) for p in self.SOURCES],source=source,models={'M1':parent['models']['M1']},unsafe_columns={'M1':parent['unsafe_columns']['M1']},
            library=parent['library'],build=parent['build'],baseline_library=parent['baseline_library'],baseline_build=parent['baseline_build'],
            simd=parent['simd'],direct_den=parent['direct_den'],misty={k:misty[k] for k in ('snapshot_commit','native_binary','native_provenance','native_rule_assumptions')},
            tiers={name:misty['tiers'][name] for name in TIERS},noise=misty['noise'],seed=misty['seed'],
            openings=self.bound(self.BASE/'openings.json'),blocked=self.bound(self.BASE/'blocked.json'),topology=topology,python=sys.version,
            primary_games=8*self.CFG['families'],selection='Exclude whole eight-game family on any historical collision; frozen prefix.')
        require(protocol['noise']==0 and protocol['seed']==1729,'Misty noise/seed differs');write(self.BASE/'protocol.json',protocol);return protocol
    def game_record(self,index,protocol,models,searchers):
        c=condition(index);opening=read(self.BASE/'openings.json')['games'][c['family']];game=Game.replay(opening['log']);turns=[];limits=protocol['tiers'][c['tier']]
        stderr=self.BASE/f'misty-{index:03}-{uuid.uuid4().hex}.stderr'
        engine=None;d=None
        try:
            with Misty(ROOT/protocol['misty']['native_binary']['path'],stderr) as engine:
                while adjudicate(game.position) is None:
                    if game.position.side==c['student_side']:
                        d=dict(actor='student',arm=c['arm'],**self.measure(game.position,models['M1'],searchers['M1'],c['arm'],dict(time_limit=self.CFG['screen_time_limit'])))
                        require(d['result']['completed_depth']>0,'external zero-completed student');move=d['result']['move']
                    else:
                        reply=engine.choose(game.position,limits);d=dict(actor='misty',tier=c['tier'],result=reply);move=reply['move']
                    game.push(Move(*move));turns.append(d)
                handshake=engine.handshake
        except BaseException as exc:
            write(self.BASE/f'failure-game-{index:03}-{uuid.uuid4().hex}.json',dict(
                id=index,condition=c,error=repr(exc),partial_log=game.to_dict(),completed_turns=turns,
                latest_misty=getattr(engine,'latest',None),latest_decision=d,
                stderr=self.bound(stderr) if stderr.exists() else None))
            raise
        winner=game.to_dict()['result']['winner']
        return dict(id=index,opening_family=c['family'],opening_seed=opening['seed'],arm=c['arm'],tier=c['tier'],student_side=c['student_side'],
                    log=game.to_dict(),turns=turns,handshake=handshake,misty_stderr=self.bound(stderr),
                    native_identity=self.expected_identity(protocol,'M1',c['arm']==ARMS[1]),score_student=.5 if not winner else float(winner==c['student_side']))
    def validate_game(self,item,protocol,portable):
        c=condition(item['id']);opening=read(self.BASE/'openings.json')['games'][c['family']]
        require({k:item[k] for k in ('arm','tier','student_side')}=={k:c[k] for k in ('arm','tier','student_side')} and item['opening_family']==c['family'] and item['opening_seed']==opening['seed'],'external pairing')
        require(item['native_identity']==self.expected_identity(protocol,'M1',c['arm']==ARMS[1]),'external native identity')
        require(all(field in item['handshake'] for field in HANDSHAKE) and 'uciok' in item['handshake'],'external handshake')
        ref=item['misty_stderr'];require(digest((ROOT/ref['path']).read_bytes())==ref['sha256'],'external stderr changed')
        states=replay(item['log']);offset=len(opening['log']['moves'])
        require(item['log']['initial']==opening['log']['initial'] and item['log']['moves'][:offset]==opening['log']['moves'] and item['log']['result'] is not None and len(item['turns'])==len(states)-1-offset,'external log/coverage')
        limits=protocol['tiers'][c['tier']];go=f"go depth {limits['depth']} movetime {limits['movetime']} nodes {limits['nodes']} noise 0 seed 1729"
        for i,d in enumerate(item['turns'],offset):
            state=states[i];p=Position.from_dict(state)
            if p.side==c['student_side']:
                require(d['actor']=='student' and d['arm']==c['arm'],'external student actor');result=self.audit_decision(state,d,dict(time_limit=self.CFG['screen_time_limit']),portable,protocol)
            else:
                require(d['actor']=='misty' and d['tier']==c['tier'],'external Misty actor');result=d['result']
                require(result['request_fen']==fen(p) and result['request_go']==go and result['reps_supplied'] is False and 0<=result['seconds']<30,'external Misty request/time')
                parsed=parse_reply(result['response_lines'],p,limits);require(all(result[k]==v for k,v in parsed.items()),'external measured Misty response differs')
            require(result['move']==item['log']['moves'][i]['move'],'external actual move')
        winner=item['log']['result']['winner'];require(item['score_student']==(.5 if not winner else float(winner==c['student_side'])),'external score')
        blocked=set(read(self.BASE/'blocked.json'));return any(_family(Position.from_dict(s)) in blocked for s in states[9:])
    def worker(self):
        raw=sys.stdin.read(1024*1024+1);require(len(raw)<=1024*1024,'external oversized request');identity=digest((self.BASE/'protocol.json').read_bytes())
        msg=parse_message(json.loads(raw),self.CFG['cores'],self.CFG['families']+self.CFG['reserve_families'],identity);os.sched_setaffinity(0,{msg['cpu']});p=self.check_protocol()
        with (self.BASE/f"cpu-{msg['cpu']}.lock").open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);models,searchers,_,cold=self.load(p);item=self.game_record(msg['id'],p,models,searchers)
            reply=dict(item=item,affinity=sorted(os.sched_getaffinity(0)),load_seconds=cold,identity=item['native_identity'],peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            print(json.dumps(dict(schema=SCHEMA,identity=identity,data=reply),allow_nan=False))
    def invoke_game(self,index,cpu,identity,p,cancel):
        try:
            reply=request([sys.executable,'-B','-m',self.worker_module,'worker'],dict(id=index,cpu=cpu,identity=identity),identity,self.CFG['worker_timeout'],cancel);c=condition(index)
        except InterruptedError:raise
        except BaseException as exc:
            write(self.BASE/f'failure-request-{index:03}-{uuid.uuid4().hex}.json',dict(
                id=index,cpu=cpu,protocol_sha256=identity,error=repr(exc),worker_timeout=self.CFG['worker_timeout']))
            raise
        require(reply['item']['id']==index and reply['affinity']==[cpu] and reply['identity']==self.expected_identity(p,'M1',c['arm']==ARMS[1]),'external worker ID/CPU/binary');return reply
    @staticmethod
    def csv_row(item):
        return {**{k:item[k] for k in ('id','opening_family','opening_seed','arm','tier','student_side','score_student')},'winner':item['log']['result']['winner'],'reason':item['log']['result']['reason'],'plies':len(item['log']['moves']),'cpu':item['lane']['cpu']}
    def export_games(self,records):
        fields=('id','opening_family','opening_seed','arm','tier','student_side','score_student','winner','reason','plies','cpu')
        with (self.BASE/'games.csv').open('w') as stream:
            w=csv.DictWriter(stream,fieldnames=fields);w.writeheader()
            for item in records:w.writerow(self.csv_row(item))
    def run(self):
        require(not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT).strip(),'external requires clean frozen tree');self.BASE.mkdir(parents=True,exist_ok=True);os.sched_setaffinity(0,{self.CFG['host_cpu']})
        if (self.BASE/'summary.json').exists():self.check_protocol();print('external completed; use verify');return
        identity=digest(self.CONFIG.read_bytes()+b''.join((ROOT/p).read_bytes() for p in self.SOURCES))
        with Session(self.BASE,identity,self.CFG['seconds']) as lease:
            try:
                p=self.prepare(lease);identity=digest((self.BASE/'protocol.json').read_bytes());_,_,portable,_=self.load(p);accepted,rejected=[],[];next_reserve=self.CFG['families'];groups=[list(range(4)),list(range(4,self.CFG['families']))];cancel=lambda:lease.stop.exists() or lease.remaining()<=self.CFG['reserve']
                while len(accepted)<self.CFG['families']:
                    if groups:families=groups.pop(0)
                    else:
                        count=min(self.CFG['reserve_batch'],self.CFG['families']-len(accepted));require(next_reserve+count<=self.CFG['families']+self.CFG['reserve_families'],'external reserves exhausted');families=list(range(next_reserve,next_reserve+count));next_reserve+=count
                    ids=[8*f+i for f in families for i in list(range(8))[f%8:]+list(range(8))[:f%8]]
                    missing=[i for i in ids if not (self.BASE/f'game-{i:03}.json').exists()]
                    def job(index,cpu,stop):return self.invoke_game(index,cpu,identity,p,stop)
                    def consume(reply,interval):
                        item=reply['item'];item['overlap']=self.validate_game(item,p,portable['M1']);item.update(lane=interval,affinity=reply['affinity'],load_seconds=reply['load_seconds'],peak_kib=reply['peak_kib']);self.save_record(self.BASE/f"game-{item['id']:03}.json",item,identity);lease.pulse(stage='games',raw_games=len(list(self.BASE.glob('game-*.json'))),target=8*self.CFG['families'])
                    run_lanes(missing,self.CFG['cores'],job,consume,cancel);records={i:self.load_record(self.BASE/f'game-{i:03}.json',identity) for i in ids};accepted,rejected=include_groups(records,families,accepted,rejected,self.CFG['families']);lease.pulse(stage='families',accepted=len(accepted),rejected=len(rejected));print('external families',len(accepted),'rejected',rejected,flush=True)
                records=[self.load_record(self.BASE/f'game-{8*f+i:03}.json',identity) for f in accepted for i in range(8)];raw=[self.load_record(path,identity) for path in self.BASE.glob('game-*.json')];verify_intervals(raw)
                s=paired_statistics(records,accepted,rejected,self.CFG['statistics_seed']);s.update(status='completed',raw_games=len(raw),technical_failures=0,scope='M1 external protection only; no main-match pooling');self.export_games(records);self.save_record(self.BASE/'summary.json',s,identity);lease.pulse(stage='completed',valid_games=len(records),raw_games=len(raw));print(json.dumps(s,indent=2),flush=True)
            except InterruptedError:lease.stop.touch();return
            except BaseException as exc:lease.stop.touch();write(self.BASE/'failure.json',dict(error=repr(exc)));raise
    def verify(self):
        p=self.check_protocol();identity=digest((self.BASE/'protocol.json').read_bytes());saved=self.load_record(self.BASE/'summary.json',identity);summary={k:v for k,v in saved.items() if k not in ('identity','check')};_,_,portable,_=self.load(p);accepted,rejected=summary['accepted'],summary['rejected']
        require(len(accepted)==self.CFG['families'] and len(set(accepted+rejected))==len(accepted+rejected) and sorted(accepted+rejected)==list(range(max(accepted+rejected)+1)),'external frozen prefix');records=[];raw=[]
        for family in sorted(accepted+rejected):
            group=[self.load_record(self.BASE/f'game-{8*family+i:03}.json',identity) for i in range(8)];overlaps=[]
            for item in group:
                require(item['affinity']==[item['lane']['cpu']] and item['lane']['cpu'] in self.CFG['cores'],'external CPU');overlap=self.validate_game(item,p,portable['M1']);require(overlap==item['overlap'],'external saved overlap');overlaps.append(overlap);raw.append(item)
            require(any(overlaps)==(family in rejected),'external inclusion')
            if family in accepted:records.extend(group)
        paths=list(self.BASE.glob('game-*.json'));require(len(paths)==len(raw) and {path.name for path in paths}=={f"game-{r['id']:03}.json" for r in raw},'external unaccounted games');verify_intervals(raw)
        s=paired_statistics(records,accepted,rejected,self.CFG['statistics_seed']);s.update(status='completed',raw_games=len(raw),technical_failures=0,scope='M1 external protection only; no main-match pooling');require(summary==s,'external statistics differ')
        with (self.BASE/'games.csv').open() as stream:rows=list(csv.DictReader(stream))
        require(rows==[{k:str(v) for k,v in self.csv_row(r).items()} for r in records],'external CSV differs');print('verified E6 external:',len(records),'valid games,',len(raw),'raw games',flush=True)

if __name__=='__main__':
    study=External();action=sys.argv[1]
    if action in ('run','verify','worker'):getattr(study,action)()
    elif action=='pause':study.BASE.mkdir(parents=True,exist_ok=True);(study.BASE/'STOP').touch()
    elif action=='status':
        if (study.BASE/'status.json').exists():print(read(study.BASE/'status.json'))
    else:raise SystemExit('run | verify | worker | status | pause')
