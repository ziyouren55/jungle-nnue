"""Independent E6 SIMD/E4a confirmation with separate M1 and H0 cohorts."""
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from zoneinfo import ZoneInfo

from .c12_session import Session
from .engine.cpu_lanes import run_lanes, verify_intervals
from .engine.rules import Position
from .engine.verification import replay
from .engine.native_transport import SCHEMA, request
from .engine.native_terra import digest
from .engine_simd_trial import SimdTrial
from .engine_root_trial import ROOT, TrialRunner, read, write, require
from .restart_matches import _family, make_openings

CONFIG = ROOT / 'configs/experiments/engine-search/e6-m1.json'


def classify_ci(ci, margin):
    low, high = ci
    return dict(direction='improvement' if low > .5 else 'regression' if high < .5 else 'undetermined',
                noninferior_5pp=low > .5-margin,
                degradation_upper95_pp=max(0.,100*(.5-low)))


def parse_message(msg, cpus, families, identity):
    require(isinstance(msg,dict) and set(msg)=={'id','cpu','identity'},'bad confirmation request')
    require(type(msg['id']) is int and 0 <= msg['id'] < 2*families,'bad confirmation game ID')
    require(type(msg['cpu']) is int and msg['cpu'] in cpus,'bad confirmation CPU')
    require(msg['identity']==identity,'confirmation identity differs')
    return msg


def include_pairs(records, families, accepted, rejected, target):
    accepted,rejected=list(accepted),list(rejected)
    for family in families:
        pair=[records[2*family],records[2*family+1]]
        require([r['id'] for r in pair]==[2*family,2*family+1],'wrong completed pair')
        if any(r['overlap'] for r in pair): rejected.append(family)
        else: accepted.append(family)
    require(len(accepted)<=target,'unplanned excess families')
    return accepted,rejected


class Confirmation(SimdTrial):
    def __init__(self, config=CONFIG):
        SimdTrial.__init__(self,config)
        self.ARMS=('direct_den-native','simd-native')
        self.worker_module='jungle_nnue.engine_simd_confirm'
        self.SOURCE=ROOT/self.CFG['source']
        self.SOURCES=(*self.SOURCES,'src/jungle_nnue/engine_simd_confirm.py')

    def prepare(self, lease):
        if (self.BASE/'protocol.json').exists(): return self.check_protocol()
        parent=read(self.SOURCE/'protocol.json'); chosen=self.CFG['model']
        require(read(self.SOURCE/'status.json')['state']=='completed','SIMD pilot incomplete')
        old_identity=digest((self.SOURCE/'protocol.json').read_bytes())
        old_summary=self.load_record(self.SOURCE/'summary.json',old_identity)
        require(old_summary['status']=='completed' and old_summary['screen']['valid_games']==32,'SIMD pilot evidence incomplete')
        pinned=[]
        # Retain original source bytes even where the current development tree has later instrumentation.
        for ref in parent['code']:
            payload=subprocess.check_output(['git','show',parent['revision']+':'+ref['path']],cwd=ROOT)
            require(digest(payload)==ref['sha256'],'frozen SIMD source differs: '+ref['path'])
            path=self.BASE/'frozen-source'/ref['path'];path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():require(path.read_bytes()==payload,'frozen source archive changed')
            else:path.write_bytes(payload)
            pinned.append(self.bound(path))
        refs=[self.bound(self.SOURCE/p) for p in ('protocol.json','summary.json','blocked.json','openings.json')]
        blocked=set()
        for prior in self.CFG['exclude']:
            folder=ROOT/prior;previous=read(folder/'protocol.json');ident=digest((folder/'protocol.json').read_bytes())
            require(read(folder/'status.json')['state']=='completed','exclusion run incomplete')
            refs.extend(self.bound(folder/p) for p in ('protocol.json','summary.json','blocked.json','openings.json'))
            blocked.update(read(folder/'blocked.json'))
            for path in sorted(folder.glob('game-*.json')):
                item=self.load_record(path,ident);refs.append(self.bound(path))
                blocked.update(_family(Position.from_dict(state)) for state in replay(item['log'])[9:])
            for opening in read(folder/'openings.json')['games']:
                blocked.update(_family(Position.from_dict(state)) for state in replay(opening['log'])[9:])
        if lease.pulse(stage='exclude_history',model=chosen):raise InterruptedError('confirmation preparation cancelled')
        openings=make_openings(dict(opening_seed=self.CFG['opening_seed'],opening_count=self.CFG['families']+self.CFG['reserve_families'],opening_plies=16),blocked)
        write(self.BASE/'openings.json',openings);write(self.BASE/'blocked.json',sorted(blocked))
        topology={}
        for cpu in self.CFG['cores']+[self.CFG['host_cpu']]:
            folder=Path('/sys/devices/system/cpu')/f'cpu{cpu}/topology'
            topology[str(cpu)]=[(folder/'physical_package_id').read_text().strip(),(folder/'core_id').read_text().strip()]
        require(len({tuple(v) for v in topology.values()})==len(topology),'confirmation CPUs share physical core')
        protocol=dict(version=self.CFG['version'],experiment_date=datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat(),revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            config=self.bound(self.CONFIG),code=[self.bound(ROOT/p) for p in self.SOURCES],source=[*refs,*pinned,parent['library'],parent['baseline_library'],self.bound(ROOT/'docs/experiments/engine-search-v1/e6.md')],
            model_name=chosen,models={'M1':parent['models'][chosen]},unsafe_columns={'M1':parent['unsafe_columns'][chosen]},library=parent['library'],build=parent['build'],baseline_library=parent['baseline_library'],baseline_build=parent['baseline_build'],
            openings=self.bound(self.BASE/'openings.json'),blocked=self.bound(self.BASE/'blocked.json'),topology=topology,python=sys.version,pilot_score=old_summary['screen']['score'],pilot_games=32,pilot_model_name='M1',primary_games=2*self.CFG['families'],
            selection='First eligible families in frozen order; no outcome-based stopping.',simd=parent['simd'],direct_den=parent['direct_den'])
        write(self.BASE/'protocol.json',protocol);return protocol

    def worker(self):
        raw=sys.stdin.read(1024*1024+1); require(len(raw)<=1024*1024,'oversized confirmation request')
        identity=digest((self.BASE/'protocol.json').read_bytes())
        msg=parse_message(json.loads(raw),self.CFG['cores'],self.CFG['families']+self.CFG['reserve_families'],identity)
        os.sched_setaffinity(0,{msg['cpu']}); protocol=self.check_protocol()
        with (self.BASE/f"cpu-{msg['cpu']}.lock").open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            models,searchers,_,cold=self.load(protocol)
            item=self.game_record(msg['id'],protocol,models,searchers)
            reply=dict(item=item,affinity=sorted(os.sched_getaffinity(0)),load_seconds=cold,
                       identities={arm:backend.identity for arm,backend in searchers['M1'].arms.items()},
                       peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            print(json.dumps(dict(schema=SCHEMA,identity=identity,data=reply),allow_nan=False))

    def invoke_game(self, index, cpu, identity, protocol, cancel):
        reply=request([sys.executable,'-B','-m',self.worker_module,'worker',str(self.CONFIG.relative_to(ROOT))],dict(id=index,cpu=cpu,identity=identity),
                      identity,self.CFG['worker_timeout'],cancel)
        expected={self.ARMS[0]:self.expected_identity(protocol,'M1',False),self.ARMS[1]:self.expected_identity(protocol,'M1')}
        require(reply['item']['id']==index and reply['affinity']==[cpu] and reply['identities']==expected,
                'confirmation worker game, CPU or binary differs')
        return reply

    def summarize_confirmation(self, records, accepted, rejected):
        require(len(accepted)==self.CFG['families'] and len(records)==2*self.CFG['families'],'confirmation incomplete')
        result=self.summarize_games(records,accepted,rejected)
        result['assessment']=classify_ci(result['ci95'],self.CFG['noninferiority_margin'])
        result['scope']='Independent '+self.CFG['model']+' 350ms SIMD/E4a E6 comparison; separate from pilot and external protection.'
        result['model_name']=self.CFG['model']
        result['promotion_direction']=result['ci95'][0]>.5 if self.CFG['model']=='M1' else result['ci95'][0]>.45
        result['pilot_in_primary']=False
        return result

    def run(self):
        require(not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT).strip(),'confirmation requires a clean worktree')
        self.BASE.mkdir(parents=True,exist_ok=True); os.sched_setaffinity(0,{self.CFG['host_cpu']})
        if (self.BASE/'summary.json').exists(): self.check_protocol(); print('confirmation complete; use verify'); return
        lease_identity=digest(self.CONFIG.read_bytes()+b''.join((ROOT/p).read_bytes() for p in self.SOURCES))
        with Session(self.BASE,lease_identity,self.CFG['seconds']) as lease:
            try:
                protocol=self.prepare(lease); identity=digest((self.BASE/'protocol.json').read_bytes())
                _,_,portable,_=self.load(protocol)
                cancel=lambda:lease.stop.exists() or lease.remaining()<=self.CFG['reserve']
                accepted,rejected=[],[]; next_reserve=self.CFG['families']
                groups=[list(range(4)),list(range(4,self.CFG['families']))]
                while len(accepted)<self.CFG['families']:
                    if groups: families=groups.pop(0)
                    else:
                        count=min(self.CFG['reserve_batch'],self.CFG['families']-len(accepted))
                        require(next_reserve+count<=self.CFG['families']+self.CFG['reserve_families'],'reserve families exhausted')
                        families=list(range(next_reserve,next_reserve+count)); next_reserve+=count
                    ids=[2*f+swap for f in families for swap in (0,1)]
                    missing=[i for i in ids if not (self.BASE/f'game-{i:03}.json').exists()]
                    def job(index,cpu,stop): return self.invoke_game(index,cpu,identity,protocol,stop)
                    def consume(reply,interval):
                        item=reply['item']; item['overlap']=self.validate_game(item,protocol,portable['M1'])
                        item.update(lane=interval,affinity=reply['affinity'],load_seconds=reply['load_seconds'],peak_kib=reply['peak_kib'])
                        self.save_record(self.BASE/f"game-{item['id']:03}.json",item,identity)
                        lease.pulse(stage='games',completed=len(list(self.BASE.glob('game-*.json'))),target=2*self.CFG['families'])
                    run_lanes(missing,self.CFG['cores'],job,consume,cancel)
                    records={i:self.load_record(self.BASE/f'game-{i:03}.json',identity) for i in ids}
                    accepted,rejected=include_pairs(records,families,accepted,rejected,self.CFG['families'])
                    lease.pulse(stage='families',accepted=len(accepted),rejected=len(rejected),completed=len(list(self.BASE.glob('game-*.json'))))
                    print('confirmation families',len(accepted),'rejected',rejected,flush=True)
                records=[self.load_record(self.BASE/f'game-{2*f+swap:03}.json',identity) for f in accepted for swap in (0,1)]
                all_records=[self.load_record(p,identity) for p in self.BASE.glob('game-*.json')]
                verify_intervals(all_records)
                summary=self.summarize_confirmation(records,accepted,rejected); self.export_games(records)
                self.save_record(self.BASE/'summary.json',summary,identity)
                lease.pulse(stage='completed',valid_games=len(records),raw_games=len(all_records))
                print(json.dumps(summary,indent=2),flush=True)
            except InterruptedError: lease.stop.touch(); return
            except BaseException as error:
                lease.stop.touch(); write(self.BASE/'failure.json',dict(error=repr(error))); raise

    def verify(self):
        protocol=self.check_protocol(); identity=digest((self.BASE/'protocol.json').read_bytes())
        saved=self.load_record(self.BASE/'summary.json',identity)
        summary={k:v for k,v in saved.items() if k not in ('identity','check')}
        _,_,portable,_=self.load(protocol)
        accepted,rejected=summary['accepted'],summary['rejected']
        require(len(set(accepted))==len(accepted) and len(set(rejected))==len(rejected) and not set(accepted)&set(rejected),
                'duplicate or conflicting confirmation families')
        require(sorted(accepted+rejected)==list(range(max(accepted+rejected)+1)),'confirmation is not the frozen prefix')
        records=[]; all_records=[]
        for family in sorted(accepted+rejected):
            pair=[self.load_record(self.BASE/f'game-{2*family+swap:03}.json',identity) for swap in (0,1)]
            require([r['id'] for r in pair]==[2*family,2*family+1],'saved confirmation pair differs')
            overlaps=[]
            for item in pair:
                require(item['affinity']==[item['lane']['cpu']]
                        and item['lane']['cpu'] in self.CFG['cores'],'saved confirmation ID or CPU differs')
                overlap=self.validate_game(item,protocol,portable['M1'])
                require(overlap==item['overlap'],'saved confirmation overlap differs')
                overlaps.append(overlap); all_records.append(item)
            require(any(overlaps)==(family in rejected),'confirmation inclusion differs')
            if family in accepted: records.extend(pair)
        paths=list(self.BASE.glob('game-*.json'))
        require(len(paths)==len(all_records) and {p.name for p in paths}=={f"game-{r['id']:03}.json" for r in all_records},
                'unaccounted confirmation games')
        verify_intervals(all_records)
        require(summary==self.summarize_confirmation(records,accepted,rejected),'confirmation statistics differ')
        import csv
        with (self.BASE/'games.csv').open() as stream: rows=list(csv.DictReader(stream))
        require(len(rows)==len(records) and sum(float(r['score_native']) for r in rows)/len(rows)==summary['score'],'confirmation CSV differs')
        print('verified E6 '+self.CFG['model']+' confirmation:',len(records),'valid games,',len(all_records),'raw games',flush=True)


if __name__=='__main__':
    config=CONFIG if len(sys.argv)<3 else ROOT/sys.argv[2]
    study=Confirmation(config); action=sys.argv[1]
    if action=='worker': study.worker()
    elif action=='run': study.run()
    elif action=='verify': study.verify()
    elif action=='pause': study.BASE.mkdir(parents=True,exist_ok=True); (study.BASE/'STOP').touch()
    elif action=='status':
        if (study.BASE/'status.json').exists():
            s=read(study.BASE/'status.json'); print(s['state'],s['progress'],'used',round(s['used']))
    else: raise SystemExit('run | verify | status | pause | worker')
