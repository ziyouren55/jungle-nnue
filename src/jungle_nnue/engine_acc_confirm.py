"""Independent fixed-size E2b/E2a confirmation; keep the 32-game pilot separate."""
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
from .engine_acc_trial import AccTrial
from .engine_root_trial import ROOT, TrialRunner, read, write, require
from .restart_matches import _family, make_openings

CONFIG = ROOT / 'configs/experiments/engine-search/e2b-confirm.json'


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


class Confirmation(AccTrial):
    def __init__(self, config=CONFIG):
        TrialRunner.__init__(self,config)
        self.ARMS=('full-native','acc-native')
        self.worker_module='jungle_nnue.engine_acc_confirm'
        self.SOURCE=ROOT/self.CFG['source']
        self.SOURCES=(*self.SOURCES,'src/jungle_nnue/engine/native_accumulator.py',
                      'src/jungle_nnue/engine_acc_trial.py','src/jungle_nnue/engine_acc_confirm.py')

    def prepare(self, lease):
        if (self.BASE/'protocol.json').exists(): return self.check_protocol()
        parent=read(self.SOURCE/'protocol.json')
        require(read(self.SOURCE/'status.json')['state']=='completed','parent screen incomplete')
        old_identity=digest((self.SOURCE/'protocol.json').read_bytes())
        old_summary=self.load_record(self.SOURCE/'summary.json',old_identity)
        require(old_summary['status']=='completed' and old_summary['screen']['valid_games']==32,'parent evidence incomplete')
        # The engines and inference/rule code remain exactly the frozen versions.
        pinned=[r for r in parent['code'] if r['path'].startswith('engine/native/') or
                r['path'].startswith('src/jungle_nnue/engine/') or r['path']=='src/jungle_nnue/captures.py']
        for ref in pinned:
            require(digest((ROOT/ref['path']).read_bytes())==ref['sha256'],'frozen engine source differs: '+ref['path'])
        refs=[self.bound(self.SOURCE/p) for p in ('protocol.json','summary.json','blocked.json','openings.json')]
        blocked=set(read(self.SOURCE/'blocked.json'))
        for path in sorted(self.SOURCE.glob('game-*.json')):
            item=self.load_record(path,old_identity); refs.append(self.bound(path))
            blocked.update(_family(Position.from_dict(s)) for s in replay(item['log'])[9:])
        for opening in read(self.SOURCE/'openings.json')['games']:
            blocked.update(_family(Position.from_dict(s)) for s in replay(opening['log'])[9:])
        if lease.pulse(stage='exclude_pilot',prior_games=34): raise InterruptedError('confirmation preparation cancelled')
        openings=make_openings(dict(opening_seed=self.CFG['opening_seed'],opening_count=self.CFG['families']+
                                   self.CFG['reserve_families'],opening_plies=16),blocked)
        write(self.BASE/'openings.json',openings); write(self.BASE/'blocked.json',sorted(blocked))
        topology={}
        for cpu in self.CFG['cores']+[self.CFG['host_cpu']]:
            folder=Path('/sys/devices/system/cpu')/f'cpu{cpu}/topology'
            topology[str(cpu)]=[(folder/'physical_package_id').read_text().strip(),(folder/'core_id').read_text().strip()]
        require(len({tuple(v) for v in topology.values()})==len(topology),'confirmation CPUs share a physical core')
        protocol=dict(version=self.CFG['version'],experiment_date=datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat(),
                      revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                      config=self.bound(self.CONFIG),code=[self.bound(ROOT/p) for p in self.SOURCES],
                      source=[*refs,*pinned,parent['library'],parent['baseline_library'],
                              self.bound(ROOT/'docs/experiments/engine-search-v1/e2b-confirm.md')],
                      models={'M1':parent['models']['M1']},unsafe_columns={'M1':parent['unsafe_columns']['M1']},
                      library=parent['library'],build=parent['build'],baseline_library=parent['baseline_library'],
                      baseline_build=parent['baseline_build'],openings=self.bound(self.BASE/'openings.json'),
                      blocked=self.bound(self.BASE/'blocked.json'),topology=topology,python=sys.version,
                      pilot_score=old_summary['screen']['score'],pilot_games=32,
                      primary_games=2*self.CFG['families'],selection='First eligible families in frozen order; no outcome-based stopping.')
        write(self.BASE/'protocol.json',protocol)
        return protocol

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
        reply=request([sys.executable,'-B','-m',self.worker_module,'worker'],dict(id=index,cpu=cpu,identity=identity),
                      identity,self.CFG['worker_timeout'],cancel)
        expected={self.ARMS[0]:self.expected_identity(protocol,'M1',False),self.ARMS[1]:self.expected_identity(protocol,'M1')}
        require(reply['item']['id']==index and reply['affinity']==[cpu] and reply['identities']==expected,
                'confirmation worker game, CPU or binary differs')
        return reply

    def summarize_confirmation(self, records, accepted, rejected):
        require(len(accepted)==self.CFG['families'] and len(records)==2*self.CFG['families'],'confirmation incomplete')
        result=self.summarize_games(records,accepted,rejected)
        result['assessment']=classify_ci(result['ci95'],self.CFG['noninferiority_margin'])
        result['scope']='Independent M1 350ms comparison with E2a; not E6 promotion or H0/external confirmation.'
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
        print('verified independent E2b confirmation:',len(records),'valid games,',len(all_records),'raw games',flush=True)


if __name__=='__main__':
    study=Confirmation(); action=sys.argv[1]
    if action=='worker': study.worker()
    elif action=='run': study.run()
    elif action=='verify': study.verify()
    elif action=='pause': study.BASE.mkdir(parents=True,exist_ok=True); (study.BASE/'STOP').touch()
    elif action=='status':
        if (study.BASE/'status.json').exists():
            s=read(study.BASE/'status.json'); print(s['state'],s['progress'],'used',round(s['used']))
    else: raise SystemExit('run | verify | status | pause | worker')
