import copy,json,os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock,patch
import unittest
from jungle_nnue import c15_collect as batch
from jungle_nnue.c15_metrics import assignment,family,summarize,select_families
from jungle_nnue.engine.rules import initial_position,Position
from jungle_nnue.engine.game import Game,position_hash
from jungle_nnue.engine.profiles import digest,SearchProfile,HASH
from jungle_nnue.engine_modes import frozen_runner
from jungle_nnue.engine.benchmark import signature
from jungle_nnue.engine.verification import replay
class C15Tests(unittest.TestCase):
    def test_five_conditions_color_pairing_and_whole_family_exclusion(self):
        cfg=copy.deepcopy(batch.CFG);cfg['families']=2;rows=[]
        for index in range(30):
            k,c,side=assignment(index,cfg)
            self.assertEqual((k,c),assignment(index^1,cfg)[:2]);self.assertEqual(side,-assignment(index^1,cfg)[2])
            rows.append(dict(id=index,family=k,condition=c['id'],side=side,overlap=index==0,outcome=1 if c['id']=='8192-8192' else 0,reason='max_no_capture',elapsed=1.,counts=dict(turns=1,repeat=0,cycle4=0,depth=3),roots=[str(k)],state_keys=[str(k)],anchor=dict(state_sha256=str(k))))
        r=summarize(rows,cfg);self.assertEqual(r['accepted_families'],[1,2]);self.assertEqual(r['excluded_families'],[0]);self.assertEqual(r['valid_games'],20)
        self.assertEqual(r['results']['8192-8192']['wdl'],[4,0,0]);self.assertEqual(r['comparisons']['8192-8192/3072-3072']['score_delta'],.5)
        with self.assertRaises(ValueError):select_families(rows[:-1],cfg)
    def test_complete_state_is_distinct_from_board_family(self):
        p=initial_position();q=Position(p.board,p.side,2,2,p.rules)
        self.assertEqual(family(p),family(q));self.assertNotEqual(position_hash(p),position_hash(q))
    def test_resume_reuses_only_bound_complete_records(self):
        with TemporaryDirectory() as folder,patch.object(batch,'BASE',Path(folder)),patch.object(batch,'PROTO',{'test':'identity'}):
            for i in (0,7):
                k,c,s=assignment(i,batch.CFG);d=dict(id=i,run=digest(batch.PROTO),complete=True,family=k,condition=c['id'],producer_side=s)
                batch._write(batch.game_path(i),dict(data=d,sha256=digest(d)))
            before=batch.game_path(0).read_bytes();batch._write(Path(folder)/'paused-game-0003-attempt-1.json',dict(complete=False))
            self.assertEqual(batch.missing(0,1),[1,2,3,4,5,6,8,9]);self.assertEqual(before,batch.game_path(0).read_bytes())
            packet=json.loads(batch.game_path(7).read_text());packet['data']['condition']='768-768';packet['sha256']=digest(packet['data']);batch._write(batch.game_path(7),packet)
            with self.assertRaises(ValueError):batch.missing(0,1)
    def test_pause_preserves_partial_log_without_search_or_complete_record(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);book=root/'book.json';batch._write(book,dict(games=[dict(log=Game(initial_position()).to_dict())]));proto=dict(book=dict(path='book.json',sha256=batch.assets.digest(book.read_bytes())))
            (root/'STOP').touch();runner=Mock()
            with patch.object(batch,'ROOT',root),patch.object(batch,'BASE',root),patch.object(batch,'PROTO',proto),patch.dict(batch.RUNNERS,{('M1',768):runner}):
                self.assertIsNone(batch.play_task((0,1)));self.assertFalse(batch.game_path(0).exists());runner.decide.assert_not_called()
                p=json.loads((root/'paused-game-0000-attempt-1.json').read_text());self.assertFalse(p['complete']);self.assertEqual(p['turns'],[])
    @unittest.skipUnless(os.getenv('CHECK_C15')=='1','requires installed frozen models and C14 reference')
    def test_collect_frontend_reproduces_saved_c14_both_actor_roots(self):
        root=Path(__file__).resolve().parents[1];d=json.loads((root/'artifacts/runs/rl-c14/budget-v1/game-000.json').read_text())['data'];states=replay(d['log'])
        for j in (0,1):
            t=d['turns'][j];name=t['actor'];nodes=768 if name=='M1' else 3072
            with frozen_runner(root,SearchProfile('collect',HASH,nodes=nodes),name) as (_,choose):
                result=choose(Position.from_dict(states[16+j]))['main']['result'];self.assertEqual(signature(result),signature(t['result']))
