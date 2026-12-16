"""Whole-family exclusions, paired external statistics and raw Misty audit."""
from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch,Mock
import unittest
from jungle_nnue.engine_simd_external import External,ARMS,TIERS,HANDSHAKE,condition,include_groups,parse_message,paired_statistics
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import initial_position,Position,Move
from jungle_nnue.engine.native_misty import fen,parse_reply
from jungle_nnue.engine.native_terra import digest
from jungle_nnue.engine_root_trial import write


def record(index,score=.5):
    c=condition(index)
    return dict(id=index,opening_family=c['family'],arm=c['arm'],tier=c['tier'],student_side=c['student_side'],
                score_student=score,overlap=False,log=dict(result=dict(reason='den')))

class ExternalTests(unittest.TestCase):
    def test_condition_ids_strict_message_and_whole_family_collision(self):
        self.assertEqual({(condition(i)['arm'],condition(i)['tier'],condition(i)['student_side']) for i in range(8)},
                         {(a,t,s) for a in ARMS for t in TIERS for s in (1,-1)})
        msg=dict(id=511,cpu=2,identity='frozen');self.assertEqual(parse_message(msg,[0,2],64,'frozen'),msg)
        for change in ({'id':512},{'id':True},{'cpu':True},{'identity':'other'}):
            with self.assertRaises(ValueError):parse_message({**msg,**change},[0,2],64,'frozen')
        data={i:record(i,1.) for i in range(24)};data[3]['overlap']=True
        self.assertEqual(include_groups(data,[0,1],[],[],2),([1],[0]))
        self.assertEqual(include_groups(data,[2],[1],[0],2),([1,2],[0]))
        for r in data.values():r['score_student']=0.
        self.assertEqual(include_groups(data,[0,1],[],[],2),([1],[0]))
        data[2]['id']=1
        with self.assertRaises(ValueError):include_groups(data,[0],[],[],2)

    def test_synchronous_family_difference_uses_paired_not_independent_bootstrap(self):
        rows=[record(i,float((i//8)%2)) for i in range(32)]
        s=paired_statistics(rows,[0,1,2,3],[],74003)
        for tier in TIERS:
            self.assertEqual(s['tiers'][tier]['difference_ci95'],[0.,0.])
            self.assertEqual(s['tiers'][tier]['new_minus_old'],0.)
        self.assertTrue(s['D4_protection_pass']);self.assertIsNone(s['tiers']['Misty-T100']['protection_pass'])
        rows=[record(i,1. if condition(i)['arm']==ARMS[1] else 0.) for i in range(16)]
        s=paired_statistics(rows,[0,1],[],74003)
        self.assertEqual(s['tiers']['Misty-D4']['difference_ci95'],[1.,1.])
        rows[0]['arm']=ARMS[1]
        with self.assertRaises(ValueError):paired_statistics(rows,[0,1],[],74003)

    def test_actual_log_misty_raw_response_and_stderr_hash_tamper(self):
        with TemporaryDirectory() as folder:
            runner=External();runner.BASE=Path(folder)
            protocol=dict(models={'M1':dict(source=dict(sha256='source'),artifact=dict(sha256='artifact'))},
                          unsafe_columns={'M1':[]},library=dict(sha256='new'),baseline_library=dict(sha256='old'),
                          simd=dict(backend='avx2'),tiers={'Misty-D4':dict(depth=4,movetime=0,nodes=200000)})
            p=Position(initial_position().board,1,399,199);opening=Game(p).to_dict();game=Game(p);game.push(Move(42,35))
            write(runner.BASE/'openings.json',dict(games=[dict(seed=99,log=opening)]));write(runner.BASE/'blocked.json',[])
            lines=['info depth 4 nodes 100 time 1 score cp 0 pv a7a6','bestmove a7a6'];limits=protocol['tiers']['Misty-D4']
            reply={**parse_reply(lines,p,limits), 'request_fen':fen(p),'request_go':'go depth 4 movetime 0 nodes 200000 noise 0 seed 1729',
                   'reps_supplied':False,'response_lines':lines,'seconds':.01}
            # index1: scalar student is white; only the black Misty move is searched before the 400-ply draw.
            stderr=Path(folder)/'stderr';stderr.write_bytes(b'')
            with patch('jungle_nnue.engine_simd_external.ROOT',Path(folder)):
                item=dict(id=1,opening_family=0,opening_seed=99,arm=ARMS[0],tier='Misty-D4',student_side=-1,log=game.to_dict(),
                    turns=[dict(actor='misty',tier='Misty-D4',result=reply)],handshake=[*HANDSHAKE,'uciok'],
                    misty_stderr=dict(path='stderr',sha256=digest(b'')),native_identity=runner.expected_identity(protocol,'M1',False),score_student=.5)
                self.assertFalse(runner.validate_game(item,protocol,None))
                for mutate in (lambda r:r['turns'][0]['result'].update(request_go='go depth 1'),
                               lambda r:r['turns'][0]['result'].update(nodes=101),
                               lambda r:r.update(score_student=1.),lambda r:r.update(handshake=['uciok'])):
                    bad=deepcopy(item);mutate(bad)
                    with self.assertRaises(ValueError):runner.validate_game(bad,protocol,None)
                stderr.write_bytes(b'tampered')
                with self.assertRaises(ValueError):runner.validate_game(item,protocol,None)

    def test_worker_fault_is_archived_without_game_score(self):
        with TemporaryDirectory() as folder:
            runner=External();runner.BASE=Path(folder)
            with patch('jungle_nnue.engine_simd_external.request',side_effect=TimeoutError('hard timeout')):
                with self.assertRaises(TimeoutError):runner.invoke_game(3,2,'protocol',{},lambda:False)
            import json
            failures=list(runner.BASE.glob('failure-request-*.json'))
            self.assertEqual(len(failures),1)
            saved=json.loads(failures[0].read_text())
            self.assertEqual((saved['id'],saved['cpu'],saved['protocol_sha256']),(3,2,'protocol'))
            self.assertNotIn('score_student',saved)
            self.assertFalse(list(runner.BASE.glob('game-*.json')))

    def test_verify_envelope_and_aggregate_rejection(self):
        with TemporaryDirectory() as folder:
            runner=External();runner.BASE=Path(folder);runner.CFG={**runner.CFG,'families':1,'cores':[0]}
            write(runner.BASE/'protocol.json',{});identity=digest((runner.BASE/'protocol.json').read_bytes())
            rows=[]
            for i in range(8):
                r=record(i);r.update(affinity=[0],lane=dict(cpu=0,started=2*i+1,finished=2*i+2))
                # Minimal full log fields needed for CSV; replay is covered separately above.
                r['log']['result']['winner']=0;r['log']['moves']=[];r['opening_seed']=99
                runner.save_record(runner.BASE/f'game-{i:03}.json',r,identity);rows.append(r)
            summary=paired_statistics(rows,[0],[],runner.CFG['statistics_seed']);summary.update(status='completed',raw_games=8,
                        technical_failures=0,scope='M1 external protection only; no main-match pooling')
            runner.save_record(runner.BASE/'summary.json',summary,identity);runner.export_games(rows)
            runner.check_protocol=Mock(return_value={});runner.load=Mock(return_value=({}, {}, {'M1':None},0));runner.validate_game=Mock(return_value=False)
            runner.verify()
            (runner.BASE/'games.csv').write_text((runner.BASE/'games.csv').read_text().replace(',0.5,',',1.0,',1))
            with self.assertRaises(ValueError):runner.verify()
