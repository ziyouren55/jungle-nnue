import copy
import random
import unittest
from jungle_nnue.engine.benchmark import audit, decide, inspect_state, paths, verify_game
from jungle_nnue.engine.evaluation import handcrafted
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import Position, Move, initial_position, adjudicate
from jungle_nnue.engine.native_misty import parse_reply


class EngineBenchmarkTests(unittest.TestCase):
    def test_dual_verdict_and_undo(self):
        rng = random.Random(73501)
        for _ in range(4):
            g = Game(initial_position())
            for _ in range(64):
                moves = inspect_state(g.position)
                if not moves:
                    break
                g.push(Move(*rng.choice(moves)))
            while g.moves:
                before = g.positions[-2]
                g.pop()
                self.assertEqual(g.position,before)
            self.assertEqual(g.position,initial_position())
        self.assertGreater(paths(Game(initial_position()),2),100)

    def test_den_beats_both_limits_and_corrupt_records_fail(self):
        for side in (1,-1):
            b = [0]*63
            source,target = (10,3) if side==1 else (52,59)
            b[source]=side
            b[20]=-side*8
            p=Position(tuple(b),side,399,199)
            g=Game(p)
            opening=g.to_dict()
            limits=dict(max_depth=2)
            d=decide(p,handcrafted,limits)
            d['actor']='reference' if side==1 else 'candidate'
            self.assertEqual(d['result']['move'],[source,target])
            g.push(Move(source,target))
            self.assertEqual(adjudicate(g.position).reason,'den')
            sides=['reference','candidate']
            data=dict(sides=sides,turns=[d],log=g.to_dict())
            def check(item):
                return verify_game(item,opening,sides,limits,handcrafted)
            self.assertEqual(check(data),int(side==-1))
            for mutation in ('counter','hash','winner','score','pv','partial','actor','timeout'):
                bad=copy.deepcopy(data)
                log=bad['log']
                turn=bad['turns'][0]
                r=turn['result']
                if mutation=='counter': log['final']['no_capture']-=1
                if mutation=='hash': log['moves'][0]['position_sha256']='0'*64
                if mutation=='winner': log['result']['winner']*=-1
                if mutation=='score': r['value']+=1
                if mutation=='pv': r['iterations'][0]['pv']=[]
                if mutation=='partial': r['completed_depth']=0
                if mutation=='actor': turn['actor']='other'
                if mutation=='timeout': r['stop_reason']='time_budget'
                with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                    check(bad)

    def test_limits_and_native_failures(self):
        p=initial_position()
        first=decide(p,handcrafted,dict(max_depth=1))['result']
        limits=dict(max_nodes=first['nodes'])
        exact=decide(p,handcrafted,limits)
        self.assertEqual(audit(p.to_dict(),exact,limits,handcrafted)['completed_depth'],1)
        for stop,cap in [(None,1),(lambda:True,500)]:
            limits=dict(max_nodes=cap)
            with self.assertRaises(ValueError):
                audit(p.to_dict(),decide(p,handcrafted,limits,stop),limits,handcrafted)
        with self.assertRaises(ValueError):
            parse_reply(['bestmove a1a1'],p,dict(depth=4,nodes=200000,movetime=0))
