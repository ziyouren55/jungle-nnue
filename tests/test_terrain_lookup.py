import unittest
import random
from jungle_nnue.engine.context import observation
from jungle_nnue.engine.rules import Position, initial_position, legal_moves, play
from jungle_nnue.pikafish_transfer.relations_v3 import extract
from jungle_nnue.pikafish_transfer.terrain_lookup import extract_terrain

SPEC = dict(mode='terrain', mirror=True, hidden=512)


class LookupTests(unittest.TestCase):
    def compare(self, position):
        record = observation(position, check_terminal=False)
        for mirror in (True,False):
            spec = dict(SPEC,mirror=mirror)
            self.assertEqual(extract(record,spec),extract_terrain(record,spec))

    def test_water_and_traps(self):
        for victim in (2, -2, 8, -8):
            for blocker in (0,1,-1):
                for side in (-1,1):
                    board = [0]*63
                    board[21],board[24],board[22]=7,victim,blocker
                    board[52],board[51]=-6,3
                    self.compare(Position(tuple(board),side))

    def test_trajectories(self):
        rng=random.Random(73501)
        for _ in range(8):
            p=initial_position()
            for _ in range(96):
                self.compare(p)
                moves=legal_moves(p)
                if not moves:
                    break
                p=play(p,rng.choice(moves))

    def test_wrong_spec_and_state(self):
        r=observation(initial_position())
        with self.assertRaises(ValueError):
            extract_terrain(r,dict(SPEC,mode='full'))
        r['board'][22]=4
        with self.assertRaises(ValueError):
            extract_terrain(r,SPEC)
