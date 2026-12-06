"""Audit risks: source labels, tactical coverage, filtering and preview caps."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from jungle_nnue.data.brainking_audit import (
    POLICY, analyze_game, choose_preview, load_baseline, source_metadata, source_square,
)


# Constructed legal line: clear c7 before the invader arrives; neither side captures.
DEN17 = ['a1a2', 'f8f9', 'b2b1', 'g9g8', 'a2b2', 'g8f8', 'b2b3', 'f8f7',
         'b3b7', 'c7c8', 'b7c7', 'f7f8', 'c7d7', 'f8f7', 'd7d8', 'f7f8', 'd8d9']


def page(reason):
    return ('''<table><tr><td><a href="Profile?u=10">玩家 A</a></td></tr>
    <tr><td>(<b>white</b>, 1878)</td></tr></table>
    Last move: 27. September 2004, 16:02:08
    <table><tr><td><a href="/en/Profile?u=20">B</a></td></tr>
    <tr><td>(<b>black</b>, unrated)</td></tr></table>
    Last move: 1. January 2005, 16:02:08
    <div id="game-info-section"><b>Game ID:</b> 123<br>
    <span class="hilite">''' + reason + '''</span></div>
    <span class="hilite">Elsewhere resigned the game.</span>''').encode()


class BrainKingAuditTests(unittest.TestCase):
    def test_result_scope_and_missing_bkr_do_not_invent_labels(self):
        result = source_metadata(page('玩家 A entered opponents lair.</span><span class="hilite">玩家 A is the winner.'))
        self.assertEqual(result['termination'], 'den_entry')
        self.assertEqual(result['source_winner_color'], 'white')
        self.assertEqual(result['players']['white']['displayed_bkr'], 1878)
        self.assertIsNone(result['players']['black']['displayed_bkr'])
        self.assertEqual(result['last_move_year'], 2005)
        for reason, expected in [('Players agreed to a draw.', 'agreed_draw'),
                                 ('The game was finished as a draw.', 'finished_draw'),
                                 ('B lost all pieces.', 'all_pieces_lost')]:
            result = source_metadata(page(reason))
            self.assertEqual(result['termination'], expected)
            self.assertIsNone(result['source_winner_color'])
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            source_metadata(page('B resigned the game. Players agreed to a draw.'))
        # The source sometimes leaves ampersands unescaped. Flush the HTML parser
        # after the fragment, or this player's entire short name disappears.
        raw = page('玩家 A is the winner.').replace('玩家 A'.encode(), b'B&G')
        result = source_metadata(raw)
        self.assertEqual(result['players']['white']['name'], 'B&G')
        self.assertEqual(result['source_winner_color'], 'white')

    def test_quick_den_with_no_captures_is_preserved_when_it_has_candidates(self):
        self.assertEqual(source_square('a1'), 56)
        self.assertEqual(source_square('g9'), 6)
        short, _, rows = analyze_game({'source_game_id': '1', 'moves': DEN17})
        self.assertEqual(short['tier'], 'no_post16_states')
        self.assertEqual(rows, [])
        self.assertEqual(short['target_outcome'], {'winner': 1, 'reason': 'den'})
        padded, game, rows = analyze_game({'source_game_id': '2', 'moves':
                                         ['g3g4', 'g9g8', 'g4g3', 'g8g9'] + DEN17})
        self.assertEqual(padded['tier'], 'priority')
        self.assertEqual(padded['captures'], 0)
        self.assertIn('den_opportunity', padded['priority_signals'])
        self.assertEqual([r['ply'] for r in rows], [17, 18, 19, 20])
        self.assertEqual(game.position.ply, 21)
        self.assertTrue(next(r for r in rows if r['ply'] == 19)['opponent_den_if_to_move'])
        self.assertTrue(next(r for r in rows if r['ply'] == 20)['den_now'])

    def test_repeated_board_keeps_real_counters_in_audit(self):
        moves = ['g3g4', 'g9g8', 'g4g3', 'g8g9'] * 8
        metrics, game, rows = analyze_game({'source_game_id': '1', 'moves': moves})
        self.assertEqual(metrics['tier'], 'quiet_reserve')
        self.assertEqual(metrics['post16_nonterminal_states'], 16)
        self.assertEqual(metrics['repeated_board_side_rows'], 12)
        self.assertEqual(len({r['position_sha256'] for r in rows}), 16)
        self.assertEqual(game.position.no_capture, 32)

    def test_preview_is_order_independent_spaced_and_bounded(self):
        rows = []
        for gid in ('1', '2', '3'):
            for index in range(40):
                rows.append({'source_game_id': gid, 'ply': 17 + index, 'no_capture': index,
                             'board_family': f'{gid}-{index}', 'stratum': ('den', 'capture', 'endgame', 'quiet')[index % 4],
                             'repeated_board_side_in_game': False})
        # A duplicate family in the same counter buckets must not consume two slots.
        rows[40]['board_family'] = rows[0]['board_family']
        tiers = {'1': 'priority', '2': 'regular', '3': 'quarantine'}
        selected = choose_preview(rows, tiers, target=12)
        self.assertEqual(selected, choose_preview(list(reversed(rows)), tiers, target=12))
        self.assertEqual(len(selected), 12)
        self.assertEqual(Counter(r['source_game_id'] for r in selected), {'1': 6, '2': 6})
        for gid in ('1', '2'):
            plies = [r['ply'] for r in selected if r['source_game_id'] == gid]
            self.assertTrue(all(b - a >= 3 for a, b in zip(plies, plies[1:])))
            self.assertLessEqual(sum(r['stratum'] == 'den' and r['source_game_id'] == gid for r in selected), 2)
        keys = {(r['board_family'], r['ply'] // 50, r['no_capture'] // 20) for r in selected}
        self.assertEqual(len(keys), len(selected))

    def test_baseline_changes_are_rejected_before_source_checks_are_reused(self):
        import hashlib
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'candidate_games.jsonl').write_text('{}\n')
            details = [{'source_game_id': '1'}]
            (root / 'details.jsonl').write_text(json.dumps(details[0]) + '\n')
            sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
            evidence = {'candidate_sha256': sha(root / 'candidate_games.jsonl'),
                        'inspection_output': 'details.jsonl',
                        'inspection_output_sha256': sha(root / 'details.jsonl'),
                        'replay_code_sha256': {}, 'rows': 1}
            (root / 'baseline.json').write_text(json.dumps(evidence))
            self.assertEqual(load_baseline(root, root, root / 'baseline.json')[1], {'1': details[0]})
            (root / 'candidate_games.jsonl').write_text('{"changed":true}\n')
            with self.assertRaisesRegex(ValueError, 'candidate snapshot differs'):
                load_baseline(root, root, root / 'baseline.json')

    def test_rare_stratum_is_reserved_and_frequent_opponents_are_capped(self):
        from unittest.mock import patch
        rows = [{'source_game_id': str(gid), 'ply': ply, 'no_capture': 0,
                 'board_family': f'{gid}-{ply}', 'stratum': stratum,
                 'repeated_board_side_in_game': False}
                for gid in range(1, 8) for ply, stratum in ((17, 'endgame'), (18, 'capture'), (25, 'capture'), (30, 'quiet'))]
        tiers = {str(g): 'priority' for g in range(1, 8)}
        people = {str(g): ('A', 'B') if g <= 3 else ('A', str(g)) for g in range(1, 8)}
        with patch.dict(POLICY, preview_player_pair_row_cap=2, preview_player_row_cap=5):
            selected = choose_preview(rows, tiers, target=10, participants=people)
        self.assertEqual(len(selected), 5)  # Every row involves A; no silent cap relaxation.
        self.assertLessEqual(sum(int(r['source_game_id']) <= 3 for r in selected), 2)
        self.assertTrue(any(r['stratum'] == 'endgame' for r in selected))
        self.assertTrue(all(r['ply'] != 18 for r in selected if any(
            e['source_game_id'] == r['source_game_id'] and e['ply'] == 17 for e in selected)))


if __name__ == '__main__':
    unittest.main()
