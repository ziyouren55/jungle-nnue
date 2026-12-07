"""Exercise the combined collector against offline index and archive responses."""

from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from jungle_nnue.data import brainking_collector as collector


NEXT_INDEX = collector.BASE + '/en/Tournaments?bms=1&tri=22041'


def index_html(*links):
    anchors = ''.join(f'<a href="{link}">link</a>' for link in links)
    return ('<h1>(Jungle - show rules)</h1>' + anchors).encode()


def game_html(game_id):
    return f'<h1>Jungle (standard)</h1><p>Game ID: {game_id}</p><p>Game notation 1. a1-a2</p>'.encode()


class BrainKingCollectorTests(unittest.TestCase):
    def run_collect(self, root, responses, budget):
        requests = []

        def open_response(request, **kwargs):
            url = request.full_url
            requests.append(url)
            payload = responses[url]
            if isinstance(payload, HTTPError):
                raise payload
            response = BytesIO(payload)
            response.status = 200
            return response

        opener = Mock()
        opener.open.side_effect = open_response
        argv = ['collect_brainking.py', '--output', str(root), '--max-requests', str(budget), 'collect']
        stdout, stderr = StringIO(), StringIO()
        with patch.object(collector, 'build_opener', return_value=opener), patch.object(collector.sys, 'argv', argv):
            with patch.object(collector.time, 'sleep'), redirect_stdout(stdout), redirect_stderr(stderr):
                result = collector.main()
        summary = json.loads((root / 'summary.json').read_text(encoding='utf-8'))
        return result, requests, summary, stderr.getvalue()

    def test_collect_interleaves_and_resumes_without_downloading_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            game1 = collector.ARCHIVE + '1'
            game2 = collector.ARCHIVE + '2'
            game3 = collector.ARCHIVE + '3'
            responses = {
                collector.SEED: index_html(game1, game2, NEXT_INDEX),
                NEXT_INDEX: index_html(game1, game3),
                game1: game_html(1),
                game2: game_html(2),
                game3: game_html(3),
            }

            result, requests, summary, _ = self.run_collect(root, responses, budget=2)
            self.assertEqual(result, 0)
            self.assertEqual(requests, [collector.SEED, game1])
            self.assertEqual(summary['games'], {'done': 1, 'pending': 1})
            self.assertEqual(summary['indexes'], {'done': 1, 'pending': 1})

            result, requests, summary, _ = self.run_collect(root, responses, budget=2000)
            self.assertEqual(result, 0)
            self.assertEqual(requests, [game2, NEXT_INDEX, game3])
            self.assertEqual(summary['games'], {'done': 3})
            self.assertEqual(summary['indexes'], {'done': 2})

    def test_collect_stops_on_rate_limit_and_keeps_remaining_work_queued(self):
        with tempfile.TemporaryDirectory() as directory:
            game1 = collector.ARCHIVE + '1'
            responses = {
                collector.SEED: index_html(game1, NEXT_INDEX),
                game1: HTTPError(game1, 429, 'Too Many Requests', {'Retry-After': '120'}, None),
            }
            result, requests, summary, stderr = self.run_collect(Path(directory), responses, budget=4)
            self.assertEqual(result, 2)
            self.assertEqual(requests, [collector.SEED, game1])
            self.assertEqual(summary['games'], {'pending': 1})
            self.assertEqual(summary['indexes'], {'done': 1, 'pending': 1})
            self.assertIn('HTTP 429; stop immediately', stderr)
