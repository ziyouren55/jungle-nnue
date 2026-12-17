"""V2-1 opt-in and legacy isolation with installed frozen assets."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from http.server import ThreadingHTTPServer
import unittest
from unittest.mock import patch
from urllib.request import urlopen, Request

from jungle_nnue import playground_simd as simd
from jungle_nnue.engine.profiles import SearchProfile, SIMD, VECTOR, VECTOR_SHA
from jungle_nnue.engine.rules import initial_position
from jungle_nnue.engine.context import observation
from jungle_nnue.engine.profiles import digest
from jungle_nnue.engine_modes import frozen_runner
from jungle_nnue.playground import Playground, handler_for
from jungle_nnue.playground_opponents import MIXED_TERRA_H512, M1_TERRA


@unittest.skipUnless(os.getenv('CHECK_V21') == '1', 'requires frozen V2-1 and AVX2')
class VectorIntegration(unittest.TestCase):
    root = Path(__file__).resolve().parents[1]

    def test_http_interleaved(self):
        with TemporaryDirectory() as archive:
            service = Playground(self.root, archive=Path(archive))
            handler = handler_for(service, self.root/'web/playground/index.html')
            with ThreadingHTTPServer(('127.0.0.1', 0), handler) as http:
                thread = Thread(target=http.serve_forever, daemon=True)
                thread.start()
                try:
                    def api(path, **data):
                        body = json.dumps(data).encode() if data else None
                        req = Request(f'http://127.0.0.1:{http.server_port}/api/'+path,
                                      data=body, headers={'Content-Type':'application/json'})
                        with urlopen(req, timeout=10) as response:
                            return json.load(response)
                    self.assertIn(VECTOR, [b['id'] for b in api('options')['search_backends']])
                    for model, backend in ((MIXED_TERRA_H512,VECTOR), (M1_TERRA,VECTOR),
                                           (MIXED_TERRA_H512,SIMD), (MIXED_TERRA_H512,VECTOR)):
                        state = api('new', model=model, search_mode='time', human_side=1,
                                    think_time_ms=100, search_backend=backend)
                        self.assertEqual(api('state?id='+state['id']), state)
                        protocol = simd.frozen_binding(self.root, backend, 'M1' if model==M1_TERRA else 'H0')
                        ref = protocol['models']['M1' if model==M1_TERRA else 'H0']['source']
                        portable = simd.portable_model(str(self.root.resolve()), ref['path'], ref['sha256'])
                        expected = portable.predict(observation(initial_position()))
                        for actual, probability in zip(state['human_wld'], expected, strict=True):
                            self.assertAlmostEqual(actual, probability, places=12)
                        sid = state['id']
                        api('move', id=sid, revision=0, move=state['legal_moves'][0])
                        result = api('ai', id=sid, revision=1)
                        identity = result['last_search']['native_identity']
                        self.assertEqual(identity, state['native_identity'])
                        self.assertEqual(identity['library_sha256']==VECTOR_SHA, backend==VECTOR)
                        self.assertEqual(identity['source_sha256']==simd.H0_SHA256, model==MIXED_TERRA_H512)
                        self.assertEqual(api('export?id='+sid)['search_profile']['backend'],backend)
                        self.assertEqual(api('undo',id=sid,revision=2)['position'],state['position'])
                    self.assertEqual(len(simd._POOL), 3)
                finally:
                    http.shutdown()
                    thread.join()
                    simd.close_workers()

    def test_fail_closed(self):
        with patch.object(simd,'VECTOR_PATH',simd.PROTOCOL_PATH):
            with self.assertRaises(ValueError):
                simd.validate_backend(self.root, VECTOR)
            simd.validate_backend(self.root, SIMD)
        for backend in ('python',SIMD):
            with self.assertRaises(ValueError):
                Playground(self.root).new(dict(model=M1_TERRA,search_mode='time',
                                                think_time_ms=100,search_backend=backend))

    def test_both_modes_both_models(self):
        p = initial_position()
        for name in ('H0','M1'):
            for nodes in (768,3072,8192):
                with frozen_runner(self.root,SearchProfile('eval', SIMD, nodes=nodes),name) as (_,old):
                    baseline = old(p)['main']['result']
                for purpose in ('collect','eval'):
                    profile = SearchProfile(purpose, VECTOR, nodes=nodes)
                    with frozen_runner(self.root,profile,name) as (runner,decide):
                        self.assertEqual(runner.identity['library_sha256'], VECTOR_SHA)
                        result = decide(p)['main']['result']
                        for k in ('move','value','pv','completed_depth','nodes','evaluations','stop_reason'):
                            self.assertEqual(result[k],baseline[k])

    def test_backend_identity_and_failed_ai_preserve_session(self):
        with TemporaryDirectory() as archive:
            service = Playground(self.root, archive=Path(archive))
            state = service.new(dict(model=M1_TERRA, search_mode='time', human_side=-1,
                                     think_time_ms=100, search_backend=VECTOR))
            protocol = simd.frozen_binding(self.root, SIMD, 'M1')
            old_identity = simd.expected_identity(protocol, 'avx2', 'M1')
            with self.assertRaisesRegex(ValueError, '身份'):
                simd.choose(self.root, initial_position(), 100, old_identity, backend=VECTOR, name='M1')
            before = service.export(state['id'])
            with patch.object(simd, 'VECTOR_SHA', 'wrong'):
                with self.assertRaises(ValueError):
                    service.ai(dict(id=state['id'],revision=0))
                with self.assertRaises(ValueError):
                    service.new(dict(model=M1_TERRA, search_mode='time', think_time_ms=100, search_backend=VECTOR))
            self.assertEqual(digest(service.export(state['id'])), digest(before))
            self.assertEqual(len(service.sessions), 1)
