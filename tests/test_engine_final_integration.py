"""Explicit final backends, exact legacy isolation and HTTP mutation boundaries."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from http.server import ThreadingHTTPServer
from urllib.request import Request,urlopen
from unittest.mock import patch
import unittest
from jungle_nnue import playground_simd as assets
from jungle_nnue.engine.profiles import SearchProfile,HASH,HASH_SHA,WINDOW,WINDOW_SHA,VECTOR
from jungle_nnue.engine_modes import frozen_runner
from jungle_nnue.engine.rules import initial_position
from jungle_nnue.playground import Playground,handler_for
from jungle_nnue.playground_opponents import MIXED_TERRA_H512,M1_TERRA
class FinalIntegration(unittest.TestCase):
    root=Path(__file__).resolve().parents[1]
    @classmethod
    def setUpClass(cls):
        if not all((cls.root/path).exists() for path in (assets.PROTOCOL_PATH,assets.HASH_PATH,assets.WINDOW_PATH)):
            raise unittest.SkipTest('final frozen engines are not installed')
    def tearDown(self):assets.close_workers()
    def test_exact_hash_and_window_audit(self):
        for name in ('H0','M1'):
            for nodes in (768,8192):
                with frozen_runner(self.root,SearchProfile('eval',VECTOR,nodes=nodes),name) as (_,old):a=old(initial_position())['main']['result']
                with frozen_runner(self.root,SearchProfile('eval',HASH,nodes=nodes),name) as (runner,new):
                    b=new(initial_position())['main']['result'];self.assertEqual(runner.identity['library_sha256'],HASH_SHA)
                for key in ('value','pv','move','nodes','evaluations','completed_depth','stop_reason'):self.assertEqual(a[key],b[key])
        with frozen_runner(self.root,SearchProfile('eval',WINDOW,time_ms=100),'M1') as (runner,choose):
            r=choose(initial_position())['main']['result'];self.assertEqual(runner.identity['library_sha256'],WINDOW_SHA);self.assertGreater(r['completed_depth'],0)
    def test_asset_and_profile_rejection(self):
        for backend,path in ((HASH,'HASH_PATH'),(WINDOW,'WINDOW_PATH')):
            with patch.object(assets,path,assets.PROTOCOL_PATH):
                with self.assertRaises(ValueError):assets.validate_backend(self.root,backend,'M1')
            identity=assets.validate_backend(self.root,VECTOR,'M1')
            with self.assertRaises(ValueError):assets.choose(self.root,initial_position(),100,identity,backend=backend,name='M1')
    @unittest.skipUnless(os.getenv('CHECK_ENGINE_HTTP')=='1','requires explicit localhost socket integration')
    def test_http_interleaved_and_failure_preserves_state(self):
        with TemporaryDirectory() as archive:
            service=Playground(self.root,archive=Path(archive));handler=handler_for(service,self.root/'web/playground/index.html')
            with ThreadingHTTPServer(('127.0.0.1',0),handler) as http:
                thread=Thread(target=http.serve_forever,daemon=True);thread.start()
                try:
                    def api(path,**data):
                        req=Request(f'http://127.0.0.1:{http.server_port}/api/'+path,data=json.dumps(data).encode() if data else None,headers={'Content-Type':'application/json'})
                        with urlopen(req,timeout=10) as response:return json.load(response)
                    backends=[b['id'] for b in api('options')['search_backends']];self.assertIn(HASH,backends);self.assertIn(WINDOW,backends)
                    for model,backend in ((MIXED_TERRA_H512,HASH),(M1_TERRA,WINDOW),(M1_TERRA,HASH),(M1_TERRA,VECTOR)):
                        state=api('new',model=model,human_side=1,search_mode='time',think_time_ms=100,search_backend=backend);sid=state['id']
                        api('move',id=sid,revision=0,move=state['legal_moves'][0]);r=api('ai',id=sid,revision=1)
                        self.assertEqual(r['last_search']['native_identity'],state['native_identity']);self.assertEqual(api('export?id='+sid)['search_profile']['backend'],backend)
                    state=service.new(dict(model=M1_TERRA,human_side=-1,search_mode='time',think_time_ms=100,search_backend=WINDOW));before=service.export(state['id'])
                    with patch.object(assets,'WINDOW_PATH',assets.PROTOCOL_PATH):
                        with self.assertRaises(ValueError):service.ai(dict(id=state['id'],revision=0))
                    self.assertEqual(before,service.export(state['id']))
                finally:http.shutdown();thread.join()
