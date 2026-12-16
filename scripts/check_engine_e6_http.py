"""Short real loopback HTTP acceptance of the explicit H0 SIMD session."""
import json
from pathlib import Path
import subprocess
import threading
import time
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request,urlopen
from jungle_nnue.playground import Playground,handler_for
from jungle_nnue.playground_simd import BACKEND
from jungle_nnue.engine.native_terra import digest
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/runs/engine-search/e6-http-v1'
def main():
    if BASE.exists():raise ValueError('HTTP acceptance already exists')
    BASE.mkdir(parents=True);service=Playground(ROOT,archive=BASE/'sessions')
    server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(service,ROOT/'web/playground/index.html'))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    url='http://127.0.0.1:'+str(server.server_port);checks=[];responses=[]
    def call(path,payload=None,expected=200,origin=None):
        headers={} if payload is None else {'Content-Type':'application/json'}
        if origin:headers['Origin']=origin
        req=Request(url+path,data=None if payload is None else json.dumps(payload).encode(),headers=headers)
        try:
            with urlopen(req,timeout=10) as reply:code=reply.status;body=reply.read().decode();kind=reply.headers.get_content_type()
        except HTTPError as reply:code=reply.code;body=reply.read().decode();kind=reply.headers.get_content_type()
        assert code==expected,(path,code,body)
        value=json.loads(body) if kind=='application/json' else body
        responses.append(dict(path=path,code=code,body=value));return value
    try:
        options=call('/api/options');assert BACKEND in [b['id'] for b in options['search_backends']];checks.append('explicit backend option')
        call('/api/new',dict(model='P-H128-R10-seed1729',search_mode='time',think_time_ms=100,search_backend=BACKEND),400);assert not service.sessions;checks.append('unsupported model rejected')
        state=call('/api/new',dict(model='mixed-terra-h512',human_side=1,search_mode='time',think_time_ms=100,search_backend=BACKEND));sid=state['id'];assert state['revision']==0 and state['search_backend']==BACKEND;checks.append('H0 SIMD HTTP creation')
        compact=call('/api/agent/state?id='+sid);assert compact['native_identity']==state['native_identity'];assert call('/api/state?id='+sid)==state;checks.append('compact/full identity and read-only state')
        moved=call('/api/move',dict(id=sid,revision=0,move=state['legal_moves'][0]));assert moved['revision']==1;checks.append('independent human move')
        start=time.perf_counter();reply=call('/api/ai',dict(id=sid,revision=1));elapsed=time.perf_counter()-start
        assert reply['revision']==2 and reply['position']['ply']==2 and reply['last_search']['completed_depth']>0 and reply['last_search']['native_identity']==state['native_identity'];checks.append('real 100ms SIMD HTTP turn')
        call('/api/ai',dict(id=sid,revision=1),409);assert call('/api/state?id='+sid)==reply;checks.append('stale revision cannot mutate')
        exported=call('/api/export?id='+sid);assert exported['formal_experiment'] is False and exported['decisions'][-1]['native_identity']==state['native_identity'];checks.append('export keeps native identity')
        restored=call('/api/undo',dict(id=sid,revision=2));assert restored['position']==state['position'] and restored['native_identity']==state['native_identity'];checks.append('undo restores board and backend')
        html=call('/?session='+sid);assert '/api/state' in html and 'session' in html and call('/api/state?id='+sid)==restored;checks.append('same-session page fetch is read-only')
        call('/api/options',expected=403,origin='http://untrusted.invalid');checks.append('foreign origin rejected')
        old=call('/api/new',dict(model='mixed-terra-h512',human_side=1,search_mode='time',think_time_ms=100));assert 'native_identity' not in old and old['search_algorithm']!=reply['search_algorithm'];checks.append('legacy timed default retained')
        (BASE/'responses.json').write_text(json.dumps(responses,ensure_ascii=False,indent=2)+'\n')
        summary=dict(date=time.strftime('%Y-%m-%d'),revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),checks=checks,passed=True,response_seconds=elapsed,native_response_seconds=reply['last_search']['response_seconds'],
                     native_search_seconds=reply['last_search']['seconds'],identity=state['native_identity'],responses_sha256=digest((BASE/'responses.json').read_bytes()),visual_browser_test=False)
        (BASE/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,ensure_ascii=False))
    finally:server.shutdown();server.server_close();thread.join(timeout=2)
if __name__=='__main__':main()
