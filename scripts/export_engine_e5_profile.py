"""Export E5 shadow counts and hash-bound evidence after independent verification."""
import json
from hashlib import sha256
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/runs/engine-search/e5-profile-v1'
def digest(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def main():
    p=read(BASE/'protocol.json');s=read(BASE/'summary.json')
    message='verified LMR profile: 1536 searches; all aggregates rebuilt'
    if s['status']!='completed' or s['records']!=1536 or (BASE/'verify.log').read_text().strip()!=message:raise ValueError('E5 verification not complete')
    identity=digest(BASE/'protocol.json')
    if s['protocol_sha256']!=identity:raise ValueError('E5 protocol differs')
    evidence=[]
    for index in range(128):
        path=BASE/f'root-{index:03}.json';r=read(path);body={k:v for k,v in r.items() if k not in ('identity','check')}
        if r['identity']!=identity or r['root']!=index or len(r['records'])!=12 or r['check']!=sha256(json.dumps(body,sort_keys=True,allow_nan=False).encode()).hexdigest():raise ValueError('E5 root identity/check differs')
        evidence.append(dict(root=index,path=str(path.relative_to(ROOT)),sha256=digest(path)))
    out=dict(experiment_date='2026-12-16',revision=p['revision'],status=s['status'],used_seconds=s['used_seconds'],records=s['records'],
             protocol_sha256=identity,summary_sha256=digest(BASE/'summary.json'),verification=dict(result=message,sha256=digest(BASE/'verify.log')),
             model=p['model'],library=p['library'],baseline_library=p['baseline_library'],statistics=s['statistics'],root_evidence=evidence,
             interpretation=s['interpretation'],decision='defer_actual_lmr_pending_separate_selective_search_contract')
    (ROOT/'docs/experiments/engine-search-v1/e5-profile-summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('exported E5 shadow evidence')
if __name__=='__main__':main()
