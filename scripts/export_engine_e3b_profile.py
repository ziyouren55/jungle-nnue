"""Compact evidence for the completed frozen TT diagnostic; no search rerun."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/runs/engine-search/e3b-profile-v1'


def read(p):return json.loads(p.read_text())
def digest(p):return sha256(p.read_bytes()).hexdigest()
def bound(p):return dict(path=str(p.relative_to(ROOT)),sha256=digest(p))


def main():
    protocol=read(BASE/'protocol.json'); summary=read(BASE/'summary.json'); identity=digest(BASE/'protocol.json')
    if summary['records']!=1536 or summary['protocol_sha256']!=identity:raise ValueError('TT diagnostic coverage differs')
    expected='verified TT profile: 1536 searches; all aggregates rebuilt'
    if (BASE/'verify.log').read_text().strip()!=expected:raise ValueError('TT diagnostic verification missing')
    roots=[]
    for i in range(128):
        path=BASE/f'root-{i:03}.json'; row=read(path); body={k:v for k,v in row.items() if k not in ('identity','check')}
        if row['identity']!=identity or row['root']!=i or row['check']!=sha256(json.dumps(body,sort_keys=True,allow_nan=False).encode()).hexdigest():
            raise ValueError('TT diagnostic root differs')
        roots.append(dict(root=i,**bound(path)))
    compact=dict(experiment_date='2026-12-16',status='completed',decision='defer TT implementation; proceed to E3d separately',
                 **summary,protocol=protocol,protocol_evidence=bound(BASE/'protocol.json'),summary_evidence=bound(BASE/'summary.json'),
                 verification=dict(command='PYTHONPATH=src python -B scripts/profile_engine_tt.py verify',
                                   **bound(BASE/'verify.log'),result=expected),root_evidence=roots)
    (ROOT/'docs/experiments/engine-search-v1/e3b-profile-summary.json').write_text(json.dumps(compact,ensure_ascii=False,indent=2)+chr(10))
    print(json.dumps({k:summary[k] for k in ('records','used_seconds','statistics')}))


if __name__=='__main__':main()
