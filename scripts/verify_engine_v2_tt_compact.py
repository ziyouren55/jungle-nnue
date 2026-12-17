"""Preserve frozen compact-key runs; correct fork-inherited ru_maxrss with VmHWM."""
from pathlib import Path
import json
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

from jungle_nnue import engine_v2_tt_compact as run


def worker(name, library, arm):
    def memory_space_peak(_):
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmHWM:'):
                return SimpleNamespace(ru_maxrss=int(line.split()[1]))
        raise ValueError('Linux VmHWM is unavailable')
    run.resource.getrusage = memory_space_peak
    run.memory_worker(name, library, arm)


def correct():
    destination = run.OUT/'memory-v2.json'
    if destination.exists():
        raise ValueError('corrected memory records already exist; use verify')
    summary = run.verify()
    protocol = run.assets.read(run.OUT/'protocol.json')
    original = run.assets.read(run.OUT/'memory.json')
    begin = perf_counter(); results = {}
    for name in ('H0','M1'):
        results[name] = {}
        for arm in ('base','hash'):
            if summary['used_seconds']+perf_counter()-begin > run.SECONDS-20:
                raise TimeoutError('compact-key shared budget exceeded')
            library = run.ROOT/protocol['libraries'][arm]['path']
            process = subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),
                'worker',name,str(library),arm],check=True,capture_output=True,text=True,timeout=20)
            result = json.loads(process.stdout)
            if (run.signature(result['result']) != run.signature(original['results'][name][arm]['result'])
                    or result['native_identity'] != original['results'][name][arm]['native_identity']):
                raise ValueError('corrected memory search differs from the frozen record')
            results[name][arm] = result
    record = dict(original_protocol_sha256=run.assets.digest((run.OUT/'protocol.json').read_bytes()),
        source=run.ref(Path(__file__).resolve()),metric='Linux /proc/self/status VmHWM KiB after exec',
        used_seconds=perf_counter()-begin,results=results,
        note='ru_maxrss included the pre-exec parent peak; original records retained, four memory searches repeated.')
    record['check'] = run.digest(record)
    run.write(destination,record)
    print('corrected four compact-key memory searches with VmHWM')


def verify_export(export):
    summary = run.verify()
    corrected = run.assets.read(run.OUT/'memory-v2.json')
    checksum = corrected.pop('check')
    if run.digest(corrected) != checksum:
        raise ValueError('corrected memory checksum differs')
    if (corrected['original_protocol_sha256'] != summary['protocol_sha256']
            or corrected['source'] != run.ref(Path(__file__).resolve())
            or summary['used_seconds']+corrected['used_seconds'] > run.SECONDS
            or set(corrected['results']) != {'H0','M1'}):
        raise ValueError('corrected memory identity or budget differs')
    original = run.assets.read(run.OUT/'memory.json')['results']
    for name,pair in corrected['results'].items():
        if set(pair) != {'base','hash'}:
            raise ValueError('incomplete corrected memory pair')
        for arm,result in pair.items():
            if (type(result['peak_kib']) is not int or result['peak_kib']<=0
                    or run.signature(result['result'])!=run.signature(original[name][arm]['result'])
                    or result['native_identity']!=original[name][arm]['native_identity']):
                raise ValueError('corrected memory result differs')
    if export:
        summary['original_memory'] = summary['memory']
        summary['memory'] = {name:dict(parent_peak_kib=m['base']['peak_kib'],
            compact_peak_kib=m['hash']['peak_kib'],reduction=1-m['hash']['peak_kib']/m['base']['peak_kib'])
            for name,m in corrected['results'].items()}
        summary['memory_metric'] = corrected['metric']
        summary['used_compute_seconds_total'] = summary['used_seconds']+corrected['used_seconds']
        summary['memory_correction'] = dict(extra_searches=4,used_seconds=corrected['used_seconds'],note=corrected['note'])
        summary['evidence'] = [run.ref(run.OUT/p) for p in ('protocol.json','summary.json','memory.json','memory-v2.json')]
        summary['evidence'].append(run.ref(Path(__file__).resolve()))
        run.write(run.ROOT/'docs/experiments/engine-search-v1/v2-tt-compact-summary.json',summary)
    print('verified corrected VmHWM memory records; original performance retained')


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv)>1 else 'verify'
    if command == 'worker':worker(*sys.argv[2:])
    elif command == 'correct':correct()
    elif command in ('verify','export'):verify_export(command=='export')
    else:raise SystemExit('correct | verify | export')
