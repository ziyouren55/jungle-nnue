"""Frozen inputs, isolated builds and atomic receipts for the J30-INT path trial."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from jungle_nnue.engine.native_terra import FLAGS

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT/'artifacts/runs/rl-j30-paths/20261223-v1'
DATA = ROOT/'artifacts/runs/rl-j30-int/20261223-v1'
KIT = DATA/'J30-INT-20261223'
MODELS = DATA/'oracles'
OUT = DATA/os.environ.get('J30_INT_RUN', 'paths-v1')
SRC = ROOT/'engine/experimental/j30_int'
HERE = Path(__file__).resolve().parent
PIN = '5df3e8747fd1385f31ad62fefa969b3dca92c3e386a43f00e1fb1b144f0588ab'
LABELS = ('G1-2521','G1-2522','E-2521','E-2522')
CAPS = (8192,21194)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def dump(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(',',':')).encode()


def read(file):
    data = file.read_bytes()
    return json.loads(gzip.decompress(data) if file.suffix == '.gz' else data)


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.part')
    with tmp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def seal(path, obj):
    raw = dump(obj)
    if path.suffix == '.gz':
        raw = gzip.compress(raw, compresslevel=3, mtime=0)
    if path.exists():
        require(path.read_bytes()==raw, 'frozen record differs '+str(path))
    else:
        atomic(path,raw)


def validate_kit():
    import zipfile
    archive = ROOT/'docs/external-reviews/2026-12-23-ai-review-j30-int.zip'
    require(sha(archive.read_bytes())==PIN, 'kit digest')
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not name.endswith('/'):
                require(z.read(name)==(DATA/name).read_bytes(),name)


validate_kit()
sys.path.insert(0,str(KIT/'tools'))
import q16
require(Path(q16.__file__).resolve()==KIT/'tools/q16.py','wrong q16 module')
REF = q16.ref()
for file,h in REF['code'].items():
    q16.checked(ROOT/file,h)
q16.checked(ROOT/REF['probe']['path'],REF['probe']['sha256'])


def build():
    parent = read(OLD/'builds.json')['B']
    require(parent==REF['probe'], 'B build changed')
    for f,h in parent['sources'].items():
        q16.checked(ROOT/f,h)
    compiler = subprocess.check_output(['g++','--version'],text=True).splitlines()[0]
    inputs = {str(f.relative_to(ROOT)):sha(f.read_bytes()) for f in sorted(SRC.iterdir())}
    config = dict(parent=parent, kit=PIN, compiler=compiler, inputs=inputs,
                  core=sha((KIT/'kernel/q16.hpp').read_bytes()), build_script=sha(Path(__file__).read_bytes()))
    tag = sha(dump(config))[:16]
    dest = OUT/'build'/tag
    dest.mkdir(parents=True,exist_ok=True)
    record = dest/'build.json'
    if record.exists():
        saved = read(record)
        require(saved['config']==config, 'build binding')
        for item in saved['libs'].values():
            q16.checked(ROOT/item['path'],item['sha256'])
        return saved
    libs = {}
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        src = Path(tmp)/'native'
        shutil.copytree(ROOT/'engine/native',src)
        for f in SRC.glob('*.inc'):
            shutil.copyfile(f, src/f.name)
        shutil.copyfile(KIT/'kernel/q16.hpp',src/'q16.hpp')
        subprocess.run(['patch','-p0','--batch','--forward','--fuzz=0'],cwd=src,
                       input=(SRC/'overlay.patch').read_bytes(),check=True)
        for backend, diagnostic in [('scalar',True),('avx2',True),('avx2',False)]:
            flags = [*FLAGS,'-DJUNGLE_TT_HASH']
            if diagnostic:
                flags += ['-DJQ_DIAGNOSTIC','-DJUNGLE_TT_HASH_DEBUG']
            if backend=='avx2':
                flags += ['-DJUNGLE_SIMD','-DJUNGLE_SIMD_BLOCK']
            else:
                flags += ['-DJQ_SCALAR_ONLY']
            key = backend + ('-check' if diagnostic else '-speed')
            lib = dest/(key+'.so')
            subprocess.run(['g++', *flags, str(src/'terra_acc_f64.cpp'),
                            str(src/'search_direct_den_acc_f64.cpp'),'-o',str(src/'q.so')],check=True)
            (src/'q.so').replace(lib)
            libs[key] = dict(path=str(lib.relative_to(ROOT)), sha256=sha(lib.read_bytes()), flags=flags,
                             backend=backend, diagnostic=diagnostic)
    data = dict(config=config,libs=libs)
    seal(record,data)
    return data


if __name__ == '__main__':
    print(build()['libs'])

