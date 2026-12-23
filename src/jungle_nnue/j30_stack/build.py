"""Build isolated experimental libraries from the frozen FULL source and Stack kit."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from jungle_nnue.j30_int.base import (
    ROOT, REF, KIT, MODELS, SRC, OUT as INT, read, seal, q16, require, sha, dump,
)

HERE = Path(__file__).resolve().parent
PATCH = ROOT/'engine/experimental/j30_stack/overlay.patch'
ARCHIVE = ROOT/'docs/external-reviews/2026-12-23-ai-review-j30-stack.zip'
PIN = '01d4a10bfdd88af8eccb64f2214cac0f937fc2eb6d5bf31df150cb55ada36ed1'
SELECT = 'b2e6b4c55312f4831a7b24163f41330331255d7e8dc9410752f01b1bc6bd298e'
OUT = ROOT/'artifacts/runs/rl-j30-stack/20261223-v1/parallel-v1'
LABELS = ('G1-2521', 'G1-2522')
PATHS = ('FULL', 'LAST', 'LOCAL')
CAP = 8192


def inputs():
    require(sha(ARCHIVE.read_bytes()) == PIN, 'external kit')
    require(sha((INT/'selection.json').read_bytes()) == SELECT, 'frozen FULL selection')
    old = read(INT/'build.json')
    require(sha(dump(old)) == read(INT/'gate.json')['build'], 'old plan')
    lock = read(INT/'selection.json')
    require(lock['choice'] == 'FULL', 'baseline changed')
    parent = old['build']['config']
    for name, digest in {**parent['inputs'], **parent['parent']['sources']}.items():
        q16.checked(ROOT/name, digest)
    q16.checked(KIT/'kernel/q16.hpp', parent['core'])
    for variant in ('avx2-check', 'avx2-speed'):
        lib = old['build']['libs'][variant]
        q16.checked(ROOT/lib['path'], lib['sha256'])
    require(old['build']['libs']['avx2-speed']['sha256'] == lock['library'], 'FULL library')
    for label in LABELS:
        digest = lock['models'][label]
        require(digest == old['pins'][label], 'model')
        q16.checked(MODELS/label/'int-model.json', digest)
        q16.verify(MODELS/label, q16.extract(ROOT, REF, label)[0])
        name = f'{label}-{CAP}-oracle.json'
        q16.checked(MODELS/name, old['oracles'][name])
    return old


def compile_all():
    old = inputs()
    compiler = subprocess.check_output(['g++', '--version'], text=True).splitlines()[0]
    require(compiler == old['build']['config']['compiler'], 'compiler changed')
    config = dict(selection=SELECT, old_plan=sha(dump(old)), kit=PIN, compiler=compiler,
                  patch=sha(PATCH.read_bytes()), builder=sha(Path(__file__).read_bytes()))
    dest = OUT/'build'/sha(dump(config))[:16]
    dest.mkdir(parents=True, exist_ok=True)
    meta = dest/'libraries.json'
    if meta.exists():
        saved = read(meta)
        require(saved['config'] == config, 'library recipe')
        for lib in saved['libs'].values():
            q16.checked(ROOT/lib['path'], lib['sha256'])
        return old, saved

    libs = {}
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work = Path(tmp)/'native'
        shutil.copytree(ROOT/'engine/native', work)
        for name in ('model.inc', 'api.inc', 'update.inc'):
            shutil.copyfile(SRC/name, work/name)
        shutil.copyfile(KIT/'kernel/q16.hpp', work/'q16.hpp')
        with zipfile.ZipFile(ARCHIVE) as archive:
            for name in ('local.inc', 'last.inc', 'stack.inc'):
                (work/name).write_bytes(archive.read('J30-stack-20261223/'+name))
        for patch in (SRC/'overlay.patch', PATCH):
            subprocess.run(['patch', '-p0', '--batch', '--forward', '--fuzz=0'],
                           cwd=work, input=patch.read_bytes(), check=True)
        for mode in PATHS[1:]:
            for variant in ('check', 'speed'):
                flags = old['build']['libs']['avx2-'+variant]['flags'].copy()
                if mode == 'LOCAL':
                    flags.append('-DLOCAL_ROWS')
                name = mode+'-'+variant
                file = dest/(name+'.so')
                subprocess.run(['g++', *flags, 'terra_acc_f64.cpp', 'search_direct_den_acc_f64.cpp',
                                '-o', 'trial.so'], cwd=work, check=True)
                (work/'trial.so').replace(file)
                libs[name] = dict(path=str(file.relative_to(ROOT)), sha256=sha(file.read_bytes()),
                                  backend='avx2', flags=flags, mode=mode, diagnostic=variant == 'check')
    record = dict(config=config, libs=libs)
    seal(meta, record)
    return old, record


if __name__ == '__main__':
    print(list(compile_all()[1]['libs']))

