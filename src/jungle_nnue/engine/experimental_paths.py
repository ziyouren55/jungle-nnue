"""Opt-in J30 comparison. The default A path loads the original hash library."""
import ctypes as ct
import shutil
import subprocess
import tempfile
from pathlib import Path

from .native_terra import FLAGS, NativeEvaluator, digest
from .native_tt_hash import NativeTTHashSearcher, SOURCES


def build_probe(root, output, mode):
    """Apply the experimental overlay to an isolated copy only."""
    if mode not in ('A', 'B'):
        raise ValueError('expected A or B')
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    library = output / f'probe-{mode}.so'
    if library.exists():
        raise FileExistsError(library)
    overlay = root / 'engine/experimental/j30-paths.patch'
    flags = [*FLAGS, '-DJUNGLE_SIMD_FRONT', '-DJUNGLE_SIMD_BLOCK', '-DJUNGLE_TT_HASH']
    if mode == 'B':
        flags.append('-DJ30_CURRENT_ONLY')
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        src = Path(tmp) / 'native'
        shutil.copytree(root / 'engine/native', src)
        subprocess.run(['patch', '--batch', '--forward', '--fuzz=0', '-p0'],
                       cwd=src, input=overlay.read_bytes(), check=True)
        patched = digest((src / 'terra_acc_f64.cpp').read_bytes())
        subprocess.run(['g++', *flags, str(src / 'terra_simd_acc_f64.cpp'),
                        str(src / 'search_simd_direct_den_acc_f64.cpp'), '-o', str(src / 'probe.so')],
                       check=True)
        (src / 'probe.so').rename(library)
    return dict(path=str(library.relative_to(root)), sha256=digest(library.read_bytes()),
                mode=mode, flags=flags, overlay=digest(overlay.read_bytes()), patched=patched,
                sources={n: digest((root / n).read_bytes()) for n in SOURCES})


def open_search(root, models, label, *, path='A', probe=None):
    """An explicit A selects the baseline. Never silently time a different path."""
    if path not in ('A', 'B') or (path == 'B' and probe is None):
        raise ValueError('invalid or missing J30 path build')
    lib = models['library'] if probe is None else probe
    binary = Path(root) / lib['path']
    if digest(binary.read_bytes()) != lib['sha256']:
        raise ValueError('library digest mismatch')
    model = models['models'][label]
    ev = NativeEvaluator(Path(root) / model['artifact']['path'], binary,
                         model['source']['sha256'], model['artifact']['sha256'])
    try:
        if probe is not None:
            ev.lib.j30_current_only.restype = ct.c_int
            if probe['mode'] != path or ev.lib.j30_current_only() != int(path == 'B'):
                raise ValueError('wrong J30 path')
        eng = NativeTTHashSearcher(ev)
        eng.identity.update(inference_path=path)
        return eng
    except BaseException:
        ev.close()
        raise


def raw_views(stack):
    """Read two fixed-side pre-bias accumulators as native Float64 bytes."""
    buf = (ct.c_double * 1024)()
    fn = stack.lib.j30_raw
    fn.argtypes = [ct.c_void_p, ct.POINTER(ct.c_double), ct.c_size_t]
    fn.restype = ct.c_int
    if not stack.evaluator.handle or fn(stack.handle, buf, len(buf)):
        raise ValueError('raw accumulator unavailable')
    return bytes(buf)

