"""Experimental exact full-key TT hashing on frozen V2-1 numerical kernels."""
import ctypes as ct
from pathlib import Path
import subprocess

from .native_simd import SOURCES, NativeSimdSearcher, audit_simd_native
from .native_terra import FLAGS, digest

HASH_ABI = 'jungle-tt-hash-zobrist-full-key-f64-v1'


def build(root, output, *, debug=False, collisions=False, ubsan=False, compact=False, save=False, priority=False):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    library = output / 'libjungle_simd_tt_hash_f64.so'
    flags = [*FLAGS, '-DJUNGLE_SIMD_FRONT', '-DJUNGLE_SIMD_BLOCK', '-DJUNGLE_TT_HASH']
    if priority:
        if compact or save:
            raise ValueError('TT priority requires the unchanged hash parent')
        flags.append('-DJUNGLE_TT_PRIORITY')
    if save:
        if compact:
            raise ValueError('TT save and compact keys are independent experiments')
        flags.append('-DJUNGLE_TT_SAVE')
    if compact:
        flags.append('-DJUNGLE_TT_COMPACT')
    if debug:
        flags.append('-DJUNGLE_TT_HASH_DEBUG')
    if collisions:
        if not debug:
            raise ValueError('forced hash collisions are only a debug test mode')
        flags.append('-DJUNGLE_TT_HASH_COLLISIONS')
    if ubsan:
        flags.remove('-O3')
        flags += ['-O1', '-g', '-fsanitize=undefined', '-fno-sanitize-recover=all']
    subprocess.run(['c++', *flags, str(root/'engine/native/terra_simd_acc_f64.cpp'),
                    str(root/'engine/native/search_simd_direct_den_acc_f64.cpp'), '-o', str(library)],
                   check=True, capture_output=True, timeout=60)
    return library, dict(sources={p:digest((root/p).read_bytes()) for p in SOURCES},
                         flags=flags, library_sha256=digest(library.read_bytes()))


class NativeTTHashSearcher(NativeSimdSearcher):
    def __init__(self, evaluator):
        super().__init__(evaluator)
        try:
            function = self.lib.jungle_search_tt_hash_abi
        except AttributeError as exc:
            raise ValueError('TT hash library identity is missing') from exc
        function.restype = ct.c_char_p
        if function() != HASH_ABI.encode():
            raise ValueError('TT hash ABI differs')
        self.identity['tt_hash_abi'] = HASH_ABI


def audit_tt_hash(state, decision, limits, portable, identity, safe_columns):
    if identity.get('tt_hash_abi') != HASH_ABI or decision.get('native_identity') != identity:
        raise ValueError('TT hash identity differs')
    normalized = {k:v for k,v in identity.items() if k != 'tt_hash_abi'}
    return audit_simd_native(state, {**decision, 'native_identity':normalized}, limits,
                             portable, normalized, safe_columns)
