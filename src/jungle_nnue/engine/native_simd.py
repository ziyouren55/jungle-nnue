"""Precision-preserving AVX2 kernels with explicit scalar fallback, E4a search."""
import ctypes as ct
from dataclasses import dataclass
from pathlib import Path
import subprocess
from . import native_direct_den as den
from .native_terra import FLAGS,digest
from .benchmark import require

ABI='jungle-search-native-acc-history-direct-den-simd-f64-v1'
SIMD_ABI='jungle-terra-simd-exact-f64-v1'
ALGORITHM='native_iterative_alpha_beta_pv_tt_acc_history_direct_den_simd_f64_v1'
SOURCES=(*den.SOURCES,'engine/native/terra_simd_kernels.h','engine/native/terra_simd_acc_f64.cpp',
         'engine/native/search_simd_direct_den_acc_f64.cpp')


def build(root,output,compiler='c++',force_scalar=False, *, front=False, block=False):
    root,output=Path(root),Path(output); output.mkdir(parents=True,exist_ok=True)
    library=output/'libjungle_simd_direct_den_history_acc_f64.so'
    flags=[*FLAGS,*(['-DJUNGLE_SIMD_FORCE_SCALAR'] if force_scalar else [])]
    if front:
        flags.append('-DJUNGLE_SIMD_FRONT')
    if block:
        flags.append('-DJUNGLE_SIMD_BLOCK')
    subprocess.run([compiler,*flags,str(root/'engine/native/terra_simd_acc_f64.cpp'),
                    str(root/'engine/native/search_simd_direct_den_acc_f64.cpp'),'-o',str(library)],
                   check=True,capture_output=True,timeout=60)
    return library,dict(sources={p:digest((root/p).read_bytes()) for p in SOURCES},flags=flags,
                        library_sha256=digest(library.read_bytes()),
                        compiler=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0])


@dataclass(frozen=True)
class SimdResult(den.DenResult):
    def to_dict(self):return {**super().to_dict(),'algorithm':ALGORITHM,'native_abi':ABI}


class NativeSimdSearcher(den.NativeDenSearcher):
    abi,result_class=ABI,SimdResult
    def __init__(self,evaluator,den_enabled=True):
        super().__init__(evaluator,den_enabled)
        self.lib.jungle_terra_simd_abi.restype=ct.c_char_p
        self.lib.jungle_terra_simd_backend.restype=ct.c_char_p
        version=self.lib.jungle_terra_simd_abi().decode(); backend=self.lib.jungle_terra_simd_backend().decode()
        require(version==SIMD_ABI and backend in ('avx2','scalar'),'SIMD kernel identity')
        self.identity.update(simd_abi=version,simd_backend=backend)


def audit_simd_native(state,decision,limits,portable,identity,safe_columns):
    r=decision['result']
    require(decision.get('native_identity')==identity and identity.get('search_abi')==ABI
            and identity.get('simd_abi')==SIMD_ABI and identity.get('simd_backend') in ('avx2','scalar')
            and r.get('algorithm')==ALGORITHM and r.get('native_abi')==ABI,'SIMD identity')
    normalized_identity={k:v for k,v in identity.items() if k not in ('simd_abi','simd_backend')}
    normalized_identity['search_abi']=den.ABI
    normalized={**decision,'native_identity':normalized_identity,
                'result':{**r,'algorithm':den.ALGORITHM,'native_abi':den.ABI}}
    den.audit_den_native(state,normalized,limits,portable,normalized_identity,safe_columns)
    return r
