"""Independent remaining-engine switches on the exact hash parent."""
import ctypes as ct
from pathlib import Path
import subprocess,math
from .native_tt_hash import NativeTTHashSearcher,audit_tt_hash
from .native_simd import SOURCES
from .native_terra import FLAGS,digest
EXPLORE_ABI='jungle-engine-independent-explore-f64-v1'
KEYS=('capture_updates','continuation_updates','counter_updates','counter_hits','see_calls','lmr_candidates','lmr_researches','shadow_evals','futility_candidates','futility_unsafe','razor_candidates','razor_unsafe','prob_candidates','prob_unsafe','null_candidates','singular_candidates')
class Stats(ct.Structure):_fields_=[(k,ct.c_int64) for k in KEYS]
def build(root,out,flags,ubsan=False):
 root,out=Path(root),Path(out);out.mkdir(parents=True,exist_ok=True)
 if flags<=0 or flags&~511:raise ValueError('unknown engine feature')
 f=[*FLAGS,'-DJUNGLE_SIMD_FRONT','-DJUNGLE_SIMD_BLOCK','-DJUNGLE_TT_HASH',f'-DJUNGLE_ENGINE_ALL={flags}']
 headers=['engine/native/search_explore.h']
 if flags&16:f.append('-DJUNGLE_PVS');headers.append('engine/native/search_pvs_f64.h')
 if flags&32:f.append('-DJUNGLE_ASPIRATION');headers.append('engine/native/search_aspiration_f64.h')
 if flags&64:f.append('-DJUNGLE_LMR_PROFILE');headers.append('engine/native/search_lmr_profile_f64.h')
 if ubsan:f.remove('-O3');f+=['-O1','-g','-fsanitize=undefined','-fno-sanitize-recover=all']
 lib=out/'libjungle_remaining_engine.so'
 try:subprocess.run(['c++',*f,str(root/'engine/native/terra_simd_acc_f64.cpp'),str(root/'engine/native/search_simd_direct_den_acc_f64.cpp'),'-o',str(lib)],check=True,capture_output=True,timeout=60)
 except subprocess.CalledProcessError as exc:raise RuntimeError(exc.stderr.decode()) from exc
 return lib,dict(flags=f,sources={p:digest((root/p).read_bytes()) for p in (*SOURCES,*headers)},library_sha256=digest(lib.read_bytes()))
class NativeAllSearcher(NativeTTHashSearcher):
 def __init__(self,model,flags):
  super().__init__(model);self.flags=flags
  self.lib.jungle_engine_explore_abi.restype=ct.c_char_p;self.lib.jungle_engine_explore_flags.restype=ct.c_int;self.lib.jungle_engine_explore_stats_size.restype=ct.c_size_t
  if self.lib.jungle_engine_explore_abi()!=EXPLORE_ABI.encode() or self.lib.jungle_engine_explore_flags()!=flags or self.lib.jungle_engine_explore_stats_size()!=ct.sizeof(Stats):raise ValueError('engine exploration identity')
  self.lib.jungle_engine_explore_stats.argtypes=[ct.POINTER(Stats)];self.lib.jungle_engine_explore_stats.restype=ct.c_int
  self.identity.update(explore_abi=EXPLORE_ABI,explore_flags=flags)
 def extra_stats(self):
  stats=Stats()
  if self.lib.jungle_engine_explore_stats(ct.byref(stats)):raise ValueError('engine stats missing')
  return {k:getattr(stats,k) for k in KEYS}
def audit_all(state,d,limits,portable,identity,safe):
 if identity.get('explore_abi')!=EXPLORE_ABI or d.get('native_identity')!=identity:raise ValueError('exploration identity changed')
 stats=d.get('extra_stats')
 if not isinstance(stats,dict) or set(stats)!=set(KEYS) or any(type(v) is not int or v<0 for v in stats.values()):raise ValueError('exploration stats invalid')
 normal={k:v for k,v in identity.items() if k not in ('explore_abi','explore_flags')}
 if identity['explore_flags']&256:return audit_selective(state,d,limits,portable)
 return audit_tt_hash(state,{**d,'native_identity':normal},limits,portable,normal,safe)
def audit_selective(state,d,limits,portable):
 from .verification import independent_moves,independent_play,independent_outcome
 from .context import observation
 from .rules import Position
 r=d['result'];depth=r['completed_depth']
 if not 0<depth<=limits['max_depth'] or len(r['iterations'])!=depth or not 0<r['nodes']<=limits['max_nodes']:raise ValueError('selective budget or iterations')
 if r['stop_reason'] not in ('node_budget','time_budget','max_depth'):raise ValueError('selective proof rejected')
 for it in r['iterations']:
  pos=state;pv=it['pv']
  if not pv or len(pv)>it['depth']+2:raise ValueError('selective PV length')
  for move in pv:
   if tuple(move) not in independent_moves(pos):raise ValueError('selective PV illegal')
   pos=independent_play(pos,move)
  end=independent_outcome(pos)
  if end:value=(10000-len(pv))*end['winner']*state['side'] if end['winner'] else 0.
  else:
   w,l,_=portable.predict(observation(Position.from_dict(pos)));value=(w-l)*(1 if pos['side']==state['side'] else -1)
  if not math.isclose(value,it['value'],abs_tol=1e-11,rel_tol=1e-11):raise ValueError('selective leaf value')
 if any(r[k]!=r['iterations'][-1][k] for k in ('value','pv','move')):raise ValueError('selective unpublished iteration')
 return r
