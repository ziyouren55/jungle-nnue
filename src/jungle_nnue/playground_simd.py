"""Explicit H0 SIMD playground worker; the frozen experiment remains independent."""
import atexit
from collections import OrderedDict
from functools import lru_cache
import json
import math
import os
import selectors
import subprocess
import threading
from pathlib import Path
import sys
import time

from .engine.native_accumulator import ACC_ABI
from .engine.native_direct_den import DEN_ABI
from .engine.native_history import HISTORY_ABI
from .engine.native_simd import ABI, ALGORITHM, SIMD_ABI, NativeSimdSearcher, audit_simd_native
from .engine.native_terra import NativeEvaluator, digest
from .engine.rules import Position
from .pikafish_transfer.relation_inference import RelationCPU

from .engine.profiles import SIMD as BACKEND, SIMD_BACKENDS, VECTOR, VECTOR_SHA, HASH, HASH_SHA, WINDOW, WINDOW_SHA, SearchProfile
from .engine.mode_search import ModeSearch
VECTOR_PATH = 'artifacts/runs/engine-search/v2-vector-v1/both/libjungle_simd_direct_den_history_acc_f64.so'
HASH_PATH = 'artifacts/engine/engine-v23/hash.so'
WINDOW_PATH = 'artifacts/engine/engine-v23/window.so'
PROTOCOL_PATH = 'artifacts/runs/engine-search/simd-v2/protocol.json'
PROTOCOL_SHA256 = '6c2aa67eaae24c46d26dfaa8d58d080ed3f658b061790774537327cd9f0c3409'
REVISION = '470922ebb2b231c9fda9ebfa8013c136113faaee'
H0_SHA256 = 'aa351f251150557940430b02985008196c25fb3817772a05a779dd813ff4ea4d'
TIMES_MS = (100, 500, 1000, 3000)

SESSION_SCHEMA = 'jungle-simd-session-worker-v1'
MAX_REQUEST = 1024 * 1024
MAX_RESPONSE = 16 * 1024 * 1024
_POOL = OrderedDict()
_POOL_LOCK = threading.RLock()


def invalid_constant(_):
    raise ValueError('nonfinite SIMD worker JSON')


class PersistentWorker:
    """A bounded single-response line channel, retaining the validated model."""
    def __init__(self, command):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, bufsize=0)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            os.set_blocking(stream.fileno(), False)
        self.errors = bytearray()
        self.sequence = 0

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=2)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            stream.close()

    def exchange(self, payload, identity, deadline, cancel):
        self.sequence += 1
        packet = json.dumps(dict(schema=SESSION_SCHEMA, identity=identity, sequence=self.sequence, data=payload), allow_nan=False).encode() + b'\n'
        if len(packet)-1 > MAX_REQUEST:
            raise ValueError('oversized SIMD worker request')
        sent = 0; output = bytearray()
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdin, selectors.EVENT_WRITE, 'input')
            selector.register(self.process.stdout, selectors.EVENT_READ, 'output')
            selector.register(self.process.stderr, selectors.EVENT_READ, 'error')
            while True:
                if cancel is not None and cancel():
                    raise InterruptedError('SIMD worker cancelled')
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('SIMD worker hard timeout')
                for key, _ in selector.select(min(.1, remaining)):
                    if key.data == 'input':
                        try: count = os.write(key.fd, packet[sent:])
                        except BlockingIOError: continue
                        sent += count
                        if sent == len(packet):selector.unregister(key.fileobj)
                    else:
                        try: chunk = os.read(key.fd, 65536)
                        except BlockingIOError: continue
                        if key.data == 'error':
                            if not chunk:selector.unregister(key.fileobj);continue
                            self.errors.extend(chunk)
                            if len(self.errors)>65536:raise ValueError('oversized SIMD worker stderr')
                        else:
                            if not chunk:
                                raise RuntimeError('SIMD worker ended before response: '+self.errors[-500:].decode(errors='replace'))
                            output.extend(chunk)
                            if len(output)>MAX_RESPONSE:raise ValueError('oversized SIMD worker response')
                            if b'\n' in output:
                                frame, trailing = output.split(b'\n', 1)
                                if trailing:raise ValueError('unexpected extra SIMD response frame')
                                if sent != len(packet):raise ValueError('SIMD response precedes complete request')
                                result = json.loads(frame, parse_constant=invalid_constant)
                                if (not isinstance(result, dict) or set(result) != {'schema','identity','sequence','data'}
                                        or result['schema'] != SESSION_SCHEMA or result['identity'] != identity
                                        or type(result['sequence']) is not int or result['sequence'] != self.sequence):
                                    raise ValueError('unknown SIMD worker identity or response')
                                return result['data']


def request(command, payload, identity, timeout, cancel=None):
    """Same call shape as the one-shot transport, with bounded model reuse."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('worker timeout must be finite and positive')
    packet = json.dumps(payload, allow_nan=False).encode()
    if len(packet)>MAX_REQUEST:raise ValueError('oversized SIMD worker request')
    deadline = time.monotonic()+timeout; key = (tuple(command), identity)
    while not _POOL_LOCK.acquire(timeout=min(.1, max(0., deadline-time.monotonic()))):
        if cancel is not None and cancel():raise InterruptedError('SIMD worker cancelled')
        if time.monotonic() >= deadline:raise TimeoutError('SIMD worker hard timeout')
    try:
        if cancel is not None and cancel():raise InterruptedError('SIMD worker cancelled')
        worker = _POOL.get(key)
        if worker is not None and worker.process.poll() is not None:
            _POOL.pop(key);worker.close();worker=None
        if worker is None:
            while len(_POOL)>=4:
                _, old = _POOL.popitem(last=False);old.close()
            worker = PersistentWorker(command);_POOL[key]=worker
        _POOL.move_to_end(key)
        try:return worker.exchange(payload, identity, deadline, cancel)
        except BaseException:
            _POOL.pop(key, None);worker.close();raise
    finally:_POOL_LOCK.release()


def discard_worker(command, identity=PROTOCOL_SHA256):
    with _POOL_LOCK:
        worker = _POOL.pop((tuple(command),identity), None)
        if worker is not None:worker.close()


def close_workers():
    with _POOL_LOCK:
        while _POOL:
            _, worker = _POOL.popitem();worker.close()


atexit.register(close_workers)


@lru_cache(maxsize=4)
def portable_model(root, source_path, source_sha256):
    path = Path(root)/source_path
    if digest(path.read_bytes()) != source_sha256:
        raise ValueError('SIMD便携模型已改变')
    return RelationCPU(read(path))


def read(path):
    return json.loads(path.read_text())


def _frozen_binding(root, backend, name):
    if backend not in SIMD_BACKENDS or name not in ('H0', 'M1'):
        raise ValueError('unsupported SIMD configuration')
    root = Path(root)
    path = root / PROTOCOL_PATH
    if digest(path.read_bytes()) != PROTOCOL_SHA256:
        raise ValueError('SIMD冻结协议已改变')
    protocol = read(path)
    if protocol['revision'] != REVISION or protocol['models']['H0']['source']['sha256'] != H0_SHA256:
        raise ValueError('SIMD冻结版本或H0权重不一致')
    if backend == VECTOR:
        protocol = dict(protocol, library=dict(path=VECTOR_PATH, sha256=VECTOR_SHA))
    elif backend in (HASH,WINDOW):
        protocol = dict(protocol, library=dict(path=HASH_PATH if backend==HASH else WINDOW_PATH, sha256=HASH_SHA if backend==HASH else WINDOW_SHA))
    model = protocol['models'][name]
    for ref in (protocol['library'], model['source'], model['artifact']):
        if digest((root / ref['path']).read_bytes()) != ref['sha256']:
            raise ValueError('SIMD模型或库文件已改变：' + ref['path'])
    return protocol


def frozen_binding(root, backend=BACKEND, name='H0'):
    try:
        return _frozen_binding(root, backend, name)
    except OSError as exc:
        raise ValueError('SIMD冻结资产不可读取') from exc


def evaluator(root, protocol, name='H0'):
    ref = protocol['models'][name]
    return NativeEvaluator(Path(root) / ref['artifact']['path'], Path(root) / protocol['library']['path'],
                           ref['source']['sha256'], ref['artifact']['sha256'])


def expected_identity(protocol, backend, name='H0'):
    ref = protocol['models'][name]
    mask = bytes(int(j not in protocol['unsafe_columns'][name]) for j in range(512))
    result = dict(abi='jungle-terra-native-f64-v1', source_sha256=ref['source']['sha256'],
                artifact_sha256=ref['artifact']['sha256'], accumulator_abi=ACC_ABI,
                column_mask_sha256=digest(mask), search_abi=ABI, history_abi=HISTORY_ABI,
                history_enabled=True, library_sha256=protocol['library']['sha256'],
                direct_den_abi=DEN_ABI, den_enabled=True, simd_abi=SIMD_ABI, simd_backend=backend)
    if protocol['library']['sha256'] in (HASH_SHA,WINDOW_SHA):
        from .engine.native_tt_hash import HASH_ABI
        result['tt_hash_abi']=HASH_ABI
    if protocol['library']['sha256']==WINDOW_SHA:
        from .engine.native_all import EXPLORE_ABI
        result.update(explore_abi=EXPLORE_ABI,explore_flags=32)
    return result


def make_searcher(model, backend):
    if backend==WINDOW:
        from .engine.native_all import NativeAllSearcher
        return NativeAllSearcher(model,32)
    if backend==HASH:
        from .engine.native_tt_hash import NativeTTHashSearcher
        return NativeTTHashSearcher(model)
    return NativeSimdSearcher(model)


def audit_bound(state,decision,limits,portable,identity,safe):
    if identity.get('explore_flags')==32:
        from .engine.native_tt_hash import audit_tt_hash
        normal={k:v for k,v in identity.items() if k not in ('explore_abi','explore_flags')}
        return audit_tt_hash(state,dict(decision,native_identity=normal),limits,portable,normal,safe)
    if 'tt_hash_abi' in identity:
        from .engine.native_tt_hash import audit_tt_hash
        return audit_tt_hash(state,decision,limits,portable,identity,safe)
    return audit_simd_native(state,decision,limits,portable,identity,safe)


def validate_backend(root, backend=BACKEND, name='H0'):
    protocol = frozen_binding(root, backend, name)
    model = evaluator(root, protocol, name)
    try:
        searcher = make_searcher(model,backend)
        identity = searcher.identity
        if backend in (VECTOR,HASH,WINDOW) and identity['simd_backend'] != 'avx2':
            raise ValueError('V2-1 需要 AVX2')
        if identity != expected_identity(protocol, identity['simd_backend'], name):
            raise ValueError('SIMD实际后端身份不一致')
        ref = protocol['models'][name]['source']
        portable_model(str(Path(root).resolve()), ref['path'], ref['sha256'])
        return identity
    finally:
        model.close()


def profile_for(time_ms, backend=BACKEND):
    if type(time_ms) is not int or time_ms not in TIMES_MS:
        raise ValueError('SIMD思考时间请选择100、500、1000或3000毫秒')
    return SearchProfile('play', backend, time_ms=time_ms)


def limits_for(time_ms):
    return profile_for(time_ms).limits


def validate_decision(root, protocol, position, decision, limits, identity, name='H0'):
    if not isinstance(decision, dict) or set(decision) != {'result', 'elapsed', 'native_identity'}:
        raise ValueError('SIMD工作进程响应不完整')
    result = decision['result']
    if not isinstance(result, dict) or result.get('completed_depth', 0) <= 0 or result.get('move') is None:
        raise ValueError('本次SIMD思考未完成一层搜索，请重试')
    ref = protocol['models'][name]['source']
    portable = portable_model(str(Path(root).resolve()), ref['path'], ref['sha256'])
    audit_bound(position.to_dict(), decision, limits, portable, identity,
                      512 - len(protocol['unsafe_columns'][name]))
    return result


def choose(root, position, time_ms, identity, cancel=None, *, backend=BACKEND, name='H0'):
    command = [sys.executable, '-B', '-m', 'jungle_nnue.playground_simd', 'worker', str(Path(root).resolve())]
    if backend != BACKEND or name != 'H0':
        command.extend([backend, name])
    started = time.perf_counter()
    try:
        protocol = frozen_binding(root, backend, name)
        if (not isinstance(identity, dict) or identity.get('simd_backend') not in ('avx2', 'scalar')
                or identity != expected_identity(protocol, identity.get('simd_backend'), name)):
            raise ValueError('SIMD会话身份已改变')
        limits = limits_for(time_ms)
        payload = dict(position=position.to_dict(), time_ms=time_ms, native_identity=identity)
        decision = request(command, payload, PROTOCOL_SHA256, time_ms / 1000 + 2, cancel)
        protocol = frozen_binding(root, backend, name)
        result = validate_decision(root, protocol, position, decision, limits, identity, name)
        return result, decision, time.perf_counter() - started
    except BaseException:
        discard_worker(command)
        raise


def worker(root, backend=BACKEND, name='H0'):
    model = None; searcher = None; sequence = 0
    try:
        while True:
            raw = sys.stdin.buffer.readline(MAX_REQUEST+2)
            if not raw:return
            if len(raw)>MAX_REQUEST+1 or not raw.endswith(b'\n'):
                raise ValueError('SIMD请求过大或缺少完整帧')
            envelope = json.loads(raw, parse_constant=invalid_constant)
            if (not isinstance(envelope, dict) or set(envelope) != {'schema','identity','sequence','data'}
                    or envelope['schema'] != SESSION_SCHEMA or envelope['identity'] != PROTOCOL_SHA256
                    or type(envelope['sequence']) is not int or envelope['sequence'] != sequence+1):
                raise ValueError('SIMD会话帧身份或顺序无效')
            sequence = envelope['sequence']; message = envelope['data']
            if not isinstance(message, dict) or set(message) != {'position', 'time_ms', 'native_identity'}:
                raise ValueError('SIMD请求格式无效')
            protocol = frozen_binding(root, backend, name)
            profile = profile_for(message['time_ms'], backend)
            position = Position.from_dict(message['position'])
            if model is None:
                model = evaluator(root, protocol, name);searcher = make_searcher(model,backend)
            identity = searcher.identity
            if identity != message['native_identity'] or identity != expected_identity(protocol, identity['simd_backend'], name):
                raise ValueError('SIMD工作进程身份不一致')
            runner = ModeSearch(profile, searcher, message['native_identity'])
            decision = runner.decide(position)['main']
            # Full portable PV/identity audit remains mandatory in the parent before mutation.
            print(json.dumps(dict(schema=SESSION_SCHEMA, identity=PROTOCOL_SHA256, sequence=sequence, data=decision), allow_nan=False),flush=True)
    finally:
        if model is not None:model.close()


if __name__ == '__main__':
    if len(sys.argv) not in (3, 5) or sys.argv[1] != 'worker':
        raise SystemExit('worker ROOT')
    worker(Path(sys.argv[2]), *sys.argv[3:])
