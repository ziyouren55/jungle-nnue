"""Explicit H0 SIMD playground worker; the frozen experiment remains independent."""
import json
from pathlib import Path
import sys
import time

from .engine.native_accumulator import ACC_ABI
from .engine.native_direct_den import DEN_ABI
from .engine.native_history import HISTORY_ABI
from .engine.native_simd import ABI, ALGORITHM, SIMD_ABI, NativeSimdSearcher, audit_simd_native
from .engine.native_terra import NativeEvaluator, digest
from .engine.native_transport import SCHEMA, request
from .engine.rules import Position
from .pikafish_transfer.relation_inference import RelationCPU

BACKEND = 'simd-f64'
PROTOCOL_PATH = 'artifacts/runs/engine-search/simd-v2/protocol.json'
PROTOCOL_SHA256 = '6c2aa67eaae24c46d26dfaa8d58d080ed3f658b061790774537327cd9f0c3409'
REVISION = '470922ebb2b231c9fda9ebfa8013c136113faaee'
H0_SHA256 = 'aa351f251150557940430b02985008196c25fb3817772a05a779dd813ff4ea4d'
TIMES_MS = (100, 500, 1000, 3000)


def read(path):
    return json.loads(path.read_text())


def _frozen_binding(root):
    root = Path(root)
    path = root / PROTOCOL_PATH
    if digest(path.read_bytes()) != PROTOCOL_SHA256:
        raise ValueError('SIMD冻结协议已改变')
    protocol = read(path)
    if protocol['revision'] != REVISION or protocol['models']['H0']['source']['sha256'] != H0_SHA256:
        raise ValueError('SIMD冻结版本或H0权重不一致')
    model = protocol['models']['H0']
    for ref in (protocol['library'], model['source'], model['artifact']):
        if digest((root / ref['path']).read_bytes()) != ref['sha256']:
            raise ValueError('SIMD模型或库文件已改变：' + ref['path'])
    return protocol


def frozen_binding(root):
    try:
        return _frozen_binding(root)
    except OSError as exc:
        raise ValueError('SIMD冻结资产不可读取') from exc


def evaluator(root, protocol):
    ref = protocol['models']['H0']
    return NativeEvaluator(Path(root) / ref['artifact']['path'], Path(root) / protocol['library']['path'],
                           ref['source']['sha256'], ref['artifact']['sha256'])


def expected_identity(protocol, backend):
    ref = protocol['models']['H0']
    mask = bytes(int(j not in protocol['unsafe_columns']['H0']) for j in range(512))
    return dict(abi='jungle-terra-native-f64-v1', source_sha256=ref['source']['sha256'],
                artifact_sha256=ref['artifact']['sha256'], accumulator_abi=ACC_ABI,
                column_mask_sha256=digest(mask), search_abi=ABI, history_abi=HISTORY_ABI,
                history_enabled=True, library_sha256=protocol['library']['sha256'],
                direct_den_abi=DEN_ABI, den_enabled=True, simd_abi=SIMD_ABI, simd_backend=backend)


def validate_backend(root):
    protocol = frozen_binding(root)
    model = evaluator(root, protocol)
    try:
        searcher = NativeSimdSearcher(model)
        identity = searcher.identity
        if identity != expected_identity(protocol, identity['simd_backend']):
            raise ValueError('SIMD实际后端身份不一致')
        return identity
    finally:
        model.close()


def limits_for(time_ms):
    if type(time_ms) is not int or time_ms not in TIMES_MS:
        raise ValueError('SIMD思考时间请选择100、500、1000或3000毫秒')
    return dict(max_depth=64, max_nodes=2000000, time_limit=time_ms / 1000)


def validate_decision(root, protocol, position, decision, limits, identity):
    if not isinstance(decision, dict) or set(decision) != {'result', 'elapsed', 'native_identity'}:
        raise ValueError('SIMD工作进程响应不完整')
    result = decision['result']
    if not isinstance(result, dict) or result.get('completed_depth', 0) <= 0 or result.get('move') is None:
        raise ValueError('本次SIMD思考未完成一层搜索，请重试')
    portable = RelationCPU(read(Path(root) / protocol['models']['H0']['source']['path']))
    audit_simd_native(position.to_dict(), decision, limits, portable, identity,
                      512 - len(protocol['unsafe_columns']['H0']))
    return result


def choose(root, position, time_ms, identity, cancel=None):
    protocol = frozen_binding(root)
    if (not isinstance(identity, dict) or identity.get('simd_backend') not in ('avx2', 'scalar')
            or identity != expected_identity(protocol, identity.get('simd_backend'))):
        raise ValueError('SIMD会话身份已改变')
    limits = limits_for(time_ms)
    payload = dict(position=position.to_dict(), time_ms=time_ms, native_identity=identity)
    started = time.perf_counter()
    decision = request([sys.executable, '-B', '-m', 'jungle_nnue.playground_simd', 'worker', str(Path(root).resolve())],
                       payload, PROTOCOL_SHA256, time_ms / 1000 + 2, cancel)
    protocol = frozen_binding(root)
    result = validate_decision(root, protocol, position, decision, limits, identity)
    return result, decision, time.perf_counter() - started


def worker(root):
    raw = sys.stdin.read(1024 * 1024 + 1)
    if len(raw.encode()) > 1024 * 1024:
        raise ValueError('SIMD请求过大')
    message = json.loads(raw)
    if not isinstance(message, dict) or set(message) != {'position', 'time_ms', 'native_identity'}:
        raise ValueError('SIMD请求格式无效')
    protocol = frozen_binding(root)
    limits = limits_for(message['time_ms'])
    position = Position.from_dict(message['position'])
    model = evaluator(root, protocol)
    try:
        searcher = NativeSimdSearcher(model)
        identity = searcher.identity
        if identity != message['native_identity'] or identity != expected_identity(protocol, identity['simd_backend']):
            raise ValueError('SIMD工作进程身份不一致')
        started = time.perf_counter()
        result = searcher.search(position, **limits).to_dict()
        decision = dict(result=result, elapsed=time.perf_counter() - started, native_identity=identity)
        validate_decision(root, protocol, position, decision, limits, identity)
        print(json.dumps(dict(schema=SCHEMA, identity=PROTOCOL_SHA256, data=decision), allow_nan=False))
    finally:
        model.close()


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != 'worker':
        raise SystemExit('worker ROOT')
    worker(Path(sys.argv[2]))
