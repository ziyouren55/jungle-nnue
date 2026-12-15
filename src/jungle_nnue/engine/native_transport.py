"""Bounded JSON worker calls: crashes, cancellation and hard deadlines are faults."""
import json
import math
import subprocess
import time

SCHEMA = 'jungle-native-worker-v1'


def request(command, payload, identity, timeout, cancel=None):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('worker timeout must be finite and positive')
    data = json.dumps(payload, allow_nan=False)
    if len(data.encode()) > 1024 * 1024:
        raise ValueError('oversized worker request')
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + timeout
    try:
        while True:
            if cancel is not None and cancel():
                raise InterruptedError('worker cancelled')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('native worker hard timeout')
            try:
                output, error = process.communicate(data, timeout=min(.1,remaining))
                break
            except subprocess.TimeoutExpired:
                data = None
        if process.returncode:
            raise RuntimeError(f'worker exited {process.returncode}: {error[-500:]}')
        if len(output.encode()) > 16 * 1024 * 1024:
            raise ValueError('oversized worker response')
        def invalid_constant(_):
            raise ValueError('nonfinite worker JSON')
        result = json.loads(output, parse_constant=invalid_constant)
        if (not isinstance(result,dict) or set(result) != {'schema','identity','data'}
                or result['schema'] != SCHEMA or result['identity'] != identity):
            raise ValueError('unknown worker identity or response')
        return result['data']
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
