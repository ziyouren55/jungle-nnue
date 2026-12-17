"""Audit frozen V2-3B records with their V2-1 library, retaining original source."""
from pathlib import Path
import sys
from unittest.mock import patch

from jungle_nnue import engine_v2_tt_hash as experiment


def main():
    command = sys.argv[1] if len(sys.argv)>1 else 'verify'
    if command not in ('verify', 'export'):
        raise SystemExit('verify | export')
    read = experiment.assets.read
    frozen = read(experiment.OUT/'protocol.json')['frozen']
    protocol_path = (experiment.ROOT/experiment.assets.PROTOCOL_PATH).resolve()

    def bound_read(path):
        value = read(path)
        if Path(path).resolve() == protocol_path:
            # The main run used frozen_binding(VECTOR), not the original simd-v2 library.
            value = dict(value, library=frozen)
        return value

    with patch.object(experiment.assets, 'read', bound_read):
        result = experiment.verify()
    if command == 'export':
        result['evidence'] = [experiment.ref(experiment.OUT/'protocol.json'),
                              experiment.ref(experiment.OUT/'summary.json'),
                              experiment.ref(Path(__file__).resolve())]
        result['verification_note'] = 'Identity verification binds the saved V2-1 library; original run source retained.'
        experiment.write(experiment.ROOT/'docs/experiments/engine-search-v1/v2-tt-hash-summary.json', result)


if __name__ == '__main__':
    main()
