"""Run the frozen C7 candidate-label and controlled value-training experiment."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from jungle_nnue.c5_collection import run_receipt
from jungle_nnue.c7_labels import labels
from jungle_nnue.data.supervision_study import committed_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('probe', 'labels', 'suite', 'history', 'history-seed', 'followup'))
    arguments = parser.parse_args()
    config = ROOT / 'configs/experiments/rl-c7/terra-h512-v1.json'
    settings = committed_config(ROOT, config)
    if settings['schema'] != 'jungle-c7-candidate-v1':
        raise ValueError('unexpected C7 settings schema')
    base = ROOT / settings['output']
    run = run_receipt(ROOT, base, settings, config)
    if arguments.phase == 'followup':
        from jungle_nnue.c7_rollouts import followup
        result = followup(ROOT, base, settings, run)
    elif arguments.phase in ('history', 'history-seed'):
        from jungle_nnue.c7_pipeline import history
        result = history(ROOT, base, settings, run, config, arguments.phase == 'history-seed')
        result = {k:v for k,v in result.items() if k!='games'}
    elif arguments.phase == 'suite':
        from jungle_nnue.c7_pipeline import run_suite
        result = run_suite(ROOT, base, settings, run, config)
    else:
        result = labels(ROOT, base, settings, run, probe_only=arguments.phase == 'probe')
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
