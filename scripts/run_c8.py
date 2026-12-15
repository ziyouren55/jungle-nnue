"""Run a committed C8 experimental phase."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

from jungle_nnue.c5_collection import run_receipt
from jungle_nnue.c8_rollouts import main_collection, probe
from jungle_nnue.data.supervision_study import committed_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('collect','suite'))
    args = parser.parse_args()
    config = ROOT/'configs/experiments/rl-c8/terra-h512-v1.json'
    cfg = committed_config(ROOT,config)
    base = ROOT/cfg['output']
    run = run_receipt(ROOT,base,cfg,config)
    if args.phase=='collect':
        result = probe(ROOT,base,cfg,run)
        if result['passed']:
            result = main_collection(ROOT,base,cfg,run)
    else:
        from jungle_nnue.c8_pipeline import suite
        result = suite(ROOT,base,cfg,run,config)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return 0 if result['passed'] else 2


if __name__=='__main__':
    raise SystemExit(main())
