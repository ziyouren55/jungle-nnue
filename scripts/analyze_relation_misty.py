"""Analyze saved verified v3 model games against the fixed Misty tiers."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jungle_nnue.engine.relation_misty import analyze

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/pt-relations-misty-v1.json')
    args = parser.parse_args()
    result = analyze(ROOT, ROOT / args.config)
    print({k: v['overall'] for k, v in result['groups'].items()})
