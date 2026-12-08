"""Run or recover the frozen C3A E0 screening schedule."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from jungle_nnue.c3a_e0 import evaluate
from jungle_nnue.data.supervision_study import committed_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--recover', action='store_true')
    args = parser.parse_args()
    cfg = committed_config(ROOT, ROOT / args.config)
    result = evaluate(ROOT, cfg, recover=args.recover)
    print(json.dumps({key: value for key, value in result.items() if key != 'games'}, ensure_ascii=False))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
