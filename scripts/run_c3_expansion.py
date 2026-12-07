"""Dispatch a frozen PT-Terra-H512 expansion stage."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from jungle_nnue import c3_expansion
from jungle_nnue.c3_rollouts import RULES
from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.supervision_study import committed_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('collect', 'train', 'evaluate', 'recover'))
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    path = ROOT / args.config
    cfg = committed_config(ROOT, path)
    if cfg['schema'] != 'jungle-c3-width-expansion-v1' or cfg['rules'] != RULES:
        raise ValueError('expanded C3 protocol or rules differ')
    if args.phase == 'train':
        from jungle_nnue.c3_training import train_expansion
        result = train_expansion(ROOT, cfg, sha256_file(path))
    elif args.phase == 'collect':
        result = c3_expansion.collect(ROOT, cfg)
    else:
        result = c3_expansion.evaluate(ROOT, cfg, recover=args.phase == 'recover')
    print(json.dumps({key: value for key, value in result.items() if key != 'games'}, ensure_ascii=False))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
