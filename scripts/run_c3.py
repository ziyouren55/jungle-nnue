"""Run one frozen stage of the C3 value self-play pilot."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from jungle_nnue import c3_rollouts
from jungle_nnue.data.development import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke', 'collect', 'train', 'evaluate', 'recover-evaluation'))
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    path = args.config if args.config.is_absolute() else ROOT / args.config
    recovery = path if args.phase == 'recover-evaluation' else None
    if recovery is not None:
        from jungle_nnue.data.supervision_study import committed_config
        from jungle_nnue.restart_matches import _binding
        path = _binding(ROOT, committed_config(ROOT, recovery)['original_config'])
    cfg = c3_rollouts.protocol(ROOT, path)
    if args.phase == 'train':
        from jungle_nnue.c3_training import train
        result = train(ROOT, cfg, sha256_file(path))
    elif args.phase in ('evaluate', 'recover-evaluation'):
        from jungle_nnue.c3_evaluation import evaluate
        result = evaluate(ROOT, cfg, recovery)
    else:
        result = getattr(c3_rollouts, args.phase)(ROOT, cfg)
    print(json.dumps({key: value for key, value in result.items() if key != 'games'}, ensure_ascii=False))
    return 0 if result.get('passed', result.get('selected_nodes') is not None) else 2


if __name__ == '__main__':
    raise SystemExit(main())
