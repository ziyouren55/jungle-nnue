"""Run one frozen phase of the C4 self-play study."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from jungle_nnue.c4_audit import audit, search_study
from jungle_nnue.data.supervision_study import committed_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('phase', choices=('audit', 'search', 'train', 'evaluate'))
    args = parser.parse_args()
    cfg = committed_config(ROOT, ROOT / args.config)
    if cfg['schema'] != 'jungle-c4-sampling-v1':
        raise ValueError('invalid C4 configuration')
    output = ROOT / cfg['output']
    folder = output / args.phase
    folder.mkdir(parents=True, exist_ok=True)
    (output / 'audit').mkdir(exist_ok=True)
    evidence = audit(ROOT, cfg, output / 'audit')
    if args.phase == 'audit':
        result = evidence
    elif args.phase == 'search':
        result = search_study(ROOT, cfg, folder, evidence)
    elif args.phase == 'train':
        from jungle_nnue.c4_training import train
        if not json.loads((output / 'search/result.json').read_text())['passed']:
            raise ValueError('C4 train requires a verified search diagnostic')
        result = train(ROOT, cfg, output, evidence, ROOT / args.config)
    else:
        from jungle_nnue.c4_evaluation import evaluation
        result = evaluation(ROOT, cfg, output)
    print(json.dumps({key: value for key, value in result.items() if key not in ('legacy', 'splits', 'arms', 'games')}))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
