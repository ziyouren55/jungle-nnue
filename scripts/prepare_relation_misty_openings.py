"""Extend metadata-only opening exclusions for the small v3 Misty comparison."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jungle_nnue.data.supervision_study import committed_config
from jungle_nnue.engine.relation_misty import prepare_exclusions

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/relation-misty-exclusions-v1.json')
    args = parser.parse_args()
    result = prepare_exclusions(ROOT, committed_config(ROOT, ROOT / args.config))
    print({k: result[k] for k in ('additional_games_read', 'additional_nonpublic_states_read')})
