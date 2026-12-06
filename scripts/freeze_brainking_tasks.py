#!/usr/bin/env python3
"""Publish standard teacher tasks for BrainKing candidates cleared by the sealed registry."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.brainking_prepare import freeze_tasks

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze_tasks(args.pack, args.receipt, args.output), ensure_ascii=False, indent=2))
