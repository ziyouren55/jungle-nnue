#!/usr/bin/env python3
"""Run the frozen WSL pure-versus-mixed PT depth-two matches."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jungle_nnue.wsl_pt_matches import direct

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if direct(ROOT, ROOT / args.config)['complete'] else 2)
