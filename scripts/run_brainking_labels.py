#!/usr/bin/env python3
"""WSL entry point for the frozen BrainKing labeling checkout."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / 'artifacts/worktrees/brainking-labeling/scripts/run_brainking_labels.py'

if __name__ == '__main__':
    if FROZEN.is_file():
        os.execv(sys.executable, [sys.executable, '-B', str(FROZEN), *sys.argv[1:]])
    sys.path.insert(0, str(ROOT / 'src'))
    from jungle_nnue.data.brainking_label_production import main

    raise SystemExit(main())
