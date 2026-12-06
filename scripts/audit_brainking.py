#!/usr/bin/env python3
"""Audit locally held BrainKing games without labels, networking or training."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.brainking_audit import main

if __name__ == '__main__':
    main()
