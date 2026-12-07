#!/usr/bin/env python3
"""Prepare the mixed BrainKing and NPZ CUDA label dataset."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.brainking_restart_training import main

if __name__ == '__main__':
    main()
