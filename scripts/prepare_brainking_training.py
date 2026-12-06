#!/usr/bin/env python3
"""Prepare grouped BrainKing training and development splits without Torch."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.brainking_training import main

if __name__ == '__main__':
    main()
