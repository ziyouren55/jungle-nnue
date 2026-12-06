#!/usr/bin/env python3
"""Rebuild BrainKing natural histories and publish a macOS registry handoff."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.brainking_prepare import main

if __name__ == '__main__':
    main()
