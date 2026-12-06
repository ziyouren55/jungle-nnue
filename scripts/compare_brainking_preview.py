#!/usr/bin/env python3
"""Rebuild the sampled 50,000-position index and comparison statistics."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.brainking_preview import main

if __name__ == '__main__':
    main()
