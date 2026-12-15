"""Replay frozen E2b confirmation; compare summary payload after checksum validation."""
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    frozen = root / 'artifacts/worktrees/wsl-engine-e2b-confirm'
    if not frozen.is_dir():
        raise ValueError('frozen confirmation worktree is missing')
    sys.path.insert(0, str(frozen / 'src'))
    from jungle_nnue.engine_acc_confirm import Confirmation

    class FrozenVerification(Confirmation):
        def load_record(self, path, identity):
            item = super().load_record(path, identity)
            if path.name == 'summary.json':
                return {k: v for k, v in item.items() if k not in ('identity', 'check')}
            return item

    FrozenVerification().verify()


if __name__ == '__main__':
    main()
