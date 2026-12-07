"""Run one frozen stage of the BrainKing Terra source-mixture comparison."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "train", "verify", "analyze"))
    parser.add_argument("--protocol", default="configs/experiments/brainking-terra-v1.json")
    args = parser.parse_args()
    from jungle_nnue.brainking_terra_study import preflight, run, verify, analyze
    result = {"preflight": preflight, "train": run, "verify": verify, "analyze": analyze}[args.stage](
        Path(__file__).resolve().parents[1], args.protocol)
    print({k: v for k, v in result.items() if k in ("passed", "elapsed_seconds", "optimization_steps", "training_seconds")})
