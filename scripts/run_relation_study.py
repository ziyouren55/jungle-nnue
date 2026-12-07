"""Run one committed stage of the bounded relation-granularity study."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "train", "verify", "analyze", "matches"))
    parser.add_argument("--protocol", default="configs/experiments/pt-relation-study-v1.json")
    args = parser.parse_args()
    from jungle_nnue.relation_study import preflight, run
    from jungle_nnue.relation_study_evaluation import verify, analyze, matches
    result = {"preflight": preflight, "train": run, "verify": verify,
              "analyze": analyze, "matches": matches}[args.stage](Path(__file__).resolve().parents[1], args.protocol)
    print({k: v for k, v in result.items() if k in ("passed", "elapsed_seconds", "complete_games", "optimization_steps")})
