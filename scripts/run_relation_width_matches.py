"""Prepare, run and summarize frozen H512 relation comparisons."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "direct", "direct-analyze",
                        "misty-probe", "misty-matches", "misty-verify", "misty-analyze"))
    parser.add_argument("--protocol", default="configs/experiments/pt-relation-width-v1.json")
    parser.add_argument("--compiler", default="rustc")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    protocol = root / args.protocol
    from jungle_nnue.relation_width_matches import prepare, direct, analyze_direct, analyze_misty
    if args.stage in ("misty-probe", "misty-matches", "misty-verify"):
        from jungle_nnue.engine.misty_match_experiment import run
        result = run(root, protocol, args.stage.removeprefix("misty-"), args.compiler)
    else:
        result = {"prepare": prepare, "direct": direct, "direct-analyze": analyze_direct,
                  "misty-analyze": analyze_misty}[args.stage](root, protocol)
    print({k: v for k, v in result.items() if k in ("passed", "complete", "games",
          "models_bound", "seconds", "nodes", "match_seconds", "verified_saved_records")})
