"""Manual, read-only path selection on an archived benchmark position."""
import argparse
import json
from pathlib import Path

from .benchmark import LABELS, N, Position, engine, read, signature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--model', choices=LABELS, required=True)
    parser.add_argument('--path', choices=('A', 'B'), default='A')
    parser.add_argument('--index', type=int, choices=range(N), metavar='INDEX', required=True)
    parser.add_argument('--nodes', type=int, default=8192)
    args = parser.parse_args()
    plan = read(args.folder/'plan.json')
    row, = [r for r in plan['roots'] if r['index'] == args.index]
    eng = engine(plan, args.model, args.path)
    try:
        data = eng.search(Position.from_dict(row['pos']), max_nodes=args.nodes).to_dict()
        print(json.dumps(dict(path=args.path, model=args.model, index=row['index'],
                              family=row['family'], identity=eng.identity,
                              signature=signature(data), result=data), indent=2))
    finally:
        eng.evaluator.close()


if __name__ == '__main__':
    main()
