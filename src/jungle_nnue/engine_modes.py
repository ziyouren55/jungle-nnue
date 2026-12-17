"""Offline SIMD search or a single independently replayed experiment game."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess

from . import playground_simd as assets
from .engine.game import Game, position_hash
from .engine.mode_search import ModeSearch
from .engine.native_simd import NativeSimdSearcher, audit_simd_native
from .engine.profiles import SIMD, SIMD_BACKENDS, SearchProfile, digest, match_binding
from .engine.rules import Move, adjudicate, initial_position, play
from .engine.verification import replay


@contextmanager
def frozen_runner(root, profile, name):
    protocol = assets.frozen_binding(root, profile.backend, name)
    ref = protocol['models'][name]['source']
    portable = assets.portable_model(str(root.resolve()), ref['path'], ref['sha256'])
    model = assets.evaluator(root, protocol, name)
    try:
        runner = ModeSearch(profile, assets.make_searcher(model,profile.backend),
                            assets.expected_identity(protocol, 'avx2', name))
        safe = 512 - len(protocol['unsafe_columns'][name])

        def decide(position, **kwargs):
            decision = runner.decide(position, **kwargs)
            assets.audit_bound(position.to_dict(), decision['main'], profile.limits,
                              portable, runner.identity, safe)
            extra = decision['exploration']
            if extra:
                result = decision['main']['result']
                limits = dict(max_depth=result['completed_depth'] - 1, max_nodes=8192)
                for move, probe in zip((result['move'], extra['alt']), extra['probes'], strict=True):
                    child = play(position, Move(*move))
                    assets.audit_bound(child.to_dict(), probe, limits, portable, runner.identity, safe)
            return decision

        yield runner, decide
    finally:
        model.close()


def run(args):
    root = Path.cwd()
    profile = SearchProfile(args.purpose, args.backend, nodes=args.nodes, time_ms=args.time_ms,
                            policy=args.policy, seed=args.seed)
    if args.white and args.purpose == 'play':
        raise ValueError('paired games require collect or eval')
    if args.policy != 'best' and args.game_id is None:
        raise ValueError('exploration requires --game-id')
    if args.game_id is not None and args.game_id < 0:
        raise ValueError('negative game id')
    game = Game.replay(assets.read(args.opening)) if args.opening else Game(initial_position())
    start = game.position
    if adjudicate(start) is not None:
        raise ValueError('terminal opening')
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    source = Path(__file__).parent
    hashes = {str(p.relative_to(source)): assets.digest(p.read_bytes())
              for p in [Path(__file__), source/'playground_simd.py', *sorted((source/'engine').glob('*.py'))]}
    meta = dict(revision=revision, source_sha256=digest(hashes), game_id=args.game_id,
                opening_sha256=digest(game.to_dict()), start_ply=start.ply)
    with frozen_runner(root, profile, args.model) as (black, choose_black):
        if not args.white:
            decision = choose_black(start, game_id=args.game_id, offset=0)
            return dict(**meta, binding=black.binding(), position=start.to_dict(), decision=decision)
        with frozen_runner(root, profile, args.white) as (white, choose_white):
            pair = match_binding(black, white, revision=revision, rules=start.rules)
            turns = []
            while adjudicate(game.position) is None:
                choose = choose_black if game.position.side == 1 else choose_white
                decision = choose(game.position, game_id=args.game_id, offset=len(turns))
                turns.append(dict(position_sha256=position_hash(game.position), **decision))
                game.push(Move(*decision['move']))
            log = game.to_dict()
            replay(log)
            return dict(**meta, binding=pair, log=log, turns=turns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('purpose', choices=['play', 'collect', 'eval'])
    parser.add_argument('--backend', choices=SIMD_BACKENDS, default=SIMD)
    parser.add_argument('--model', choices=['H0', 'M1'], default='H0')
    parser.add_argument('--white', choices=['H0', 'M1'], help='play full game with --model as black')
    parser.add_argument('--opening', type=Path, help='replayable jungle-game-v1 prefix')
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument('--nodes', type=int)
    budget.add_argument('--time-ms', type=int)
    parser.add_argument('--policy', choices=['best', 'c14-near'], default='best')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--game-id', type=int)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args), allow_nan=False))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
