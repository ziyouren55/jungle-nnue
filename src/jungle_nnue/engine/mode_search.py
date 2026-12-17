"""Bound SIMD search and optional, explicitly seeded collection policy."""
from copy import deepcopy
from time import perf_counter

from .exploration import near_move
from .native_simd import ABI, ALGORITHM
from .profiles import SIMD_BACKENDS, VECTOR, VECTOR_SHA, HASH, HASH_SHA, WINDOW, WINDOW_SHA, SearchProfile
from .rules import adjudicate, legal_moves, Move


class ModeSearch:
    def __init__(self, profile: SearchProfile, searcher, expected_identity):
        if not isinstance(profile, SearchProfile) or profile.backend not in SIMD_BACKENDS:
            raise ValueError('native search requires a SIMD profile')
        if (searcher.identity != expected_identity or expected_identity.get('search_abi') != ABI
                or expected_identity.get('history_enabled') is not True
                or expected_identity.get('den_enabled') is not True):
            raise ValueError('incompatible search identity')
        versions={VECTOR:VECTOR_SHA,HASH:HASH_SHA,WINDOW:WINDOW_SHA}
        sha=expected_identity.get('library_sha256')
        if (profile.backend in versions and sha!=versions[profile.backend]) or (profile.backend not in versions and sha in versions.values()):
            raise ValueError('library does not match search profile')
        if (profile.backend in versions or profile.purpose != 'play') and expected_identity.get('simd_backend') != 'avx2':
            raise ValueError('experiment requires AVX2')
        self._profile = profile
        self._identity = deepcopy(expected_identity)
        self._searcher = searcher

    @property
    def profile(self):
        return self._profile

    @property
    def identity(self):
        return deepcopy(self._identity)

    def binding(self):
        return dict(profile=self.profile.as_dict(), native_identity=self.identity,
                    algorithm=ALGORITHM, precision='Float64', tt_capacity=50000,
                    use_ordering=True, stop_on_forced_loss=True)

    def _evaluate(self, position, limits, cancel):
        if self._searcher.identity != self._identity:
            raise ValueError('backend changed during session')
        if cancel is not None and cancel():
            raise InterruptedError('search cancelled')
        start = perf_counter()
        result = self._searcher.search(position, cancel=cancel, **limits).to_dict()
        elapsed = perf_counter()-start
        if result['stop_reason']=='cancelled' or (cancel is not None and cancel()):
            raise InterruptedError('search cancelled')
        depth = result['completed_depth']
        if (depth <= 0 or depth != len(result['iterations']) or not result['move']
                or result['algorithm'] != ALGORITHM or result['nodes'] > limits['max_nodes']
                or result['stop_reason'] not in ('max_depth','time_budget','node_budget','proven_win','proven_loss')
                or (result['stop_reason']=='time_budget' and 'time_limit' not in limits)
                or any(result[k]!=result['iterations'][-1][k] for k in ('move','value','pv'))
                or Move(*result['move']) not in legal_moves(position)):
            raise ValueError('invalid or incomplete search')
        return dict(result=result, elapsed=elapsed, native_identity=self.identity)

    def decide(self, position, *, game_id=None, offset=None, cancel=None):
        """Offset is in half-moves since the opening. Never overwrite the engine PV."""
        exploring = self.profile.policy=='c14-near'
        if exploring and (type(game_id) is not int or game_id<0 or type(offset) is not int
                          or not 0<=offset<=position.ply):
            raise ValueError('exploration requires game_id and opening-relative offset')
        if adjudicate(position) is not None:
            raise ValueError('terminal position')
        main = self._evaluate(position, self.profile.limits, cancel)
        move,extra = main['result']['move'],{}
        if exploring:
            def probe(pos, limits, index):
                return self._evaluate(pos, limits, cancel)
            move,extra = near_move(position, main['result'], self.profile.seed, game_id, offset, probe)
        return dict(main=main, move=list(move), exploration=extra)
