"""Versioned search purposes. The engine budget and the action policy are separate."""
from dataclasses import asdict, dataclass
import hashlib
import json

SIMD = 'simd-f64'
VECTOR = 'simd-v21'
HASH = 'simd-v23'
WINDOW = 'simd-v23-window'
SIMD_BACKENDS = (SIMD, VECTOR, HASH, WINDOW)
HASH_SHA = '7fee5291ca3652b5181be839b795ea1b51b778aa1ae018dc6218961559b2de19'
WINDOW_SHA = 'f222e64cb709d720ef6689f4c90e247a957970af1a14bc2c44455f1237b2a996'
VECTOR_SHA = '8970e0dd89b5056c85620cf56f9ce57dec92359f1c5f8022296247349188b243'
SCHEMA = 'jungle-search-profile-v1'


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass(frozen=True)
class SearchProfile:
    purpose: str
    backend: str = SIMD
    nodes: int | None = None
    time_ms: int | None = None
    depth: int | None = None
    policy: str = 'best'
    seed: int | None = None

    def __post_init__(self):
        if self.purpose not in ('play', 'collect', 'eval'):
            raise ValueError('unknown search purpose')
        if self.backend not in ('python', *SIMD_BACKENDS):
            raise ValueError('unknown search backend')
        if self.backend == 'python' and self.purpose != 'play':
            raise ValueError('experiment profiles require the SIMD backend')
        budgets = (self.nodes, self.time_ms, self.depth)
        if sum(x is not None for x in budgets) != 1:
            raise ValueError('choose exactly one primary budget')
        if any(type(x) is not int or x <= 0 for x in budgets if x is not None):
            raise ValueError('budget must be a positive integer')
        if self.nodes is not None and (self.purpose == 'play' or self.nodes >= 2**63):
            raise ValueError('node budget is invalid for this profile')
        if self.time_ms is not None and (self.purpose == 'collect' or self.time_ms > 2**31-1):
            raise ValueError('time budget is invalid for this profile')
        if self.depth is not None and (self.backend != 'python' or self.depth not in (2, 4)):
            raise ValueError('only legacy Python play supports fixed depth 2 or 4')
        if self.policy == 'best':
            if self.seed is not None:
                raise ValueError('best move does not use a seed')
        elif self.policy == 'c14-near':
            if self.purpose != 'collect' or self.nodes != 8192 or type(self.seed) is not int or self.seed < 0:
                raise ValueError('c14-near requires collect, 8192 nodes and a nonnegative seed')
        else:
            raise ValueError('unsupported action policy')

    @property
    def limits(self):
        if self.depth is not None:
            return dict(max_depth=self.depth, max_nodes=250000, time_limit=10 if self.depth == 2 else 1)
        if self.nodes is not None:
            return dict(max_depth=64, max_nodes=self.nodes)
        return dict(max_depth=64, max_nodes=2000000, time_limit=self.time_ms / 1000)

    def as_dict(self):
        return dict(schema=SCHEMA, **asdict(self), limits=self.limits)

    @classmethod
    def restore(cls, data):
        if not isinstance(data, dict) or data.get('schema') != SCHEMA:
            raise ValueError('invalid search profile schema')
        try:
            profile = cls(**{k:v for k,v in data.items() if k not in ('schema','limits')})
        except TypeError as exc:
            raise ValueError('invalid search profile fields') from exc
        if digest(profile.as_dict()) != digest(data):
            raise ValueError('search profile changed')
        return profile


def match_binding(black, white, *, revision, rules, previous=None):
    """Bind both seats before scheduling or resuming an experiment."""
    a,b = black.profile, white.profile
    if a.purpose != b.purpose or a.purpose == 'play' or not revision:
        raise ValueError('two experiment profiles and a code revision required')
    if a.purpose == 'eval' and a != b:
        raise ValueError('model evaluation requires identical search settings')
    for key in ('library_sha256','search_abi','simd_backend','history_enabled','den_enabled'):
        if black.identity[key] != white.identity[key]:
            raise ValueError('engine mismatch: '+key)
    body = dict(schema='jungle-search-pair-v1', revision=revision, rules=rules.to_dict(),
                black=black.binding(), white=white.binding())
    result = dict(settings=body, sha256=digest(body))
    if previous is not None and digest(previous) != digest(result):
        raise ValueError('cannot resume with changed settings')
    return result
