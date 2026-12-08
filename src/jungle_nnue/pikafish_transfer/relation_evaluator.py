"""Float64 search evaluator, independently checked by the standard-library loader."""

from ..leaf_transfer_matches import FastEvaluator
from .relation_inference import RelationCPU
from .relations_v3 import extract


class RelationFastEvaluator(FastEvaluator):
    transfer_cpu = RelationCPU
    transfer_extract = staticmethod(extract)
