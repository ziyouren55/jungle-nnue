"""Portable relation-v3 inference for exported weights."""

from . import relations_v3 as features
from .inference import TransferCPU

MODEL_SCHEMA = "jungle-pikafish-relation-granularity-float-json-v3"


class RelationCPU(TransferCPU):
    model_schema = MODEL_SCHEMA
    feature_schema = features.FEATURE_SCHEMA
    spec_validator = staticmethod(features.validate_spec)
    dimensions = staticmethod(features.dimensions)
    table = staticmethod(lambda spec: features.table(spec["mode"]))
    extract = staticmethod(features.extract)

    def __init__(self, document):
        super().__init__(document)
        if document.get("encoding") != self.table(self.spec).contract:
            raise ValueError("relation-v3 encoding contract differs")
