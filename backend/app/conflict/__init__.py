"""Conflict detection and predicate registry package for MemoryMesh."""

from app.conflict.detector import (
    ConflictDetectionService,
    RetractionScope,
    classify_retraction_scope,
    fact_reference_to_extracted_fact,
    normalize_fact_value,
    normalize_subject_key,
)
from app.conflict.registry import (
    DEFAULT_PREDICATE_REGISTRY,
    PredicateCardinality,
    PredicateRegistry,
    PredicateSpec,
    normalize_predicate_key,
)

__all__ = [
    "ConflictDetectionService",
    "DEFAULT_PREDICATE_REGISTRY",
    "PredicateCardinality",
    "PredicateRegistry",
    "PredicateSpec",
    "RetractionScope",
    "classify_retraction_scope",
    "fact_reference_to_extracted_fact",
    "normalize_fact_value",
    "normalize_predicate_key",
    "normalize_subject_key",
]
