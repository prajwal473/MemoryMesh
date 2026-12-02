"""Data models package for MemoryMesh."""

from typing import Any

from app.models.memory import (
    ClaimIntent,
    ExtractedFact,
    ExtractionStatus,
    FactStatus,
    MemoryRecord,
    MemorySource,
    TemporalBound,
    TemporalPrecision,
)

__all__ = [
    "ClaimIntent",
    "ConflictRecord",
    "ConflictStatus",
    "ConflictType",
    "ExtractedFact",
    "ExtractionStatus",
    "FactReference",
    "FactStatus",
    "MemoryRecord",
    "MemorySource",
    "ResolutionAction",
    "ResolutionActor",
    "ResolutionDecision",
    "TemporalBound",
    "TemporalPrecision",
]

_CONFLICT_EXPORTS = {
    "ConflictRecord",
    "ConflictStatus",
    "ConflictType",
    "FactReference",
    "ResolutionAction",
    "ResolutionActor",
    "ResolutionDecision",
}


def __getattr__(name: str) -> Any:
    """Lazily expose conflict models to prevent circular imports with app.temporal."""
    if name in _CONFLICT_EXPORTS:
        from app.models import conflict

        return getattr(conflict, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
