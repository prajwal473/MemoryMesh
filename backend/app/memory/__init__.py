"""Memory management package for MemoryMesh."""

from typing import Any

from app.memory.ingestion import MemoryIngestionService

__all__ = [
    "FactExtractionAuthError",
    "FactExtractionConfigError",
    "FactExtractionError",
    "FactExtractionNetworkError",
    "FactExtractionRateLimitError",
    "FactExtractionResponseError",
    "FactExtractionServerError",
    "FactExtractionService",
    "MemoryIngestionService",
]

_EXTRACTION_EXPORTS = {
    "FactExtractionAuthError",
    "FactExtractionConfigError",
    "FactExtractionError",
    "FactExtractionNetworkError",
    "FactExtractionRateLimitError",
    "FactExtractionResponseError",
    "FactExtractionServerError",
    "FactExtractionService",
}


def __getattr__(name: str) -> Any:
    """Lazily expose extraction symbols so ingestion imports do not load Gemini."""
    if name in _EXTRACTION_EXPORTS:
        from app.memory import extraction

        return getattr(extraction, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
