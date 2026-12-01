"""Memory ingestion service for creating validated MemoryRecord instances."""

from collections.abc import Iterable
from typing import Any

from app.models.memory import (
    ExtractionStatus,
    MemoryRecord,
    MemorySource,
)


class MemoryIngestionService:
    """Service responsible for ingesting raw user text into MemoryRecord objects."""

    def ingest_memory(
        self,
        original_text: str,
        source: MemorySource | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        """Create and validate a MemoryRecord from a single raw input string.

        Args:
            original_text: Verbatim user-provided text to store.
            source: Optional origin channel; defaults to ``MemorySource.USER_INPUT``.
            metadata: Optional key-value metadata to attach to the record.

        Returns:
            A validated ``MemoryRecord`` initialized with ``PENDING`` extraction
            status and an empty ``extracted_facts`` list.

        Raises:
            pydantic.ValidationError: If ``original_text``, ``source``, or
                ``metadata`` fails Pydantic model validation.
        """
        resolved_source = MemorySource.USER_INPUT if source is None else source
        record_metadata = dict(metadata) if metadata is not None else None

        return MemoryRecord(
            original_text=original_text,
            source=resolved_source,
            extracted_facts=[],
            extraction_status=ExtractionStatus.PENDING,
            metadata=record_metadata,
        )

    def ingest_batch(
        self,
        statements: Iterable[str],
        source: MemorySource | None = None,
    ) -> list[MemoryRecord]:
        """Ingest multiple memory statements in order without dropping invalid items.

        Args:
            statements: Iterable of raw user text statements to ingest.
            source: Optional origin channel applied to every record in the batch.

        Returns:
            List of validated ``MemoryRecord`` objects in original input order.

        Raises:
            TypeError: If ``statements`` is a single ``str`` or ``bytes`` object.
            pydantic.ValidationError: If any statement fails Pydantic validation.
        """
        if isinstance(statements, (str, bytes)):
            raise TypeError(
                "statements must be an iterable of strings, not a single str or bytes."
            )

        return [
            self.ingest_memory(original_text=statement, source=source)
            for statement in statements
        ]
