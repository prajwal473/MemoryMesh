"""Unit tests for the MemoryMesh MemoryIngestionService."""

from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest
from pydantic import ValidationError

from app.memory.ingestion import MemoryIngestionService
from app.models.memory import ExtractionStatus, MemoryRecord, MemorySource


@pytest.fixture
def service() -> MemoryIngestionService:
    """Provide a fresh MemoryIngestionService instance for each test."""
    return MemoryIngestionService()


def test_successful_single_memory_ingestion(service: MemoryIngestionService) -> None:
    """ingest_memory returns a valid MemoryRecord for valid user text."""
    record = service.ingest_memory("I moved to Seattle in January 2026.")

    assert isinstance(record, MemoryRecord)
    assert record.original_text == "I moved to Seattle in January 2026."
    assert record.source is MemorySource.USER_INPUT
    assert record.extraction_status is ExtractionStatus.PENDING
    assert record.extracted_facts == []


@pytest.mark.parametrize(
    ("source_arg", "expected_source"),
    [
        (None, MemorySource.USER_INPUT),
        (MemorySource.USER_INPUT, MemorySource.USER_INPUT),
        (MemorySource.CONVERSATION, MemorySource.CONVERSATION),
        (MemorySource.DOCUMENT, MemorySource.DOCUMENT),
        (MemorySource.SYSTEM, MemorySource.SYSTEM),
        (MemorySource.IMPORT, MemorySource.IMPORT),
    ],
)
def test_correct_source_assignment(
    service: MemoryIngestionService,
    source_arg: MemorySource | None,
    expected_source: MemorySource,
) -> None:
    """ingest_memory assigns the provided source or defaults to USER_INPUT."""
    record = service.ingest_memory("User prefers dark mode.", source=source_arg)

    assert record.source is expected_source


def test_invalid_source_rejected(service: MemoryIngestionService) -> None:
    """Invalid source values raise a Pydantic ValidationError."""
    with pytest.raises(ValidationError):
        service.ingest_memory("User prefers dark mode.", source="invalid_source")  # type: ignore[arg-type]


def test_original_text_preservation(service: MemoryIngestionService) -> None:
    """ingest_memory preserves leading/trailing whitespace, casing, and newlines."""
    raw_input = "  I'm allergic to SHELLFISH — updated 2026!\n"

    record = service.ingest_memory(raw_input)

    assert record.original_text == raw_input


def test_unique_uuid_generation(service: MemoryIngestionService) -> None:
    """Each ingested memory receives a distinct UUID."""
    first = service.ingest_memory("First memory statement.")
    second = service.ingest_memory("Second memory statement.")

    assert isinstance(first.id, UUID)
    assert isinstance(second.id, UUID)
    assert first.id != second.id


def test_timezone_aware_timestamp_generation(service: MemoryIngestionService) -> None:
    """ingest_memory generates a timezone-aware UTC creation timestamp."""
    before = datetime.now(timezone.utc)
    record = service.ingest_memory("I drink black coffee.")
    after = datetime.now(timezone.utc)

    assert record.created_at.tzinfo is not None
    assert record.created_at.utcoffset() == timedelta(0)
    assert before <= record.created_at <= after


def test_pending_extraction_status_and_empty_facts(
    service: MemoryIngestionService,
) -> None:
    """New memories start with PENDING extraction_status and empty extracted_facts."""
    first = service.ingest_memory("Statement A.")
    second = service.ingest_memory("Statement B.")

    assert first.extraction_status is ExtractionStatus.PENDING
    assert second.extraction_status is ExtractionStatus.PENDING
    assert first.extracted_facts == []
    assert second.extracted_facts == []
    assert first.extracted_facts is not second.extracted_facts


def test_successful_batch_ingestion_and_order_preservation(
    service: MemoryIngestionService,
) -> None:
    """ingest_batch creates one MemoryRecord per statement in the input order."""
    statements = [
        "I live in Austin.",
        "I work as a backend engineer.",
        "I adopted a dog named Pixel.",
    ]

    records = service.ingest_batch(statements, source=MemorySource.CONVERSATION)

    assert len(records) == 3
    assert [record.original_text for record in records] == statements
    assert all(record.source is MemorySource.CONVERSATION for record in records)
    assert all(
        record.extraction_status is ExtractionStatus.PENDING for record in records
    )
    assert all(record.extracted_facts == [] for record in records)
    assert len({record.id for record in records}) == 3


def test_empty_batch_returns_empty_list(service: MemoryIngestionService) -> None:
    """ingest_batch returns an empty list when given an empty sequence."""
    assert service.ingest_batch([]) == []


@pytest.mark.parametrize("invalid_text", ["", " ", "\t\n  "])
def test_invalid_empty_input_rejection(
    service: MemoryIngestionService,
    invalid_text: str,
) -> None:
    """Empty or whitespace-only single inputs raise a Pydantic ValidationError."""
    with pytest.raises(ValidationError):
        service.ingest_memory(invalid_text)


@pytest.mark.parametrize(
    "statements",
    [
        [""],
        ["Valid first statement.", "   "],
        ["Valid first statement.", "\n\t", "Valid third statement."],
    ],
)
def test_invalid_batch_item_rejection(
    service: MemoryIngestionService,
    statements: list[str],
) -> None:
    """ingest_batch raises ValidationError instead of silently dropping empty items."""
    with pytest.raises(ValidationError):
        service.ingest_batch(statements)


def test_batch_rejects_single_string_argument(
    service: MemoryIngestionService,
) -> None:
    """Passing a bare string instead of an iterable of statements raises TypeError."""
    with pytest.raises(TypeError):
        service.ingest_batch("Not a list of statements.")  # type: ignore[arg-type]


def test_independent_records_for_repeated_statements(
    service: MemoryIngestionService,
) -> None:
    """Repeated identical statements produce independent MemoryRecord instances."""
    statement = "I prefer TypeScript over JavaScript."

    single_a = service.ingest_memory(statement)
    single_b = service.ingest_memory(statement)
    batch_records = service.ingest_batch([statement, statement])

    all_records = [single_a, single_b, *batch_records]
    assert len(all_records) == 4
    assert all(record.original_text == statement for record in all_records)
    assert len({record.id for record in all_records}) == 4
    assert batch_records[0].extracted_facts is not batch_records[1].extracted_facts
