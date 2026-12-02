"""Unit tests for MemoryMesh foundational memory and fact models."""

from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest
from pydantic import ValidationError

from app.models import (
    ClaimIntent,
    ExtractedFact,
    ExtractionStatus,
    FactStatus,
    MemoryRecord,
    MemorySource,
    TemporalBound,
    TemporalPrecision,
)


def test_successful_memory_creation() -> None:
    """MemoryRecord stores explicit fields, enums, and metadata cleanly."""
    created_at = datetime(2026, 6, 15, 10, 30, tzinfo=timezone.utc)
    fact = ExtractedFact(
        subject="user",
        predicate="lives_in",
        value="Seattle",
        confidence=0.95,
    )

    record = MemoryRecord(
        original_text="I moved to Seattle last summer.",
        created_at=created_at,
        source=MemorySource.CONVERSATION,
        extracted_facts=[fact],
        extraction_status=ExtractionStatus.COMPLETED,
        metadata={"session_id": "sess-123", "turn": 4},
    )

    assert isinstance(record.id, UUID)
    assert record.original_text == "I moved to Seattle last summer."
    assert record.created_at == created_at
    assert record.source is MemorySource.CONVERSATION
    assert len(record.extracted_facts) == 1
    assert record.extracted_facts[0].value == "Seattle"
    assert record.extraction_status is ExtractionStatus.COMPLETED
    assert record.metadata == {"session_id": "sess-123", "turn": 4}


def test_successful_fact_creation() -> None:
    """ExtractedFact accepts valid triple, temporal interval, confidence, and evidence."""
    valid_from = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    valid_until = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)

    fact = ExtractedFact(
        subject="user",
        predicate="employed_at",
        value="Acme Corp",
        valid_from=valid_from,
        valid_until=valid_until,
        confidence=0.85,
        status=FactStatus.SUPERSEDED,
        evidence="I worked at Acme Corp throughout 2025.",
    )

    assert isinstance(fact.id, UUID)
    assert fact.subject == "user"
    assert fact.predicate == "employed_at"
    assert fact.value == "Acme Corp"
    assert fact.valid_from == valid_from
    assert fact.valid_until == valid_until
    assert fact.confidence == 0.85
    assert fact.status is FactStatus.SUPERSEDED
    assert fact.evidence == "I worked at Acme Corp throughout 2025."


@pytest.mark.parametrize("boundary_confidence", [0.0, 1.0])
def test_fact_accepts_boundary_confidences(boundary_confidence: float) -> None:
    """Confidence values of exactly 0.0 and 1.0 are valid."""
    fact = ExtractedFact(
        subject="user",
        predicate="prefers_language",
        value="Python",
        confidence=boundary_confidence,
    )

    assert fact.confidence == boundary_confidence


def test_default_uuid_and_timestamp_generation() -> None:
    """MemoryRecord and ExtractedFact generate unique UUIDs and UTC timestamps by default."""
    before = datetime.now(timezone.utc)
    first_record = MemoryRecord(original_text="First memory.")
    second_record = MemoryRecord(original_text="Second memory.")
    after = datetime.now(timezone.utc)

    first_fact = ExtractedFact(subject="user", predicate="likes", value="coffee")
    second_fact = ExtractedFact(subject="user", predicate="likes", value="tea")

    assert isinstance(first_record.id, UUID)
    assert isinstance(second_record.id, UUID)
    assert first_record.id != second_record.id

    assert isinstance(first_fact.id, UUID)
    assert isinstance(second_fact.id, UUID)
    assert first_fact.id != second_fact.id

    assert first_record.created_at.tzinfo is not None
    assert first_record.created_at.utcoffset() == timedelta(0)
    assert before <= first_record.created_at <= after

    assert first_record.source is MemorySource.USER_INPUT
    assert first_record.extraction_status is ExtractionStatus.PENDING
    assert first_record.extracted_facts == []
    assert first_record.extracted_facts is not second_record.extracted_facts
    assert first_record.metadata is None

    assert first_fact.confidence == 1.0
    assert first_fact.status is FactStatus.ACTIVE


@pytest.mark.parametrize("empty_text", ["", " ", "\t\n  "])
def test_empty_original_text_rejected(empty_text: str) -> None:
    """Empty or whitespace-only original_text raises a ValidationError."""
    with pytest.raises(ValidationError):
        MemoryRecord(original_text=empty_text)


@pytest.mark.parametrize("field_name", ["subject", "predicate", "value"])
@pytest.mark.parametrize("empty_value", ["", "   ", "\n\t"])
def test_empty_fact_fields_rejected(field_name: str, empty_value: str) -> None:
    """Subject, predicate, and value cannot be empty or whitespace-only."""
    payload = {
        "subject": "user",
        "predicate": "favorite_color",
        "value": "blue",
        field_name: empty_value,
    }

    with pytest.raises(ValidationError):
        ExtractedFact(**payload)


@pytest.mark.parametrize(
    "invalid_confidence",
    [-0.01, -1.0, 1.01, 2.5, float("nan"), float("inf"), float("-inf")],
)
def test_invalid_confidence_rejected(invalid_confidence: float) -> None:
    """Confidence scores outside [0, 1] or non-finite values are rejected."""
    with pytest.raises(ValidationError):
        ExtractedFact(
            subject="user",
            predicate="lives_in",
            value="Boston",
            confidence=invalid_confidence,
        )


def test_invalid_temporal_interval_rejected() -> None:
    """valid_until earlier than or equal to valid_from is rejected."""
    start = datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc)
    earlier = datetime(2026, 4, 1, 12, 0, tzinfo=timezone.utc)

    with pytest.raises(ValidationError):
        ExtractedFact(
            subject="user",
            predicate="lives_in",
            value="Austin",
            valid_from=start,
            valid_until=earlier,
        )

    with pytest.raises(ValidationError):
        ExtractedFact(
            subject="user",
            predicate="lives_in",
            value="Austin",
            valid_from=start,
            valid_until=start,
        )


def test_naive_datetimes_rejected() -> None:
    """Timezone-naive datetimes are rejected across memory and fact models."""
    naive_dt = datetime(2026, 5, 1, 12, 0)
    aware_dt = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)

    with pytest.raises(ValidationError):
        MemoryRecord(original_text="Timezone test", created_at=naive_dt)

    with pytest.raises(ValidationError):
        MemoryRecord(original_text="Timezone test", created_at="2026-05-01T12:00:00")

    with pytest.raises(ValidationError):
        ExtractedFact(
            subject="user",
            predicate="role",
            value="engineer",
            valid_from=naive_dt,
        )

    with pytest.raises(ValidationError):
        ExtractedFact(
            subject="user",
            predicate="role",
            value="engineer",
            valid_from=aware_dt,
            valid_until=naive_dt,
        )


def test_temporal_interval_compares_different_timezones() -> None:
    """Temporal validation compares instants across distinct timezone offsets."""
    ist = timezone(timedelta(hours=5, minutes=30))
    valid_from = datetime(2026, 5, 1, 10, 0, tzinfo=ist)  # 04:30 UTC
    earlier_utc = datetime(2026, 5, 1, 4, 0, tzinfo=timezone.utc)
    later_utc = datetime(2026, 5, 1, 5, 0, tzinfo=timezone.utc)

    with pytest.raises(ValidationError):
        ExtractedFact(
            subject="user",
            predicate="location",
            value="Mumbai",
            valid_from=valid_from,
            valid_until=earlier_utc,
        )

    fact = ExtractedFact(
        subject="user",
        predicate="location",
        value="Mumbai",
        valid_from=valid_from,
        valid_until=later_utc,
    )
    assert fact.valid_until is not None


def test_multiple_facts_belonging_to_one_memory() -> None:
    """A single MemoryRecord can hold multiple distinct ExtractedFact objects."""
    facts = [
        ExtractedFact(subject="user", predicate="name", value="Alex", confidence=0.99),
        ExtractedFact(subject="user", predicate="lives_in", value="Denver", confidence=0.9),
        ExtractedFact(
            subject="user",
            predicate="allergic_to",
            value="peanuts",
            confidence=0.98,
        ),
    ]

    record = MemoryRecord(
        original_text="My name is Alex, I live in Denver, and I am allergic to peanuts.",
        extracted_facts=facts,
        extraction_status=ExtractionStatus.COMPLETED,
    )

    assert len(record.extracted_facts) == 3
    assert [f.predicate for f in record.extracted_facts] == [
        "name",
        "lives_in",
        "allergic_to",
    ]
    assert len({f.id for f in record.extracted_facts}) == 3


def test_preservation_of_original_user_text() -> None:
    """MemoryRecord preserves original_text verbatim without stripping or normalization."""
    verbatim_text = "  Actually, I'm vegetarian NOW — stopped eating meat in 2024!\n"
    fact = ExtractedFact(
        subject=" user ",
        predicate=" diet ",
        value=" vegetarian ",
        evidence=verbatim_text,
    )

    record = MemoryRecord(
        original_text=verbatim_text,
        extracted_facts=[fact],
    )

    assert record.original_text == verbatim_text
    assert record.extracted_facts[0].subject == "user"
    assert record.extracted_facts[0].predicate == "diet"
    assert record.extracted_facts[0].value == "vegetarian"


def test_original_text_is_immutable_after_creation() -> None:
    """Assigning a new value to original_text after creation raises ValidationError."""
    record = MemoryRecord(original_text="I work at Acme Corp.")

    with pytest.raises(ValidationError):
        record.original_text = "I work at Globex Corp."

    assert record.original_text == "I work at Acme Corp."


def test_tentative_fact_status_and_temporal_bound_validation() -> None:
    """FactStatus.TENTATIVE and precision-aware TemporalBound enforce invariants."""
    month_bound = TemporalBound(
        raw_expression="2026-03",
        precision=TemporalPrecision.MONTH,
        earliest=datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc),
        latest=datetime(2026, 3, 31, 23, 59, 59, tzinfo=timezone.utc),
    )
    fact = ExtractedFact(
        subject="user",
        predicate="potential_location",
        value="Delhi",
        temporal_start=month_bound,
        confidence=0.4,
        status=FactStatus.TENTATIVE,
    )
    assert fact.status is FactStatus.TENTATIVE
    assert fact.temporal_start is not None
    assert fact.temporal_start.asserted_date is None

    with pytest.raises(ValidationError):
        TemporalBound(
            raw_expression="2026-03",
            precision=TemporalPrecision.MONTH,
            asserted_date=datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc),
        )

    with pytest.raises(ValidationError):
        TemporalBound(
            raw_expression="2026-03",
            precision=TemporalPrecision.MONTH,
            earliest=datetime(2026, 3, 31, 0, 0, tzinfo=timezone.utc),
            latest=datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc),
        )


def test_claim_intent_defaults_and_invariants() -> None:
    """ExtractedFact defaults intent to ASSERT and rejects invalid intent/status pairs."""
    default_fact = ExtractedFact(subject="user", predicate="employer", value="Google")
    assert default_fact.intent is ClaimIntent.ASSERT
    assert default_fact.status is FactStatus.ACTIVE

    terminated = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        intent=ClaimIntent.TERMINATE,
        status=FactStatus.EXPIRED,
    )
    assert terminated.intent is ClaimIntent.TERMINATE

    retracted = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        intent=ClaimIntent.RETRACT,
        status=FactStatus.RETRACTED,
    )
    assert retracted.intent is ClaimIntent.RETRACT

    for bad_status in (FactStatus.ACTIVE, FactStatus.RETRACTED, FactStatus.TENTATIVE):
        with pytest.raises(ValidationError):
            ExtractedFact(
                subject="user",
                predicate="employer",
                value="Google",
                intent=ClaimIntent.TERMINATE,
                status=bad_status,
            )

    for bad_status in (
        FactStatus.ACTIVE,
        FactStatus.EXPIRED,
        FactStatus.SUPERSEDED,
        FactStatus.TENTATIVE,
    ):
        with pytest.raises(ValidationError):
            ExtractedFact(
                subject="user",
                predicate="employer",
                value="Google",
                intent=ClaimIntent.RETRACT,
                status=bad_status,
            )


def test_temporal_bound_precision_and_cross_field_consistency() -> None:
    """TemporalBound and ExtractedFact enforce precision, full-unit, and cross-field rules."""
    dt_mar_15 = datetime(2026, 3, 15, 0, 0, tzinfo=timezone.utc)
    dt_apr_1 = datetime(2026, 4, 1, 0, 0, tzinfo=timezone.utc)
    march_bound = TemporalBound(
        raw_expression="2026-03",
        precision=TemporalPrecision.MONTH,
        earliest=datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc),
        latest=datetime(2026, 3, 31, 23, 59, 59, tzinfo=timezone.utc),
    )

    with pytest.raises(ValidationError):
        TemporalBound(precision=TemporalPrecision.UNKNOWN, earliest=dt_mar_15)

    with pytest.raises(ValidationError):
        TemporalBound(precision=TemporalPrecision.MONTH)

    with pytest.raises(ValidationError):
        TemporalBound(
            precision=TemporalPrecision.EXACT,
            asserted_date=dt_mar_15,
            covers_full_unit=True,
        )

    # Cross-field ordering conflicts rejected
    with pytest.raises(ValidationError):
        ExtractedFact(
            subject="user",
            predicate="location",
            value="Mumbai",
            valid_from=dt_apr_1,
            temporal_end=march_bound,
        )

    with pytest.raises(ValidationError):
        ExtractedFact(
            subject="user",
            predicate="location",
            value="Mumbai",
            temporal_start=march_bound,
            valid_until=datetime(2026, 2, 1, tzinfo=timezone.utc),
        )

    # Exact valid_from conflicts with non-EXACT temporal_start
    with pytest.raises(ValidationError):
        ExtractedFact(
            subject="user",
            predicate="location",
            value="Mumbai",
            valid_from=dt_mar_15,
            temporal_start=march_bound,
        )

    # Assignment mutation of valid_from cannot silently diverge from temporal_start
    exact_bound = TemporalBound(
        raw_expression="2026-03-15",
        precision=TemporalPrecision.EXACT,
        asserted_date=dt_mar_15,
        earliest=dt_mar_15,
        latest=datetime(2026, 3, 15, 23, 59, 59, 999999, tzinfo=timezone.utc),
    )
    fact = ExtractedFact(
        subject="user",
        predicate="joined",
        value="Acme",
        valid_from=dt_mar_15,
        temporal_start=exact_bound,
    )
    with pytest.raises(ValidationError):
        fact.valid_from = dt_apr_1

    # Zero-width exact point event allowed via temporal_start == temporal_end
    point_bound = TemporalBound(
        precision=TemporalPrecision.EXACT,
        asserted_date=dt_mar_15,
        earliest=dt_mar_15,
        latest=dt_mar_15,
    )
    point_fact = ExtractedFact(
        subject="user",
        predicate="milestone",
        value="Launch",
        temporal_start=point_bound,
        temporal_end=point_bound,
        status=FactStatus.EXPIRED,
    )
    assert point_fact.temporal_start == point_bound


def test_extracted_fact_is_ongoing_validation_and_defaults() -> None:
    """ExtractedFact.is_ongoing defaults to None and forbids explicit end bounds when True."""
    legacy_payload = {
        "subject": "user",
        "predicate": "employer",
        "value": "Google",
        "status": "active",
    }
    legacy_fact = ExtractedFact.model_validate(legacy_payload)
    assert legacy_fact.is_ongoing is None

    ongoing_with_unknown_end = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        status=FactStatus.CONFLICTING,
        temporal_end=TemporalBound(precision=TemporalPrecision.UNKNOWN),
        is_ongoing=True,
    )
    assert ongoing_with_unknown_end.is_ongoing is True

    explicit_not_ongoing = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Acme",
        status=FactStatus.EXPIRED,
        is_ongoing=False,
    )
    assert explicit_not_ongoing.is_ongoing is False

    with pytest.raises(ValidationError):
        ExtractedFact(
            subject="user",
            predicate="employer",
            value="Google",
            status=FactStatus.ACTIVE,
            valid_until=datetime(2026, 5, 1, tzinfo=timezone.utc),
            is_ongoing=True,
        )

    with pytest.raises(ValidationError):
        ExtractedFact(
            subject="user",
            predicate="employer",
            value="Google",
            status=FactStatus.ACTIVE,
            temporal_end=TemporalBound(
                raw_expression="2026-05",
                precision=TemporalPrecision.MONTH,
                earliest=datetime(2026, 5, 1, tzinfo=timezone.utc),
                latest=datetime(2026, 5, 31, 23, 59, 59, tzinfo=timezone.utc),
            ),
            is_ongoing=True,
        )
