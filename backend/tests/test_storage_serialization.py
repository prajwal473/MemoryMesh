"""Comprehensive unit tests for Stage 5.2 explicit lossless serialization."""

import calendar
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import UUID, uuid4

import pytest

from app.conflict import ConflictDetectionService, ConflictResolutionService
from app.models import (
    ClaimIntent,
    ConflictRecord,
    ConflictStatus,
    ConflictType,
    ExtractedFact,
    ExtractionStatus,
    FactReference,
    FactStatus,
    MemoryRecord,
    MemorySource,
    ResolutionAction,
    ResolutionActor,
    ResolutionDecision,
    TemporalBound,
    TemporalPrecision,
)
from app.storage import (
    SerializationError,
    StorageError,
    conflict_record_to_row,
    deserialize_conflict_record,
    deserialize_datetime,
    deserialize_enum,
    deserialize_extracted_fact,
    deserialize_fact_reference,
    deserialize_is_ongoing_db,
    deserialize_memory_record,
    deserialize_resolution_decision,
    deserialize_temporal_bound,
    deserialize_temporal_comparison,
    deserialize_temporal_envelope,
    deserialize_uuid,
    extracted_fact_to_row,
    memory_record_to_row,
    resolution_decision_to_row,
    row_to_conflict_record,
    row_to_extracted_fact,
    row_to_memory_record,
    row_to_resolution_decision,
    serialize_conflict_record,
    serialize_datetime,
    serialize_extracted_fact,
    serialize_fact_reference,
    serialize_is_ongoing_db,
    serialize_memory_record,
    serialize_resolution_decision,
    serialize_temporal_bound,
    serialize_temporal_comparison,
    serialize_temporal_envelope,
    serialize_uuid,
)
from app.temporal import TemporalIntervalService


def _exact_bound(dt: datetime, raw: str | None = None) -> TemporalBound:
    return TemporalBound(
        raw_expression=raw or dt.isoformat(),
        precision=TemporalPrecision.EXACT,
        asserted_date=dt,
        earliest=dt,
        latest=dt,
    )


def _month_bound(year: int, month: int, *, covers_full_unit: bool = False) -> TemporalBound:
    last_day = calendar.monthrange(year, month)[1]
    return TemporalBound(
        raw_expression=f"{year:04d}-{month:02d}",
        precision=TemporalPrecision.MONTH,
        earliest=datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc),
        latest=datetime(year, month, last_day, 23, 59, 59, 999999, tzinfo=timezone.utc),
        covers_full_unit=covers_full_unit,
    )


def _year_bound(year: int, *, covers_full_unit: bool = False) -> TemporalBound:
    return TemporalBound(
        raw_expression=f"{year:04d}",
        precision=TemporalPrecision.YEAR,
        earliest=datetime(year, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
        latest=datetime(year, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
        covers_full_unit=covers_full_unit,
    )


def _unknown_bound(raw: str | None = "sometime ago") -> TemporalBound:
    return TemporalBound(raw_expression=raw, precision=TemporalPrecision.UNKNOWN)


def test_temporal_bound_round_trip_across_all_precisions_and_covers_full_unit() -> None:
    """EXACT, MONTH, YEAR, UNKNOWN, microseconds, and covers_full_unit survive JSON round trips."""
    ist = timezone(timedelta(hours=5, minutes=30))
    dt_ist = datetime(2026, 3, 15, 14, 22, 33, 987654, tzinfo=ist)

    cases = [
        _exact_bound(dt_ist, "2026-03-15T14:22:33.987654+05:30"),
        _month_bound(2025, 2, covers_full_unit=True),
        _month_bound(2025, 4, covers_full_unit=False),
        _year_bound(2024, covers_full_unit=True),
        _year_bound(2023, covers_full_unit=False),
        _unknown_bound("back in college"),
        _unknown_bound(None),
    ]
    for bound in cases:
        serialized = serialize_temporal_bound(bound)
        json_text = json.dumps(serialized, allow_nan=False)
        restored = deserialize_temporal_bound(json.loads(json_text))
        assert restored == bound
        assert restored.precision is bound.precision
        assert restored.raw_expression == bound.raw_expression
        assert restored.covers_full_unit is bound.covers_full_unit
        if restored.asserted_date is not None:
            assert restored.asserted_date.tzinfo == timezone.utc
            assert restored.asserted_date.microsecond == 987654


def test_is_ongoing_and_datetime_microseconds_preserved() -> None:
    """Preserve None/False/True is_ongoing in DB and JSON, plus exact UTC microseconds."""
    assert issubclass(SerializationError, StorageError)

    assert serialize_is_ongoing_db(None) is None
    assert serialize_is_ongoing_db(False) == 0
    assert serialize_is_ongoing_db(True) == 1
    assert deserialize_is_ongoing_db(None) is None
    assert deserialize_is_ongoing_db(0) is False
    assert deserialize_is_ongoing_db(1) is True

    offset_dt = datetime(2026, 12, 2, 18, 45, 12, 5, tzinfo=timezone(timedelta(hours=-8)))
    encoded_dt = serialize_datetime(offset_dt)
    assert encoded_dt == "2026-12-03T02:45:12.000005+00:00"
    decoded_dt = deserialize_datetime(encoded_dt)
    assert decoded_dt.tzinfo == timezone.utc
    assert decoded_dt == offset_dt
    assert decoded_dt.microsecond == 5

    raw_uuid = uuid4()
    assert serialize_uuid(raw_uuid) == str(raw_uuid)
    restored_uuid = deserialize_uuid(serialize_uuid(raw_uuid))
    assert type(restored_uuid) is UUID
    assert restored_uuid == raw_uuid


def test_extracted_fact_and_memory_record_round_trips_preserve_order_evidence_and_meta() -> None:
    """MemoryRecord, ordered ExtractedFacts, metadata, None vs string fields, and DB rows round-trip."""
    exact_start = _exact_bound(
        datetime(2021, 5, 1, 9, 30, 0, 123456, tzinfo=timezone.utc), "2021-05-01"
    )
    f_hist = ExtractedFact(
        subject="  Alice  ",
        predicate="works_at",
        value="Google",
        valid_from=exact_start.asserted_date,
        valid_until=None,
        temporal_start=exact_start,
        temporal_end=_month_bound(2023, 8, covers_full_unit=True),
        confidence=0.875123,
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.ASSERT,
        is_ongoing=False,
        evidence=None,
    )
    f_exact_valid = ExtractedFact(
        subject="Alice",
        predicate="role",
        value="Intern",
        valid_from=datetime(2020, 6, 1, 0, 0, 0, 111111, tzinfo=timezone.utc),
        valid_until=datetime(2020, 8, 31, 23, 59, 59, 654321, tzinfo=timezone.utc),
        confidence=0.8,
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.ASSERT,
        is_ongoing=False,
        evidence="Summer 2020 internship.",
    )
    f_ongoing = ExtractedFact(
        subject="Alice",
        predicate="lives_in",
        value="Seattle",
        temporal_start=_year_bound(2024, covers_full_unit=False),
        confidence=1.0,
        status=FactStatus.ACTIVE,
        intent=ClaimIntent.ASSERT,
        is_ongoing=True,
        evidence="Moved to Seattle in 2024.",
    )
    f_none_ongoing = ExtractedFact(
        subject="Alice",
        predicate="???",
        value="mystery",
        temporal_start=_unknown_bound("earlier"),
        confidence=0.25,
        status=FactStatus.TENTATIVE,
        intent=ClaimIntent.ASSERT,
        is_ongoing=None,
        evidence="Maybe mentioned earlier.",
    )

    memory = MemoryRecord(
        original_text="  Worked at Google, then Seattle.  ",
        created_at=datetime(2026, 3, 1, 10, 0, 0, 42, tzinfo=timezone.utc),
        source=MemorySource.DOCUMENT,
        extracted_facts=[f_hist, f_ongoing, f_none_ongoing, f_exact_valid],
        extraction_status=ExtractionStatus.COMPLETED,
        metadata={"channel": "import", "turn": 3, "verified": True},
    )

    # JSON-compatible dict round trip
    mem_dict = serialize_memory_record(memory)
    mem_reloaded = deserialize_memory_record(json.loads(json.dumps(mem_dict)))
    assert mem_reloaded == memory
    assert mem_reloaded.original_text == memory.original_text
    assert [f.id for f in mem_reloaded.extracted_facts] == [
        f_hist.id,
        f_ongoing.id,
        f_none_ongoing.id,
        f_exact_valid.id,
    ]
    assert mem_reloaded.extracted_facts[0].evidence is None
    assert mem_reloaded.extracted_facts[0].is_ongoing is False
    assert mem_reloaded.extracted_facts[1].is_ongoing is True
    assert mem_reloaded.extracted_facts[2].is_ongoing is None
    assert mem_reloaded.extracted_facts[3].valid_until == f_exact_valid.valid_until

    # Standalone ExtractedFact dict round trip
    for fact in (f_hist, f_ongoing, f_none_ongoing, f_exact_valid):
        assert deserialize_extracted_fact(json.loads(json.dumps(serialize_extracted_fact(fact)))) == fact

    # SQLite row mappers round trip (shuffled fact_rows re-ordered cleanly by fact_index)
    mem_row = memory_record_to_row(memory, idempotency_key="idem-001")
    assert mem_row["idempotency_key"] == "idem-001"
    fact_rows = [
        extracted_fact_to_row(fact, memory_id=memory.id, fact_index=idx)
        for idx, fact in enumerate(memory.extracted_facts)
    ]
    assert fact_rows[0]["subject_norm"] == "alice"
    assert fact_rows[0]["is_ongoing"] == 0
    assert fact_rows[1]["is_ongoing"] == 1
    assert fact_rows[2]["is_ongoing"] is None
    assert fact_rows[2]["predicate_norm"] == "???"

    assert row_to_extracted_fact(fact_rows[0]) == f_hist
    row_reloaded_mem = row_to_memory_record(mem_row, reversed(fact_rows))
    assert row_reloaded_mem == memory


def test_fact_reference_temporal_comparison_conflict_and_decision_round_trips() -> None:
    """FactReference, TemporalEnvelope/Comparison, OPEN and resolved ConflictRecord round-trip cleanly."""
    temporal = TemporalIntervalService()
    detector = ConflictDetectionService()
    resolver = ConflictResolutionService()

    f_old = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2023),
        is_ongoing=False,
        confidence=0.91,
        evidence=None,  # Tests fallback to memory.original_text in FactReference
    )
    m_old = MemoryRecord(
        original_text="I worked at Google 2020-2023.",
        created_at=datetime(2024, 1, 1, 8, 0, 0, 111111, tzinfo=timezone.utc),
        extracted_facts=[f_old],
        extraction_status=ExtractionStatus.COMPLETED,
    )

    f_new = ExtractedFact(
        subject="user",
        predicate="works_at",
        value="Anthropic",
        temporal_start=_year_bound(2024),
        is_ongoing=True,
        confidence=0.97,
        evidence="Joined Anthropic in 2024.",
    )
    m_new = MemoryRecord(
        original_text="I joined Anthropic in 2024.",
        created_at=datetime(2026, 2, 1, 9, 0, 0, 222222, tzinfo=timezone.utc),
        extracted_facts=[f_new],
        extraction_status=ExtractionStatus.COMPLETED,
    )

    comparison = temporal.compare_detailed(f_old, f_new)
    assert deserialize_temporal_envelope(
        json.loads(json.dumps(serialize_temporal_envelope(comparison.left_envelope)))
    ) == comparison.left_envelope
    assert deserialize_temporal_comparison(
        json.loads(json.dumps(serialize_temporal_comparison(comparison)))
    ) == comparison

    open_conflict = detector.detect_from_record(m_new, f_new, [m_old])[0]
    assert open_conflict.status is ConflictStatus.OPEN

    ref_old = open_conflict.existing_fact
    restored_ref = deserialize_fact_reference(json.loads(json.dumps(serialize_fact_reference(ref_old))))
    assert restored_ref == ref_old
    assert restored_ref.evidence == "I worked at Google 2020-2023."

    # OPEN ConflictRecord dict + SQL row round trip
    open_dict = serialize_conflict_record(open_conflict)
    assert deserialize_conflict_record(json.loads(json.dumps(open_dict))) == open_conflict
    open_row = conflict_record_to_row(open_conflict)
    assert row_to_conflict_record(open_row) == open_conflict

    # AUTO_RESOLVED ConflictRecord + ResolutionDecision round trip
    outcome = resolver.resolve_automatically(open_conflict, [m_old, m_new])
    resolved_conflict = outcome.conflict
    assert resolved_conflict.status is ConflictStatus.AUTO_RESOLVED
    assert resolved_conflict.decision is not None

    dec_dict = serialize_resolution_decision(resolved_conflict.decision)
    assert deserialize_resolution_decision(json.loads(json.dumps(dec_dict))) == resolved_conflict.decision

    res_dict = serialize_conflict_record(resolved_conflict)
    assert deserialize_conflict_record(json.loads(json.dumps(res_dict))) == resolved_conflict

    dec_row = resolution_decision_to_row(
        resolved_conflict.decision,
        conflict_id=resolved_conflict.id,
        target_status=resolved_conflict.status,
    )
    assert row_to_resolution_decision(dec_row) == resolved_conflict.decision

    res_row = conflict_record_to_row(resolved_conflict)
    row_reloaded_conflict = row_to_conflict_record(res_row, decision_row=dec_row)
    assert row_reloaded_conflict == resolved_conflict

    # Stage 4.4 freshness check accepts reloaded FactReference vs reloaded MemoryRecord cleanly
    # Reset live fact status back to pre-resolution ACTIVE via freshly deserialized old memory row
    reloaded_m_old = row_to_memory_record(
        memory_record_to_row(m_old),
        [extracted_fact_to_row(f_old.model_copy(update={"status": FactStatus.ACTIVE, "is_ongoing": False}), memory_id=m_old.id, fact_index=0)],
    )
    reloaded_m_new = row_to_memory_record(
        memory_record_to_row(m_new),
        [extracted_fact_to_row(f_new, memory_id=m_new.id, fact_index=0)],
    )
    reloaded_open = row_to_conflict_record(open_row)
    replayed_outcome = resolver.resolve_automatically(reloaded_open, [reloaded_m_old, reloaded_m_new])
    assert replayed_outcome.conflict.status is ConflictStatus.AUTO_RESOLVED


def test_rejects_malformed_uuids_enums_json_naive_datetimes_bool_int_and_unknown_fields() -> None:
    """Malformed values, naive datetimes, bool/int confusion, and unknown fields fail loudly."""
    # Naive datetimes rejected on both serialize and deserialize
    naive_dt = datetime(2026, 3, 1, 12, 0, 0)
    with pytest.raises(SerializationError, match="Naive datetime"):
        serialize_datetime(naive_dt)
    with pytest.raises(SerializationError, match="Naive datetime"):
        deserialize_datetime("2026-03-01T12:00:00")
    with pytest.raises(SerializationError, match="Malformed ISO-8601"):
        deserialize_datetime("not-a-datetime")

    # Malformed UUIDs and invalid enums rejected
    with pytest.raises(SerializationError, match="Malformed UUID"):
        deserialize_uuid("not-a-uuid")
    with pytest.raises(SerializationError, match="Expected UUID"):
        serialize_uuid("1234")  # type: ignore[arg-type]
    with pytest.raises(SerializationError, match="Invalid FactStatus"):
        deserialize_enum("archived", FactStatus)

    # Boolean / int confusion rejected cleanly
    with pytest.raises(SerializationError, match="is_ongoing"):
        deserialize_is_ongoing_db(2)
    with pytest.raises(SerializationError, match="is_ongoing"):
        deserialize_is_ongoing_db("1")
    with pytest.raises(SerializationError, match="is_ongoing must be bool or None"):
        serialize_is_ongoing_db(1)  # type: ignore[arg-type]

    bound_dict = serialize_temporal_bound(_month_bound(2026, 3, covers_full_unit=True))
    bound_int_bool = {**bound_dict, "covers_full_unit": 1}
    with pytest.raises(SerializationError, match="exact bool"):
        deserialize_temporal_bound(bound_int_bool)

    # Extra unknown field must NEVER be silently discarded
    bound_extra = {**bound_dict, "unexpected_field": "drop_me"}
    with pytest.raises(SerializationError, match="unexpected="):
        deserialize_temporal_bound(bound_extra)

    # Bool disguised as float confidence rejected
    fact_dict = serialize_extracted_fact(ExtractedFact(subject="u", predicate="p", value="v"))
    with pytest.raises(SerializationError, match="numeric float"):
        deserialize_extracted_fact({**fact_dict, "confidence": True})

    # Model invariant failure surfaced as SerializationError rather than repaired
    with pytest.raises(SerializationError, match="Invalid TemporalBound payload"):
        deserialize_temporal_bound({**bound_dict, "asserted_date": "2026-03-01T00:00:00+00:00"})

    # Malformed SQLite JSON column rejected
    mem = MemoryRecord(original_text="Hello world")
    bad_mem_row = {**memory_record_to_row(mem), "metadata_json": "{not valid json"}
    with pytest.raises(SerializationError, match="Malformed JSON"):
        row_to_memory_record(bad_mem_row)

    # Cross-memory fact row mismatch rejected in row_to_memory_record
    other_fact_row = extracted_fact_to_row(
        ExtractedFact(subject="u", predicate="p", value="v"),
        memory_id=uuid4(),
        fact_index=0,
    )
    with pytest.raises(SerializationError, match="does not match memory"):
        row_to_memory_record(memory_record_to_row(mem), [other_fact_row])

    # Inconsistent OPEN conflict vs resolved status without decision rejected cleanly
    m_a = MemoryRecord(
        original_text="Living in Pune.",
        extracted_facts=[ExtractedFact(subject="u", predicate="location", value="Pune", is_ongoing=True)],
    )
    m_b = MemoryRecord(
        original_text="Living in Goa.",
        extracted_facts=[ExtractedFact(subject="u", predicate="location", value="Goa", is_ongoing=True)],
    )
    c_open = ConflictDetectionService().detect_from_record(m_b, m_b.extracted_facts[0], [m_a])[0]
    c_dict = serialize_conflict_record(c_open)
    with pytest.raises(SerializationError, match="Invalid ConflictRecord payload"):
        deserialize_conflict_record({**c_dict, "status": ConflictStatus.AUTO_RESOLVED.value})

    # Naive decision timestamp rejected
    dec = ResolutionDecision(
        action=ResolutionAction.NO_ACTION,
        decided_by=ResolutionActor.USER,
        rationale="Dismissed.",
    )
    dec_row = resolution_decision_to_row(
        dec, conflict_id=c_open.id, target_status=ConflictStatus.DISMISSED
    )
    with pytest.raises(SerializationError, match="Naive datetime"):
        row_to_resolution_decision({**dec_row, "decided_at": "2026-03-01T00:00:00"})


def test_importing_serialization_does_not_initialize_gemini_or_dotenv() -> None:
    """Importing serialization APIs must not load Gemini or dotenv."""
    backend_dir = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.pop("GEMINI_API_KEY", None)
    env["PYTHONPATH"] = str(backend_dir)

    script = "\n".join(
        [
            "import sys",
            "from app.storage import serialize_memory_record, deserialize_memory_record, SerializationError",
            "assert 'app.memory.extraction' not in sys.modules",
            "assert 'google.genai' not in sys.modules",
            "assert 'dotenv' not in sys.modules",
        ]
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(backend_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
