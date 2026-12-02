"""Unit tests for Stage 4.2 conflict, provenance, and resolution models."""

import calendar
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.models import (
    ClaimIntent,
    ConflictRecord,
    ConflictStatus,
    ConflictType,
    ExtractedFact,
    FactReference,
    FactStatus,
    MemoryRecord,
    ResolutionAction,
    ResolutionActor,
    ResolutionDecision,
    TemporalBound,
    TemporalPrecision,
)
from app.temporal import TemporalIntervalService


def _month_bound(year: int, month: int) -> TemporalBound:
    """Create a UTC month-level TemporalBound for provenance tests."""
    last_day = calendar.monthrange(year, month)[1]
    return TemporalBound(
        raw_expression=f"{year:04d}-{month:02d}",
        precision=TemporalPrecision.MONTH,
        earliest=datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc),
        latest=datetime(year, month, last_day, 23, 59, 59, 999999, tzinfo=timezone.utc),
    )


def _make_memory_with_fact(
    *,
    original_text: str,
    subject: str = "user",
    predicate: str = "employer",
    value: str = "Google",
    status: FactStatus = FactStatus.ACTIVE,
    intent: ClaimIntent = ClaimIntent.ASSERT,
    confidence: float = 0.95,
    valid_from: datetime | None = None,
    valid_until: datetime | None = None,
    temporal_start: TemporalBound | None = None,
    temporal_end: TemporalBound | None = None,
    is_ongoing: bool | None = None,
) -> tuple[MemoryRecord, ExtractedFact]:
    """Construct a MemoryRecord holding a single ExtractedFact."""
    fact = ExtractedFact(
        subject=subject,
        predicate=predicate,
        value=value,
        status=status,
        intent=intent,
        confidence=confidence,
        valid_from=valid_from,
        valid_until=valid_until,
        temporal_start=temporal_start,
        temporal_end=temporal_end,
        is_ongoing=is_ongoing,
        evidence=original_text,
    )
    record = MemoryRecord(original_text=original_text, extracted_facts=[fact])
    return record, fact


def test_fact_reference_from_record_preserves_provenance_and_temporal_precision() -> None:
    """FactReference captures immutable provenance and deep-copied TemporalBounds."""
    march_bound = _month_bound(2026, 3)
    record, fact = _make_memory_with_fact(
        original_text="I moved to Mumbai in March 2026.",
        predicate="lives_in",
        value="Mumbai",
        temporal_start=march_bound,
        is_ongoing=True,
    )

    ref = FactReference.from_record(record, fact)

    assert ref.memory_id == record.id
    assert ref.fact_id == fact.id
    assert ref.subject == "user"
    assert ref.predicate == "lives_in"
    assert ref.value == "Mumbai"
    assert ref.evidence == "I moved to Mumbai in March 2026."
    assert ref.memory_created_at == record.created_at
    assert ref.confidence == 0.95
    assert ref.fact_status is FactStatus.ACTIVE
    assert ref.fact_intent is ClaimIntent.ASSERT
    assert ref.temporal_start == march_bound
    assert ref.temporal_end is None
    assert ref.is_ongoing is True

    # Mutating the original fact later must not alter the captured provenance snapshot
    fact.status = FactStatus.CONFLICTING
    assert fact.temporal_start is not None
    fact.temporal_start.covers_full_unit = True
    assert ref.fact_status is FactStatus.ACTIVE
    assert ref.temporal_start is not None
    assert ref.temporal_start.covers_full_unit is False

    # FactReference itself and its nested TemporalBounds are frozen
    with pytest.raises(ValidationError):
        ref.value = "Delhi"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        ref.temporal_start.covers_full_unit = True  # type: ignore[misc]
    assert ref.temporal_start.covers_full_unit is False


def test_fact_reference_from_record_membership_validation() -> None:
    """from_record enforces UUID membership, non-empty facts, uniqueness, and state match."""
    empty_memory = MemoryRecord(original_text="I live in Mumbai.")
    orphan_fact = ExtractedFact(subject="user", predicate="location", value="Mumbai")

    # Never skip validation when extracted_facts is empty
    with pytest.raises(ValueError, match="does not belong"):
        FactReference.from_record(empty_memory, orphan_fact)

    # Absent fact when memory has a different fact
    other_memory, _ = _make_memory_with_fact(
        original_text="I live in Bangalore.",
        predicate="location",
        value="Bangalore",
    )
    with pytest.raises(ValueError, match="does not belong"):
        FactReference.from_record(other_memory, orphan_fact)

    # Duplicate fact UUID inside extracted_facts
    dup_fact = ExtractedFact(subject="user", predicate="location", value="Mumbai")
    dup_memory = MemoryRecord(
        original_text="I live in Mumbai.",
        extracted_facts=[dup_fact, dup_fact.model_copy()],
    )
    with pytest.raises(ValueError, match="Duplicate"):
        FactReference.from_record(dup_memory, dup_fact)

    # Matching UUID with divergent fields
    stored_memory, stored_fact = _make_memory_with_fact(
        original_text="I live in Mumbai.",
        predicate="location",
        value="Mumbai",
    )
    divergent_fact = stored_fact.model_copy(update={"value": "Delhi"})
    with pytest.raises(ValueError, match="does not match"):
        FactReference.from_record(stored_memory, divergent_fact)


def test_resolution_decision_immutability_and_serialization() -> None:
    """ResolutionDecision stores immutable tuple affected_fact_ids and rejects duplicates."""
    fid_1 = uuid4()
    fid_2 = uuid4()

    decision = ResolutionDecision(
        action=ResolutionAction.SUPERSEDE_EXISTING,
        decided_by=ResolutionActor.SYSTEM,
        winning_fact_id=fid_2,
        affected_fact_ids=[fid_1, fid_2],  # type: ignore[arg-type]
        rationale="Newer move explicitly replaces prior location.",
    )
    assert isinstance(decision.affected_fact_ids, tuple)
    assert decision.affected_fact_ids == (fid_1, fid_2)
    assert decision.decided_at.tzinfo is not None

    with pytest.raises(ValidationError):
        decision.action = ResolutionAction.NO_ACTION  # type: ignore[misc]

    with pytest.raises(ValidationError, match="duplicate"):
        ResolutionDecision(
            action=ResolutionAction.MARK_CONFLICTING,
            decided_by=ResolutionActor.SYSTEM,
            affected_fact_ids=(fid_1, fid_1),
            rationale="Duplicate ID should fail.",
        )

    roundtrip = ResolutionDecision.model_validate_json(decision.model_dump_json())
    assert roundtrip == decision
    assert isinstance(roundtrip.affected_fact_ids, tuple)


def test_conflict_record_creation_with_decision_and_roundtrip() -> None:
    """ConflictRecord integrates TemporalComparison and validates transitions via with_decision."""
    temporal = TemporalIntervalService()
    mem_a, fact_a = _make_memory_with_fact(
        original_text="I currently work at Google.",
        predicate="works_at",
        value="Google",
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    mem_b, fact_b = _make_memory_with_fact(
        original_text="I currently work at Microsoft.",
        predicate="employed_at",
        value="Microsoft",
        valid_from=datetime(2026, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )

    ref_a = FactReference.from_record(mem_a, fact_a)
    ref_b = FactReference.from_record(mem_b, fact_b)
    comparison = temporal.compare_detailed(fact_a, fact_b)

    conflict = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="user",
        predicate="employer",
        existing_fact=ref_a,
        incoming_fact=ref_b,
        temporal_comparison=comparison,
    )

    assert conflict.status is ConflictStatus.OPEN
    assert conflict.decision is None
    assert conflict.existing_fact.predicate == "works_at"
    assert conflict.incoming_fact.predicate == "employed_at"
    assert conflict.temporal_comparison == comparison

    user_decision = ResolutionDecision(
        action=ResolutionAction.SUPERSEDE_EXISTING,
        decided_by=ResolutionActor.USER,
        winning_fact_id=fact_b.id,
        affected_fact_ids=(fact_a.id, fact_b.id),
        rationale="User confirmed switching employers to Microsoft.",
    )
    resolved = conflict.with_decision(ConflictStatus.MANUALLY_RESOLVED, user_decision)

    # Original OPEN conflict remains untouched
    assert conflict.status is ConflictStatus.OPEN
    assert conflict.decision is None
    assert resolved.status is ConflictStatus.MANUALLY_RESOLVED
    assert resolved.decision == user_decision

    # JSON round-trip preserves full structure
    decoded = ConflictRecord.model_validate_json(resolved.model_dump_json())
    assert decoded == resolved


def test_conflict_record_allows_intra_memory_transition_distinct_facts() -> None:
    """Two distinct facts inside the same MemoryRecord can form a ConflictRecord."""
    temporal = TemporalIntervalService()
    fact_old = ExtractedFact(
        subject="user",
        predicate="location",
        value="Bangalore",
        status=FactStatus.SUPERSEDED,
        intent=ClaimIntent.TERMINATE,
        temporal_end=_month_bound(2026, 3),
    )
    fact_new = ExtractedFact(
        subject="user",
        predicate="location",
        value="Mumbai",
        status=FactStatus.ACTIVE,
        temporal_start=_month_bound(2026, 3),
        is_ongoing=True,
    )
    mem = MemoryRecord(
        original_text="I moved from Bangalore to Mumbai in March 2026.",
        extracted_facts=[fact_old, fact_new],
    )

    record = ConflictRecord(
        conflict_type=ConflictType.UPDATE,
        status=ConflictStatus.AUTO_RESOLVED,
        subject="user",
        predicate="location",
        existing_fact=FactReference.from_record(mem, fact_old),
        incoming_fact=FactReference.from_record(mem, fact_new),
        temporal_comparison=temporal.compare_detailed(fact_old, fact_new),
        decision=ResolutionDecision(
            action=ResolutionAction.SUPERSEDE_EXISTING,
            decided_by=ResolutionActor.SYSTEM,
            winning_fact_id=fact_new.id,
            affected_fact_ids=(fact_old.id, fact_new.id),
            rationale="Explicit transition inside single memory.",
        ),
    )
    assert record.existing_fact.memory_id == record.incoming_fact.memory_id


def test_conflict_record_rejects_invalid_invariants() -> None:
    """ConflictRecord enforces self-conflict, subject match, status/actor, and ID bounds."""
    temporal = TemporalIntervalService()
    mem_a, fact_a = _make_memory_with_fact(
        original_text="I work at Google.",
        subject="user",
        value="Google",
    )
    mem_b, fact_b = _make_memory_with_fact(
        original_text="I work at Microsoft.",
        subject="User",
        value="Microsoft",
    )
    mem_other_subj, fact_other_subj = _make_memory_with_fact(
        original_text="Alice works at Apple.",
        subject="alice",
        value="Apple",
    )

    ref_a = FactReference.from_record(mem_a, fact_a)
    ref_b = FactReference.from_record(mem_b, fact_b)
    ref_alice = FactReference.from_record(mem_other_subj, fact_other_subj)
    cmp_ab = temporal.compare_detailed(fact_a, fact_b)

    # 1. Self-conflict rejected
    with pytest.raises(ValidationError, match="itself"):
        ConflictRecord(
            conflict_type=ConflictType.DUPLICATE,
            subject="user",
            predicate="employer",
            existing_fact=ref_a,
            incoming_fact=ref_a,
            temporal_comparison=temporal.compare_detailed(fact_a, fact_a),
        )

    # 2. Subject mismatch rejected (case-insensitive match works for "user" vs "User")
    valid_case_insensitive = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        subject="user",
        predicate="employer",
        existing_fact=ref_a,
        incoming_fact=ref_b,
        temporal_comparison=cmp_ab,
    )
    assert valid_case_insensitive.subject == "user"

    with pytest.raises(ValidationError, match="subject"):
        ConflictRecord(
            conflict_type=ConflictType.CONTRADICTION,
            subject="user",
            predicate="employer",
            existing_fact=ref_a,
            incoming_fact=ref_alice,
            temporal_comparison=cmp_ab,
        )

    with pytest.raises(ValidationError, match="subject"):
        ConflictRecord(
            conflict_type=ConflictType.CONTRADICTION,
            subject="user",
            predicate="employer",
            existing_fact=ref_alice,
            incoming_fact=ref_b,
            temporal_comparison=cmp_ab,
        )

    # 3. Status vs decision invariants
    sys_decision = ResolutionDecision(
        action=ResolutionAction.NO_ACTION,
        decided_by=ResolutionActor.SYSTEM,
        rationale="Auto.",
    )
    user_decision = ResolutionDecision(
        action=ResolutionAction.KEEP_BOTH,
        decided_by=ResolutionActor.USER,
        rationale="User dismissed.",
    )

    with pytest.raises(ValidationError, match="OPEN"):
        ConflictRecord(
            conflict_type=ConflictType.CONTRADICTION,
            status=ConflictStatus.OPEN,
            subject="user",
            predicate="employer",
            existing_fact=ref_a,
            incoming_fact=ref_b,
            temporal_comparison=cmp_ab,
            decision=sys_decision,
        )

    with pytest.raises(ValidationError, match="requires a decision"):
        ConflictRecord(
            conflict_type=ConflictType.CONTRADICTION,
            status=ConflictStatus.AUTO_RESOLVED,
            subject="user",
            predicate="employer",
            existing_fact=ref_a,
            incoming_fact=ref_b,
            temporal_comparison=cmp_ab,
        )

    with pytest.raises(ValidationError, match="SYSTEM"):
        valid_case_insensitive.with_decision(ConflictStatus.AUTO_RESOLVED, user_decision)

    with pytest.raises(ValidationError, match="USER"):
        valid_case_insensitive.with_decision(ConflictStatus.MANUALLY_RESOLVED, sys_decision)

    with pytest.raises(ValidationError, match="USER"):
        valid_case_insensitive.with_decision(ConflictStatus.DISMISSED, sys_decision)

    # 4. Out-of-pair winning_fact_id or affected_fact_ids rejected
    foreign_id = uuid4()
    with pytest.raises(ValidationError, match="winning_fact_id"):
        valid_case_insensitive.with_decision(
            ConflictStatus.MANUALLY_RESOLVED,
            ResolutionDecision(
                action=ResolutionAction.RETRACT_EXISTING,
                decided_by=ResolutionActor.USER,
                winning_fact_id=foreign_id,
                rationale="Foreign winner.",
            ),
        )

    with pytest.raises(ValidationError, match="affected_fact_ids"):
        valid_case_insensitive.with_decision(
            ConflictStatus.MANUALLY_RESOLVED,
            ResolutionDecision(
                action=ResolutionAction.RETRACT_EXISTING,
                decided_by=ResolutionActor.USER,
                affected_fact_ids=(foreign_id,),
                rationale="Foreign affected ID.",
            ),
        )


@pytest.mark.parametrize(
    "import_sequence",
    [
        "from app.temporal.intervals import TemporalComparison; from app.models import ConflictRecord",
        "from app.models import ConflictRecord; from app.temporal.intervals import TemporalComparison",
        "from app.models.conflict import ConflictRecord; from app.models import MemoryRecord",
        "from app.conflict import PredicateRegistry; from app.temporal.intervals import TemporalComparison; from app.models import ConflictRecord",
    ],
)
def test_no_circular_imports_across_import_orders(import_sequence: str) -> None:
    """Package imports succeed in any order without circular import failures."""
    backend_dir = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", import_sequence],
        cwd=str(backend_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("raw_evidence", [None, "", "   \t\n"])
def test_fact_reference_from_record_evidence_fallback_for_missing_or_blank(
    raw_evidence: str | None,
) -> None:
    """FactReference.from_record treats None, empty, and whitespace evidence as missing."""
    fact = ExtractedFact(
        subject="alice",
        predicate="role",
        value="Staff Engineer",
        evidence=raw_evidence,
        confidence=0.9,
        status=FactStatus.ACTIVE,
        intent=ClaimIntent.ASSERT,
    )
    memory = MemoryRecord(
        original_text="Alice works as a Staff Engineer.",
        created_at=datetime(2026, 3, 1, tzinfo=timezone.utc),
        extracted_facts=[fact],
    )

    ref = FactReference.from_record(memory, fact)
    assert ref.evidence == "Alice works as a Staff Engineer."


def test_direct_fact_reference_temporal_validation_and_field_checks() -> None:
    """Direct FactReference construction enforces temporal, timestamp, and confidence invariants."""
    created_at = datetime(2026, 3, 1, tzinfo=timezone.utc)
    base_kwargs = {
        "memory_id": uuid4(),
        "fact_id": uuid4(),
        "subject": "alice",
        "predicate": "role",
        "value": "Engineer",
        "evidence": "Alice is an engineer.",
        "memory_created_at": created_at,
        "confidence": 0.9,
        "fact_status": FactStatus.ACTIVE,
        "fact_intent": ClaimIntent.ASSERT,
    }

    # Inverted valid_until <= valid_from rejected
    with pytest.raises(ValidationError, match="valid_until"):
        FactReference(
            **base_kwargs,
            valid_from=datetime(2026, 5, 1, tzinfo=timezone.utc),
            valid_until=datetime(2026, 5, 1, tzinfo=timezone.utc),
        )
    with pytest.raises(ValidationError, match="valid_until"):
        FactReference(
            **base_kwargs,
            valid_from=datetime(2026, 6, 1, tzinfo=timezone.utc),
            valid_until=datetime(2026, 5, 1, tzinfo=timezone.utc),
        )

    # is_ongoing=True cannot coexist with valid_until
    with pytest.raises(ValidationError, match="is_ongoing"):
        FactReference(
            **base_kwargs,
            valid_until=datetime(2026, 6, 1, tzinfo=timezone.utc),
            is_ongoing=True,
        )

    # is_ongoing=True cannot coexist with known temporal_end
    with pytest.raises(ValidationError, match="is_ongoing"):
        FactReference(
            **base_kwargs,
            temporal_end=_month_bound(2026, 6),
            is_ongoing=True,
        )

    # Cross-field inconsistent valid_from vs temporal_start rejected
    with pytest.raises(ValidationError):
        FactReference(
            **base_kwargs,
            valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
            temporal_start=_month_bound(2026, 3),
        )

    # Naive memory_created_at rejected
    with pytest.raises(ValidationError):
        FactReference(
            **{**base_kwargs, "memory_created_at": datetime(2026, 3, 1)}
        )

    # Out-of-range and NaN confidence rejected
    for bad_confidence in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValidationError):
            FactReference(**{**base_kwargs, "confidence": bad_confidence})


def test_resolution_decision_rejects_blank_rationale_and_naive_decided_at() -> None:
    """ResolutionDecision requires non-blank rationale and timezone-aware decided_at."""
    for bad_rationale in ("", "   \t\n"):
        with pytest.raises(ValidationError):
            ResolutionDecision(
                action=ResolutionAction.SUPERSEDE_EXISTING,
                decided_by=ResolutionActor.SYSTEM,
                rationale=bad_rationale,
            )

    with pytest.raises(ValidationError):
        ResolutionDecision(
            action=ResolutionAction.SUPERSEDE_EXISTING,
            decided_by=ResolutionActor.SYSTEM,
            rationale="Valid rationale.",
            decided_at=datetime(2026, 3, 1, 12, 0, 0),
        )


def test_conflict_record_assignment_validation_and_dismissed_transition() -> None:
    """ConflictRecord validates field assignments and supports DISMISSED via with_decision."""
    mem_old, fact_old = _make_memory_with_fact(
        original_text="Alice is an engineer.",
        subject="alice",
        predicate="role",
        value="Engineer",
    )
    mem_new, fact_new = _make_memory_with_fact(
        original_text="Alice is a manager.",
        subject="alice",
        predicate="role",
        value="Manager",
        confidence=0.95,
    )

    temporal_comparison = TemporalIntervalService().compare_detailed(fact_old, fact_new)
    conflict = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        subject="alice",
        predicate="role",
        existing_fact=FactReference.from_record(mem_old, fact_old),
        incoming_fact=FactReference.from_record(mem_new, fact_new),
        temporal_comparison=temporal_comparison,
    )

    # Rejected direct assignments raise ValidationError and never partially mutate conflict
    for attr, bad_value in (
        ("subject", "bob"),
        ("status", ConflictStatus.MANUALLY_RESOLVED),
        (
            "decision",
            ResolutionDecision(
                action=ResolutionAction.SUPERSEDE_EXISTING,
                decided_by=ResolutionActor.USER,
                rationale="Cannot assign decision directly.",
            ),
        ),
    ):
        with pytest.raises(ValidationError, match="frozen"):
            setattr(conflict, attr, bad_value)
        assert conflict.subject == "alice"
        assert conflict.status is ConflictStatus.OPEN
        assert conflict.decision is None
        assert ConflictRecord.model_validate(conflict.model_dump()) == conflict

    # Cross-field invalid status/decision combinations still fail on construction/with_decision
    with pytest.raises(ValidationError, match="requires a decision"):
        ConflictRecord(
            conflict_type=ConflictType.CONTRADICTION,
            status=ConflictStatus.MANUALLY_RESOLVED,
            subject="alice",
            predicate="role",
            existing_fact=conflict.existing_fact,
            incoming_fact=conflict.incoming_fact,
            temporal_comparison=temporal_comparison,
        )

    dismissed = conflict.with_decision(
        ConflictStatus.DISMISSED,
        ResolutionDecision(
            action=ResolutionAction.NO_ACTION,
            decided_by=ResolutionActor.USER,
            affected_fact_ids=(),
            rationale="False positive conflict dismissed after review.",
        ),
    )
    assert dismissed.status is ConflictStatus.DISMISSED
    assert dismissed.decision is not None
    assert dismissed.decision.action is ResolutionAction.NO_ACTION
    assert conflict.status is ConflictStatus.OPEN


def test_direct_fact_reference_nested_temporal_bound_immutability() -> None:
    """Direct FactReference construction isolates and freezes temporal_start and temporal_end."""
    start_bound = _month_bound(2025, 1)
    end_bound = _month_bound(2025, 6)
    expected_start = start_bound.model_copy(deep=True)
    expected_end = end_bound.model_copy(deep=True)

    ref = FactReference(
        memory_id=uuid4(),
        fact_id=uuid4(),
        subject="alice",
        predicate="role",
        value="Engineer",
        evidence="Alice was an engineer from Jan to Jun 2025.",
        memory_created_at=datetime(2026, 3, 1, tzinfo=timezone.utc),
        confidence=0.9,
        fact_status=FactStatus.EXPIRED,
        fact_intent=ClaimIntent.ASSERT,
        temporal_start=start_bound,
        temporal_end=end_bound,
    )

    # Mutating original TemporalBounds after construction cannot affect FactReference
    start_bound.covers_full_unit = True
    start_bound.raw_expression = "mutated-start"
    end_bound.covers_full_unit = True
    end_bound.raw_expression = "mutated-end"

    assert isinstance(ref.temporal_start, TemporalBound)
    assert isinstance(ref.temporal_end, TemporalBound)
    assert ref.temporal_start == expected_start
    assert expected_start == ref.temporal_start
    assert ref.temporal_end == expected_end
    assert expected_end == ref.temporal_end
    assert isinstance(hash(ref), int)

    # Attempting to mutate TemporalBounds accessed via FactReference fails cleanly
    assert ref.temporal_start is not None
    assert ref.temporal_end is not None
    with pytest.raises(ValidationError, match="frozen"):
        ref.temporal_start.covers_full_unit = True  # type: ignore[misc]
    with pytest.raises(ValidationError, match="frozen"):
        ref.temporal_end.raw_expression = "tampered"  # type: ignore[misc]

    # JSON serialization and deserialization preserve TemporalBound values and frozenness
    decoded = FactReference.model_validate_json(ref.model_dump_json())
    assert decoded == ref
    assert decoded.temporal_start is not None
    with pytest.raises(ValidationError, match="frozen"):
        decoded.temporal_start.covers_full_unit = True  # type: ignore[misc]


@pytest.mark.parametrize(
    ("intent", "status"),
    [
        (ClaimIntent.TERMINATE, FactStatus.ACTIVE),
        (ClaimIntent.TERMINATE, FactStatus.RETRACTED),
        (ClaimIntent.TERMINATE, FactStatus.TENTATIVE),
        (ClaimIntent.RETRACT, FactStatus.ACTIVE),
        (ClaimIntent.RETRACT, FactStatus.EXPIRED),
        (ClaimIntent.RETRACT, FactStatus.SUPERSEDED),
        (ClaimIntent.RETRACT, FactStatus.TENTATIVE),
    ],
)
def test_direct_fact_reference_rejects_invalid_intent_status_combinations(
    intent: ClaimIntent,
    status: FactStatus,
) -> None:
    """Direct FactReference enforces ExtractedFact ClaimIntent/FactStatus invariants."""
    with pytest.raises(ValidationError, match="intent cannot have"):
        FactReference(
            memory_id=uuid4(),
            fact_id=uuid4(),
            subject="alice",
            predicate="employer",
            value="Google",
            evidence="Alice no longer works at Google.",
            memory_created_at=datetime(2026, 3, 1, tzinfo=timezone.utc),
            confidence=0.9,
            fact_status=status,
            fact_intent=intent,
        )


@pytest.mark.parametrize(
    ("intent", "status"),
    [
        (ClaimIntent.TERMINATE, FactStatus.EXPIRED),
        (ClaimIntent.TERMINATE, FactStatus.SUPERSEDED),
        (ClaimIntent.TERMINATE, FactStatus.CONFLICTING),
        (ClaimIntent.RETRACT, FactStatus.RETRACTED),
        (ClaimIntent.RETRACT, FactStatus.CONFLICTING),
        (ClaimIntent.ASSERT, FactStatus.ACTIVE),
        (ClaimIntent.ASSERT, FactStatus.TENTATIVE),
        (ClaimIntent.ASSERT, FactStatus.EXPIRED),
    ],
)
def test_direct_fact_reference_accepts_valid_intent_status_combinations(
    intent: ClaimIntent,
    status: FactStatus,
) -> None:
    """Direct FactReference accepts valid ClaimIntent/FactStatus combinations."""
    ref = FactReference(
        memory_id=uuid4(),
        fact_id=uuid4(),
        subject="alice",
        predicate="employer",
        value="Google",
        evidence="Lifecycle claim.",
        memory_created_at=datetime(2026, 3, 1, tzinfo=timezone.utc),
        confidence=0.9,
        fact_status=status,
        fact_intent=intent,
    )
    assert ref.fact_intent is intent
    assert ref.fact_status is status
