"""Comprehensive unit tests for Stage 4.3 ConflictDetectionService."""

import calendar
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from app.conflict import (
    DEFAULT_PREDICATE_REGISTRY,
    ConflictDetectionService,
    PredicateCardinality,
    PredicateRegistry,
    PredicateSpec,
    RetractionScope,
    classify_retraction_scope,
    fact_reference_to_extracted_fact,
    normalize_fact_value,
    normalize_subject_key,
)
from app.models import (
    ClaimIntent,
    ConflictRecord,
    ConflictStatus,
    ConflictType,
    ExtractedFact,
    FactReference,
    FactStatus,
    MemoryRecord,
    TemporalBound,
    TemporalPrecision,
)
from app.temporal import OverlapCertainty, TemporalRelation


def _year_bound(year: int, *, covers_full_unit: bool = False) -> TemporalBound:
    return TemporalBound(
        raw_expression=f"{year:04d}",
        precision=TemporalPrecision.YEAR,
        earliest=datetime(year, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
        latest=datetime(year, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
        covers_full_unit=covers_full_unit,
    )


def _month_bound(
    year: int, month: int, *, covers_full_unit: bool = False
) -> TemporalBound:
    last_day = calendar.monthrange(year, month)[1]
    return TemporalBound(
        raw_expression=f"{year:04d}-{month:02d}",
        precision=TemporalPrecision.MONTH,
        earliest=datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc),
        latest=datetime(year, month, last_day, 23, 59, 59, 999999, tzinfo=timezone.utc),
        covers_full_unit=covers_full_unit,
    )


def _day_bound(year: int, month: int, day: int) -> TemporalBound:
    start = datetime(year, month, day, 0, 0, 0, tzinfo=timezone.utc)
    end = datetime(year, month, day, 23, 59, 59, 999999, tzinfo=timezone.utc)
    return TemporalBound(
        raw_expression=f"{year:04d}-{month:02d}-{day:02d}",
        precision=TemporalPrecision.EXACT,
        asserted_date=start,
        earliest=start,
        latest=end,
    )


def _make_ref(
    *,
    original_text: str,
    subject: str = "user",
    predicate: str = "employer",
    value: str = "Google",
    status: FactStatus = FactStatus.ACTIVE,
    intent: ClaimIntent = ClaimIntent.ASSERT,
    confidence: float = 0.9,
    valid_from: datetime | None = None,
    valid_until: datetime | None = None,
    temporal_start: TemporalBound | None = None,
    temporal_end: TemporalBound | None = None,
    is_ongoing: bool | None = None,
    evidence: str | None = None,
    created_at: datetime | None = None,
) -> tuple[MemoryRecord, ExtractedFact, FactReference]:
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
        evidence=evidence,
    )
    memory = MemoryRecord(
        original_text=original_text,
        created_at=created_at or datetime(2026, 3, 1, tzinfo=timezone.utc),
        extracted_facts=[fact],
    )
    return memory, fact, FactReference.from_record(memory, fact)


@pytest.fixture
def detector() -> ConflictDetectionService:
    return ConflictDetectionService()


# --- Normalization, adapter, and scope classification ---


def test_normalization_and_scope_classification_helpers() -> None:
    """Subject, value, adapter, and retraction scope helpers enforce exact rules."""
    assert normalize_subject_key("  Alice\u00a0 ") == "alice"
    assert normalize_fact_value("  Staff\t\n Engineer  ") == "staff engineer"
    assert normalize_fact_value("Ｇｏｏｇｌｅ") == "google"

    with pytest.raises(TypeError):
        normalize_subject_key(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        normalize_subject_key("   ")
    with pytest.raises(TypeError):
        normalize_fact_value(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        normalize_fact_value("  \t ")

    _, _, unscoped = _make_ref(
        original_text="I never worked at Google.",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
    )
    _, _, scoped_year = _make_ref(
        original_text="I did not work at Google in 2020.",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2020),
    )
    _, _, scoped_raw = _make_ref(
        original_text="I did not work at Google during college.",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
        temporal_start=TemporalBound(
            raw_expression="during college", precision=TemporalPrecision.UNKNOWN
        ),
    )

    assert classify_retraction_scope(unscoped) is RetractionScope.UNSCOPED
    assert classify_retraction_scope(scoped_year) is RetractionScope.SCOPED_BOUNDED
    assert classify_retraction_scope(scoped_raw) is RetractionScope.SCOPED_UNPARSED

    adapted = fact_reference_to_extracted_fact(scoped_year)
    assert adapted.id == scoped_year.fact_id
    assert adapted.status is FactStatus.RETRACTED
    assert adapted.intent is ClaimIntent.RETRACT
    assert adapted.temporal_start == scoped_year.temporal_start


# --- UPDATE vs HISTORICAL_CHANGE ---


def test_update_for_historical_facts_in_chronological_disjoint_before_order(
    detector: ConflictDetectionService,
) -> None:
    """Existing Delhi (2020, EXPIRED) vs Incoming Mumbai (2023, EXPIRED) yields UPDATE."""
    _, _, delhi_2020 = _make_ref(
        original_text="I lived in Delhi in 2020.",
        predicate="location",
        value="Delhi",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2020),
        # Deliberately inverted created_at to verify it never influences classification
        created_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
    )
    _, _, mumbai_2023 = _make_ref(
        original_text="I lived in Mumbai in 2023.",
        predicate="lives_in",
        value="Mumbai",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2023),
        temporal_end=_year_bound(2023),
        created_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
    )

    conflicts = detector.detect(mumbai_2023, [delhi_2020])
    assert len(conflicts) == 1
    c = conflicts[0]
    assert c.conflict_type is ConflictType.UPDATE
    assert c.status is ConflictStatus.OPEN
    assert c.decision is None
    assert c.predicate == "location"
    assert c.existing_fact == delhi_2020
    assert c.incoming_fact == mumbai_2023
    assert c.temporal_comparison.relation is TemporalRelation.DISJOINT_BEFORE


def test_historical_change_for_active_incoming_fact_with_earlier_explicit_bounds(
    detector: ConflictDetectionService,
) -> None:
    """Existing Microsoft (2024, ACTIVE) vs Incoming Google (2020, bounded ACTIVE) yields HISTORICAL_CHANGE."""
    _, _, microsoft_2024 = _make_ref(
        original_text="I have worked at Microsoft since 2024.",
        predicate="employer",
        value="Microsoft",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2024),
    )
    _, _, google_2020 = _make_ref(
        original_text="I worked at Google in 2020.",
        predicate="works_at",
        value="Google",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2020),
        is_ongoing=False,
    )

    conflicts = detector.detect(google_2020, [microsoft_2024])
    assert len(conflicts) == 1
    assert conflicts[0].conflict_type is ConflictType.HISTORICAL_CHANGE
    assert conflicts[0].temporal_comparison.relation is TemporalRelation.DISJOINT_AFTER
    assert conflicts[0].status is ConflictStatus.OPEN


def test_unknown_temporal_relation_never_infers_update_historical_change_or_contradiction(
    detector: ConflictDetectionService,
) -> None:
    """EXPIRED historical fact vs ACTIVE unknown-start produces UNKNOWN relation and no conflict."""
    _, _, active_unknown = _make_ref(
        original_text="I work at Microsoft.",
        predicate="employer",
        value="Microsoft",
        status=FactStatus.ACTIVE,
    )
    _, _, expired_2020 = _make_ref(
        original_text="I worked at Google in 2020.",
        predicate="employer",
        value="Google",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2020),
    )

    assert detector.detect(expired_2020, [active_unknown]) == []
    assert detector.detect(active_unknown, [expired_2020]) == []


def test_adjacent_half_open_exact_timestamps_yield_update_not_contradiction(
    detector: ConflictDetectionService,
) -> None:
    """Half-open [Mar 1, Mar 15) followed by [Mar 15, Apr 1) is DISJOINT_BEFORE -> UPDATE."""
    _, _, first = _make_ref(
        original_text="I lived in Bangalore from Mar 1 to Mar 15.",
        predicate="location",
        value="Bangalore",
        status=FactStatus.EXPIRED,
        valid_from=datetime(2026, 3, 1, tzinfo=timezone.utc),
        valid_until=datetime(2026, 3, 15, tzinfo=timezone.utc),
    )
    _, _, second = _make_ref(
        original_text="I live in Mumbai starting Mar 15.",
        predicate="location",
        value="Mumbai",
        status=FactStatus.ACTIVE,
        valid_from=datetime(2026, 3, 15, tzinfo=timezone.utc),
    )

    conflicts = detector.detect(second, [first])
    assert len(conflicts) == 1
    assert conflicts[0].conflict_type is ConflictType.UPDATE
    assert conflicts[0].temporal_comparison.relation is TemporalRelation.DISJOINT_BEFORE


# --- CONTRADICTION: Definite vs Possible ---


def test_active_unknown_start_vs_dated_active_emits_possible_contradiction(
    detector: ConflictDetectionService,
) -> None:
    """ACTIVE location=Mumbai (unknown start) vs ACTIVE location=Delhi (Mar 2026) -> POSSIBLE CONTRADICTION."""
    _, _, mumbai_unknown = _make_ref(
        original_text="I live in Mumbai.",
        predicate="location",
        value="Mumbai",
        status=FactStatus.ACTIVE,
        confidence=0.2,
    )
    _, _, delhi_mar = _make_ref(
        original_text="I moved to Delhi in March 2026.",
        predicate="lives_in",
        value="Delhi",
        status=FactStatus.ACTIVE,
        temporal_start=_month_bound(2026, 3),
        confidence=0.95,
    )

    conflicts = detector.detect(delhi_mar, [mumbai_unknown])
    assert len(conflicts) == 1
    c = conflicts[0]
    assert c.conflict_type is ConflictType.CONTRADICTION
    assert c.temporal_comparison.relation is TemporalRelation.OVERLAPPING
    assert c.temporal_comparison.certainty is OverlapCertainty.POSSIBLE
    # Original evidence and confidence preserved; no auto-resolution
    assert c.existing_fact.confidence == 0.2
    assert c.incoming_fact.confidence == 0.95
    assert c.status is ConflictStatus.OPEN
    assert c.decision is None


def test_definite_and_same_coarse_bucket_possible_contradictions(
    detector: ConflictDetectionService,
) -> None:
    """Distinguishes DEFINITE overlap from SAME_COARSE_BUCKET POSSIBLE overlap."""
    _, _, role_a = _make_ref(
        original_text="I worked as Engineer from 2024.",
        predicate="role",
        value="Engineer",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2024),
    )
    _, _, role_b = _make_ref(
        original_text="I worked as Manager starting 2025.",
        predicate="job_title",
        value="Manager",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2025),
    )
    definite_conflicts = detector.detect(role_b, [role_a])
    assert len(definite_conflicts) == 1
    assert definite_conflicts[0].conflict_type is ConflictType.CONTRADICTION
    assert definite_conflicts[0].temporal_comparison.certainty is OverlapCertainty.DEFINITE
    assert definite_conflicts[0].predicate == "role"

    _, _, bangalore_mar = _make_ref(
        original_text="I stopped living in Bangalore in March 2026.",
        predicate="location",
        value="Bangalore",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
        temporal_end=_month_bound(2026, 3),
    )
    _, _, mumbai_mar = _make_ref(
        original_text="I started living in Mumbai in March 2026.",
        predicate="location",
        value="Mumbai",
        status=FactStatus.ACTIVE,
        temporal_start=_month_bound(2026, 3),
    )
    coarse_conflicts = detector.detect(mumbai_mar, [bangalore_mar])
    assert len(coarse_conflicts) == 1
    assert coarse_conflicts[0].conflict_type is ConflictType.CONTRADICTION
    assert (
        coarse_conflicts[0].temporal_comparison.relation
        is TemporalRelation.SAME_COARSE_BUCKET
    )
    assert coarse_conflicts[0].temporal_comparison.certainty is OverlapCertainty.POSSIBLE


# --- Scoped vs Unscoped RETRACTION & Reassertion ---


def test_unscoped_retraction_withdraws_historical_active_and_tentative_facts(
    detector: ConflictDetectionService,
) -> None:
    """Unscoped 'I never worked at Google' retracts matching non-retracted claims across statuses."""
    _, _, active = _make_ref(
        original_text="I work at Google.", value="Google", status=FactStatus.ACTIVE
    )
    _, _, conflicting = _make_ref(
        original_text="I might work at Google and Microsoft.",
        value="Google",
        status=FactStatus.CONFLICTING,
    )
    _, _, expired = _make_ref(
        original_text="I worked at Google in 2020.",
        value="Google",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2020),
    )
    _, _, superseded = _make_ref(
        original_text="I left Google.",
        value="Google",
        status=FactStatus.SUPERSEDED,
        intent=ClaimIntent.TERMINATE,
        temporal_end=_year_bound(2022),
    )
    _, _, tentative = _make_ref(
        original_text="Maybe I will work at Google.",
        value="Google",
        status=FactStatus.TENTATIVE,
    )
    _, _, different_val = _make_ref(
        original_text="I work at Microsoft.",
        value="Microsoft",
        status=FactStatus.ACTIVE,
    )
    _, _, unscoped_retract = _make_ref(
        original_text="I never worked at Google.",
        predicate="works_at",
        value="  google  ",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
    )

    conflicts = detector.detect(
        unscoped_retract,
        [active, conflicting, expired, superseded, tentative, different_val],
    )
    assert len(conflicts) == 5
    assert all(c.conflict_type is ConflictType.RETRACTION for c in conflicts)
    assert {c.existing_fact.fact_id for c in conflicts} == {
        active.fact_id,
        conflicting.fact_id,
        expired.fact_id,
        superseded.fact_id,
        tentative.fact_id,
    }


def test_scoped_retraction_respects_overlap_coarse_disjoint_and_unknown(
    detector: ConflictDetectionService,
) -> None:
    """Scoped retraction matches OVERLAPPING/SAME_COARSE_BUCKET only, never DISJOINT or UNKNOWN."""
    _, _, active_unknown = _make_ref(
        original_text="I work at Google.", value="Google", status=FactStatus.ACTIVE
    )
    _, _, active_2024 = _make_ref(
        original_text="I started at Google in 2024.",
        value="Google",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2024),
    )
    _, _, active_2019 = _make_ref(
        original_text="I started at Google in 2019.",
        value="Google",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2019),
    )
    _, _, expired_2020 = _make_ref(
        original_text="I worked at Google in 2020.",
        value="Google",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2020),
    )

    _, _, scoped_2020 = _make_ref(
        original_text="I did not work at Google in 2020.",
        value="Google",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2020),
    )
    _, _, unparsed_scoped = _make_ref(
        original_text="I did not work at Google during college.",
        value="Google",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
        temporal_start=TemporalBound(
            raw_expression="during college", precision=TemporalPrecision.UNKNOWN
        ),
    )

    conflicts = detector.detect(
        scoped_2020, [active_unknown, active_2024, active_2019, expired_2020]
    )
    matched_ids = {c.existing_fact.fact_id for c in conflicts}
    # active_2019 overlaps 2020 (DEFINITE); expired_2020 shares YEAR 2020 bucket (POSSIBLE)
    assert matched_ids == {active_2019.fact_id, expired_2020.fact_id}
    assert all(c.conflict_type is ConflictType.RETRACTION for c in conflicts)

    by_id = {c.existing_fact.fact_id: c for c in conflicts}
    assert by_id[active_2019.fact_id].temporal_comparison.certainty is OverlapCertainty.DEFINITE
    assert by_id[expired_2020.fact_id].temporal_comparison.relation is TemporalRelation.SAME_COARSE_BUCKET
    assert by_id[expired_2020.fact_id].temporal_comparison.certainty is OverlapCertainty.POSSIBLE

    # Conservative SCOPED_UNPARSED retraction does not blind-retract UNKNOWN assertions
    assert detector.detect(unparsed_scoped, [active_unknown, expired_2020]) == []


def test_repeated_retraction_and_reassertion_of_retracted_facts(
    detector: ConflictDetectionService,
) -> None:
    """Repeated matching retractions produce DUPLICATE; reasserting retracted claims checks scope."""
    _, _, unscoped_retracted = _make_ref(
        original_text="I never worked at Google.",
        value="Google",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
    )
    _, _, unscoped_repeat = _make_ref(
        original_text="I definitely never worked at Google.",
        value="Google",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
    )
    _, _, scoped_retracted_2020 = _make_ref(
        original_text="I did not work at Google in 2020.",
        value="Google",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2020),
    )
    _, _, scoped_repeat_2020 = _make_ref(
        original_text="Once again, I was not at Google in 2020.",
        value="Google",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2020),
    )

    repeat_unscoped = detector.detect(unscoped_repeat, [unscoped_retracted])
    assert len(repeat_unscoped) == 1
    assert repeat_unscoped[0].conflict_type is ConflictType.DUPLICATE

    repeat_scoped = detector.detect(scoped_repeat_2020, [scoped_retracted_2020])
    assert len(repeat_scoped) == 1
    assert repeat_scoped[0].conflict_type is ConflictType.DUPLICATE

    # Scoped repeat vs UNKNOWN relation (scoped 2020 vs unscoped retracted) -> no conflict
    assert detector.detect(scoped_repeat_2020, [unscoped_retracted]) == []

    # Reasserting Google in 2026: contradicts unscoped 'never', does NOT contradict 2020-scoped denial
    _, _, assert_2026 = _make_ref(
        original_text="I started at Google in March 2026.",
        value="Google",
        status=FactStatus.ACTIVE,
        temporal_start=_month_bound(2026, 3),
    )
    _, _, assert_2020 = _make_ref(
        original_text="I worked at Google in 2020.",
        value="Google",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2020),
    )
    _, _, assert_unknown = _make_ref(
        original_text="I work at Google.",
        value="Google",
        status=FactStatus.ACTIVE,
    )

    reassert_vs_unscoped = detector.detect(assert_2026, [unscoped_retracted])
    assert len(reassert_vs_unscoped) == 1
    assert reassert_vs_unscoped[0].conflict_type is ConflictType.CONTRADICTION

    # Undated ACTIVE reassertion vs scoped 2020 retraction yields UNKNOWN -> no conflict
    assert detector.detect(assert_unknown, [scoped_retracted_2020]) == []
    assert detector.detect(assert_2026, [scoped_retracted_2020]) == []

    reassert_vs_scoped = detector.detect(assert_2020, [scoped_retracted_2020])
    assert len(reassert_vs_scoped) == 1
    assert reassert_vs_scoped[0].conflict_type is ConflictType.CONTRADICTION


# --- TERMINATION rules ---


def test_termination_multi_period_disjoint_protection_ambiguous_and_repeated(
    detector: ConflictDetectionService,
) -> None:
    """Termination handles recurring stints, disjoint later periods, ambiguity, and repeats."""
    _, _, past_ended = _make_ref(
        original_text="I worked at Google in 2018-2020.",
        value="Google",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2018),
        temporal_end=_year_bound(2020),
    )
    _, _, active_2024 = _make_ref(
        original_text="I rejoined Google in 2024.",
        value="Google",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2024),
    )
    _, _, conflicting_google = _make_ref(
        original_text="I am at Google.",
        value="Google",
        status=FactStatus.CONFLICTING,
    )
    _, _, tentative_google = _make_ref(
        original_text="I might join Google.",
        value="Google",
        status=FactStatus.TENTATIVE,
    )
    _, _, retracted_google = _make_ref(
        original_text="I never worked at Google.",
        value="Google",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
    )
    _, _, terminate_2025 = _make_ref(
        original_text="I stopped working at Google in 2025.",
        value="Google",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
        temporal_end=_year_bound(2025),
    )

    conflicts = detector.detect(
        terminate_2025,
        [past_ended, active_2024, conflicting_google, tentative_google, retracted_google],
    )
    # Both plausible ACTIVE and CONFLICTING targets are preserved; EXPIRED/TENTATIVE/RETRACTED skipped
    assert len(conflicts) == 2
    assert all(c.conflict_type is ConflictType.TERMINATION for c in conflicts)
    assert {c.existing_fact.fact_id for c in conflicts} == {
        active_2024.fact_id,
        conflicting_google.fact_id,
    }

    # Never terminate a later, definitely disjoint active stint (2026.. vs 2022 end)
    _, _, active_2026 = _make_ref(
        original_text="I joined Google in 2026.",
        value="Google",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2026),
    )
    _, _, terminate_2022 = _make_ref(
        original_text="I quit Google in 2022.",
        value="Google",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
        temporal_end=_year_bound(2022),
    )
    assert detector.detect(terminate_2022, [active_2026]) == []

    # Untimed termination ("I no longer work at Google") yields UNKNOWN relation -> TERMINATION
    _, _, untimed_terminate = _make_ref(
        original_text="I no longer work at Google.",
        value="Google",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
    )
    untimed_hits = detector.detect(untimed_terminate, [active_2026])
    assert len(untimed_hits) == 1
    assert untimed_hits[0].conflict_type is ConflictType.TERMINATION

    # Repeated untimed termination vs untimed termination produces DUPLICATE
    _, _, untimed_terminate_2 = _make_ref(
        original_text="I quit my job at Google.",
        value="Google",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
    )
    repeat_untimed = detector.detect(untimed_terminate_2, [untimed_terminate])
    assert len(repeat_untimed) == 1
    assert repeat_untimed[0].conflict_type is ConflictType.DUPLICATE

    # Distinct explicit termination dates (YEAR 2022 vs YEAR 2025) are NOT DUPLICATE
    assert detector.detect(terminate_2025, [terminate_2022]) == []
    # Undated termination vs dated termination cannot be compared reliably -> NOT DUPLICATE
    assert detector.detect(untimed_terminate, [terminate_2025]) == []
    # Compatible explicit end ranges (MONTH 2025-03 within YEAR 2025) yield DUPLICATE
    _, _, terminate_mar_2025 = _make_ref(
        original_text="I stopped working at Google in March 2025.",
        value="Google",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
        temporal_end=_month_bound(2025, 3),
    )
    repeat_dated = detector.detect(terminate_mar_2025, [terminate_2025])
    assert len(repeat_dated) == 1
    assert repeat_dated[0].conflict_type is ConflictType.DUPLICATE

    # Exact distinct termination days are NOT DUPLICATE
    _, _, term_day_10 = _make_ref(
        original_text="I left Google on 2025-03-10.",
        value="Google",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
        temporal_end=_day_bound(2025, 3, 10),
    )
    _, _, term_day_15 = _make_ref(
        original_text="I left Google on 2025-03-15.",
        value="Google",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
        temporal_end=_day_bound(2025, 3, 15),
    )
    assert detector.detect(term_day_15, [term_day_10]) == []

    # DISJOINT_BEFORE termination (terminated [2024..2025] after bounded stint [2020..2022]) -> no conflict
    _, _, bounded_active_old = _make_ref(
        original_text="I worked at Google from 2020 to 2022.",
        value="Google",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2022),
        is_ongoing=False,
    )
    _, _, terminate_2024_2025 = _make_ref(
        original_text="My 2024-2025 stint at Google ended.",
        value="Google",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
        temporal_start=_year_bound(2024),
        temporal_end=_year_bound(2025),
    )
    assert detector.detect(terminate_2024_2025, [bounded_active_old]) == []


# --- Duplicates, Multi-valued, Tentative, Subjects, Provenance, Intra-memory, Ordering ---


def test_duplicate_detection_preserves_evidence_and_skips_disjoint_recurring_stints(
    detector: ConflictDetectionService,
) -> None:
    """Compatible same-value assertions yield DUPLICATE; disjoint stints yield no conflict."""
    _, _, existing_2025 = _make_ref(
        original_text="First memory mentioning Google.",
        predicate="works_at",
        value="Google",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2025),
        temporal_end=_year_bound(2025),
        evidence="I worked at Google in 2025.",
    )
    _, _, incoming_mar_2025 = _make_ref(
        original_text="Second memory mentioning Google.",
        predicate="employed_at",
        value="  google  ",
        status=FactStatus.EXPIRED,
        temporal_start=_month_bound(2025, 3),
        temporal_end=_month_bound(2025, 3),
        evidence="I was at Google in March 2025.",
    )
    _, _, disjoint_2020 = _make_ref(
        original_text="Earlier Google stint.",
        predicate="employer",
        value="Google",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2020),
    )

    dups = detector.detect(incoming_mar_2025, [existing_2025, disjoint_2020])
    assert len(dups) == 1
    assert dups[0].conflict_type is ConflictType.DUPLICATE
    assert dups[0].existing_fact.evidence == "I worked at Google in 2025."
    assert dups[0].incoming_fact.evidence == "I was at Google in March 2025."
    assert dups[0].predicate == "employer"


def test_multi_valued_and_unknown_predicates_and_subject_isolation(
    detector: ConflictDetectionService,
) -> None:
    """MULTI_VALUED/unknown predicates allow multiple values; differing subjects stay isolated."""
    _, _, python_skill = _make_ref(
        original_text="I know Python.", predicate="skill", value="Python"
    )
    _, _, rust_skill = _make_ref(
        original_text="I know Rust.", predicate="skills", value="Rust"
    )
    assert detector.detect(rust_skill, [python_skill]) == []

    # 'position' defaults to MULTI_VALUED (not aliased to 'role')
    _, _, pos_a = _make_ref(
        original_text="I play forward.", predicate="position", value="Forward"
    )
    _, _, pos_b = _make_ref(
        original_text="I am board chair.", predicate="position", value="Board Chair"
    )
    assert detector.detect(pos_b, [pos_a]) == []

    # MULTI_VALUED still emits DUPLICATE, TERMINATION, and RETRACTION
    _, _, peanuts = _make_ref(
        original_text="I am allergic to peanuts.",
        predicate="allergic_to",
        value="peanuts",
    )
    _, _, peanuts_dup = _make_ref(
        original_text="Peanuts give me allergies.",
        predicate="allergies",
        value="Peanuts",
    )
    _, _, stop_peanuts = _make_ref(
        original_text="I am no longer allergic to peanuts.",
        predicate="allergy",
        value="Peanuts",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
    )
    _, _, french = _make_ref(
        original_text="I speak French.",
        predicate="speaks_language",
        value="French",
    )
    _, _, never_french = _make_ref(
        original_text="I never spoke French.",
        predicate="speaks",
        value="french",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
    )
    dup_mv = detector.detect(peanuts_dup, [peanuts])
    assert len(dup_mv) == 1
    assert dup_mv[0].conflict_type is ConflictType.DUPLICATE
    term = detector.detect(stop_peanuts, [peanuts])
    assert len(term) == 1
    assert term[0].conflict_type is ConflictType.TERMINATION
    retr_mv = detector.detect(never_french, [french])
    assert len(retr_mv) == 1
    assert retr_mv[0].conflict_type is ConflictType.RETRACTION

    # Different subjects never conflict
    _, _, alice_google = _make_ref(
        original_text="Alice works at Google.", subject="alice", value="Google"
    )
    _, _, bob_ms = _make_ref(
        original_text="Bob works at Microsoft.", subject="bob", value="Microsoft"
    )
    assert detector.detect(bob_ms, [alice_google]) == []


def test_tentative_facts_rules(detector: ConflictDetectionService) -> None:
    """Tentative facts corroborate matching tentative facts but never create contradictions."""
    _, _, active_delhi = _make_ref(
        original_text="I live in Delhi.", predicate="location", value="Delhi"
    )
    _, _, tentative_mumbai = _make_ref(
        original_text="I might move to Mumbai.",
        predicate="location",
        value="Mumbai",
        status=FactStatus.TENTATIVE,
    )
    _, _, tentative_mumbai_dup = _make_ref(
        original_text="Maybe I'll move to Mumbai.",
        predicate="lives_in",
        value="Mumbai",
        status=FactStatus.TENTATIVE,
    )
    _, _, tentative_delhi_same = _make_ref(
        original_text="Maybe I live in Delhi.",
        predicate="location",
        value="Delhi",
        status=FactStatus.TENTATIVE,
    )

    # Tentative vs confirmed (different or same value) -> no conflict
    assert detector.detect(tentative_mumbai, [active_delhi]) == []
    assert detector.detect(active_delhi, [tentative_mumbai]) == []
    assert detector.detect(tentative_delhi_same, [active_delhi]) == []

    # Tentative vs tentative different values -> no conflict
    assert detector.detect(tentative_delhi_same, [tentative_mumbai]) == []

    # Tentative vs tentative identical value -> DUPLICATE
    dup = detector.detect(tentative_mumbai_dup, [tentative_mumbai])
    assert len(dup) == 1
    assert dup[0].conflict_type is ConflictType.DUPLICATE


def test_detect_from_record_and_detect_for_memory_intra_memory_rules(
    detector: ConflictDetectionService,
) -> None:
    """Provenance wrappers verify records, suppress paired transitions, and catch intra-memory conflicts."""
    prior_mem = MemoryRecord(
        original_text="I live in Bangalore.",
        extracted_facts=[
            ExtractedFact(subject="user", predicate="location", value="Bangalore")
        ],
    )

    # 1. Explicit move transition within a single MemoryRecord
    old_loc = ExtractedFact(
        subject="user",
        predicate="location",
        value="Bangalore",
        status=FactStatus.SUPERSEDED,
        intent=ClaimIntent.TERMINATE,
        temporal_end=_month_bound(2026, 3),
    )
    new_loc = ExtractedFact(
        subject="user",
        predicate="location",
        value="Mumbai",
        status=FactStatus.ACTIVE,
        temporal_start=_month_bound(2026, 3),
    )
    move_mem = MemoryRecord(
        original_text="I moved from Bangalore to Mumbai in March 2026.",
        extracted_facts=[old_loc, new_loc],
    )

    from_rec = detector.detect_from_record(move_mem, old_loc, [prior_mem])
    assert len(from_rec) == 1
    assert from_rec[0].conflict_type is ConflictType.TERMINATION

    # Paired (old_loc, new_loc) inside move_mem is suppressed; external hits against prior_mem still emit
    mem_conflicts = detector.detect_for_memory(move_mem, [prior_mem])
    assert {c.conflict_type for c in mem_conflicts} == {
        ConflictType.TERMINATION,
        ConflictType.CONTRADICTION,
    }
    assert all(
        {c.existing_fact.fact_id, c.incoming_fact.fact_id} != {old_loc.id, new_loc.id}
        for c in mem_conflicts
    )

    # 2. Conflicting ACTIVE facts inside the SAME MemoryRecord are NOT suppressed
    c_a = ExtractedFact(subject="user", predicate="employer", value="Google")
    c_b = ExtractedFact(subject="user", predicate="employer", value="Microsoft")
    bad_mem = MemoryRecord(
        original_text="I work at Google and I work at Microsoft.",
        extracted_facts=[c_a, c_b],
    )
    intra = detector.detect_for_memory(bad_mem)
    assert len(intra) == 1
    assert intra[0].conflict_type is ConflictType.CONTRADICTION

    # Self-conflict is always skipped
    ref_a = FactReference.from_record(bad_mem, c_a)
    assert detector.detect(ref_a, [ref_a]) == []


def test_deterministic_ordering_custom_registry_and_input_validation() -> None:
    """Output ordering is independent of iterable order; custom registries & error guards work."""
    custom_registry = PredicateRegistry(
        specs=[
            PredicateSpec(
                canonical_name="home_planet",
                cardinality=PredicateCardinality.SINGLE_VALUED,
            )
        ]
    )
    custom_detector = ConflictDetectionService(predicate_registry=custom_registry)

    _, _, earth = _make_ref(
        original_text="I live on Earth.", predicate="home_planet", value="Earth"
    )
    _, _, mars = _make_ref(
        original_text="I live on Mars.", predicate="home_planet", value="Mars"
    )
    _, _, venus = _make_ref(
        original_text="I live on Venus.", predicate="home_planet", value="Venus"
    )

    # Custom predicate triggers CONTRADICTION in custom registry, not DEFAULT_PREDICATE_REGISTRY
    assert DEFAULT_PREDICATE_REGISTRY.get_cardinality("home_planet") is PredicateCardinality.MULTI_VALUED
    assert ConflictDetectionService().detect(mars, [earth]) == []

    forward = custom_detector.detect(venus, [earth, mars, earth])
    reverse = custom_detector.detect(venus, [mars, earth])
    assert len(forward) == 2  # duplicate earth reference deduplicated
    assert [(c.existing_fact.fact_id, c.conflict_type) for c in forward] == [
        (c.existing_fact.fact_id, c.conflict_type) for c in reverse
    ]

    with pytest.raises(TypeError):
        custom_detector.detect("not-a-ref", [])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        custom_detector.detect(venus, "bad-iterable")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        custom_detector.detect(venus, [object()])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        custom_detector.detect_from_record("bad-mem", FactReference.model_construct())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="does not belong"):
        orphan = ExtractedFact(subject="user", predicate="home_planet", value="Pluto")
        mem = MemoryRecord(original_text="Other text.")
        custom_detector.detect_from_record(mem, orphan)

    # Sanity check: verify inputs remained unmutated
    assert earth.value == "Earth"
    assert mars.value == "Mars"
    assert uuid4() != earth.fact_id


def test_nfkc_and_casefold_subject_compatibility_prevents_crash(
    detector: ConflictDetectionService,
) -> None:
    """Compatibility-variant subjects ('Ａｌｉｃｅ' vs 'Alice') never raise ValidationError."""
    _, _, fullwidth_alice = _make_ref(
        original_text="Fullwidth Alice works at Google.",
        subject="Ａｌｉｃｅ",
        value="Google",
    )
    _, _, ascii_alice = _make_ref(
        original_text="ASCII Alice works at Microsoft.",
        subject="Alice",
        value="Microsoft",
    )
    _, _, lower_alice = _make_ref(
        original_text="Lowercase alice works at Apple.",
        subject="alice",
        value="Apple",
    )

    # Different Unicode forms do not falsely match and crash ConflictRecord construction
    assert detector.detect(ascii_alice, [fullwidth_alice]) == []
    assert fullwidth_alice.subject == "Ａｌｉｃｅ"
    assert ascii_alice.subject == "Alice"

    # Case-only differences ('Alice' vs 'alice') match safely and satisfy ConflictRecord invariants
    case_conflicts = detector.detect(ascii_alice, [lower_alice])
    assert len(case_conflicts) == 1
    assert case_conflicts[0].conflict_type is ConflictType.CONTRADICTION
    assert case_conflicts[0].existing_fact.subject == "alice"
    assert case_conflicts[0].incoming_fact.subject == "Alice"


def test_punctuation_only_candidate_predicates_skipped_safely(
    detector: ConflictDetectionService,
) -> None:
    """Noise predicates ('---', '???') on existing facts do not break valid detection."""
    _, _, dash_noise = _make_ref(
        original_text="Malformed fact 1.", predicate="---", value="noise1"
    )
    _, _, qmark_noise = _make_ref(
        original_text="Malformed fact 2.", predicate="???", value="noise2"
    )
    _, _, valid_google = _make_ref(
        original_text="I work at Google.", predicate="employer", value="Google"
    )
    _, _, valid_ms = _make_ref(
        original_text="I work at Microsoft.", predicate="employer", value="Microsoft"
    )

    conflicts = detector.detect(valid_ms, [dash_noise, valid_google, qmark_noise])
    assert len(conflicts) == 1
    assert conflicts[0].conflict_type is ConflictType.CONTRADICTION
    assert conflicts[0].existing_fact == valid_google

    # Invalid incoming predicate still surfaces explicit ValueError
    with pytest.raises(ValueError, match="punctuation-only"):
        detector.detect(dash_noise, [valid_google])


def test_intra_memory_order_independence_and_wrappers(
    detector: ConflictDetectionService,
) -> None:
    """detect_for_memory is invariant to extracted_facts list order and handles options."""
    # 1. Two disjoint historical facts in one memory produce identical UPDATE regardless of order
    delhi_2020 = ExtractedFact(
        subject="user",
        predicate="location",
        value="Delhi",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2020),
    )
    mumbai_2023 = ExtractedFact(
        subject="user",
        predicate="location",
        value="Mumbai",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2023),
        temporal_end=_year_bound(2023),
    )
    mem_chron = MemoryRecord(
        original_text="I lived in Delhi in 2020 and Mumbai in 2023.",
        extracted_facts=[delhi_2020, mumbai_2023],
    )
    mem_rev = MemoryRecord(
        original_text="I lived in Mumbai in 2023 and Delhi in 2020.",
        extracted_facts=[mumbai_2023, delhi_2020],
    )

    c_chron = detector.detect_for_memory(mem_chron)
    c_rev = detector.detect_for_memory(mem_rev)
    assert len(c_chron) == 1
    assert len(c_rev) == 1
    assert c_chron[0].conflict_type is ConflictType.UPDATE
    assert c_rev[0].conflict_type is ConflictType.UPDATE
    assert c_chron[0].existing_fact.fact_id == delhi_2020.id
    assert c_chron[0].incoming_fact.fact_id == mumbai_2023.id
    assert c_rev[0].existing_fact.fact_id == delhi_2020.id
    assert c_rev[0].incoming_fact.fact_id == mumbai_2023.id

    # include_intra_memory=False skips intra-memory pair
    assert detector.detect_for_memory(mem_rev, include_intra_memory=False) == []

    # Empty incoming memory emits no conflicts
    empty_mem = MemoryRecord(original_text="Nothing factual here.", extracted_facts=[])
    assert detector.detect_for_memory(empty_mem, [mem_chron]) == []

    # Malformed same-value (TERMINATE/SUPERSEDED + ASSERT/ACTIVE) is NOT silently suppressed
    bad_dup_a = ExtractedFact(
        subject="user",
        predicate="location",
        value="Mumbai",
        status=FactStatus.SUPERSEDED,
        intent=ClaimIntent.TERMINATE,
    )
    bad_dup_b = ExtractedFact(
        subject="user",
        predicate="location",
        value="Mumbai",
        status=FactStatus.ACTIVE,
        intent=ClaimIntent.ASSERT,
    )
    malformed_mem = MemoryRecord(
        original_text="Left Mumbai and live in Mumbai.",
        extracted_facts=[bad_dup_a, bad_dup_b],
    )
    malformed_conflicts = detector.detect_for_memory(malformed_mem)
    assert len(malformed_conflicts) == 1
    assert malformed_conflicts[0].conflict_type is ConflictType.TERMINATION
    assert malformed_conflicts[0].existing_fact.fact_id == bad_dup_b.id
    assert malformed_conflicts[0].incoming_fact.fact_id == bad_dup_a.id

    # detect_from_record supports explicit existing_references
    _, _, existing_ref = _make_ref(
        original_text="I live in Delhi.", predicate="location", value="Delhi"
    )
    inc_fact = ExtractedFact(subject="user", predicate="location", value="Pune")
    inc_mem = MemoryRecord(original_text="I live in Pune.", extracted_facts=[inc_fact])
    via_refs = detector.detect_from_record(
        inc_mem, inc_fact, existing_references=[existing_ref]
    )
    assert len(via_refs) == 1
    assert via_refs[0].conflict_type is ConflictType.CONTRADICTION


def test_exact_day_vs_month_and_symmetric_classifications(
    detector: ConflictDetectionService,
) -> None:
    """Exact-day vs month comparisons and symmetric contradiction/duplicate hold."""
    _, _, mar_day = _make_ref(
        original_text="I visited Paris on 2026-03-15.",
        predicate="location",
        value="Paris",
        status=FactStatus.EXPIRED,
        temporal_start=_day_bound(2026, 3, 15),
        temporal_end=_day_bound(2026, 3, 15),
    )
    _, _, mar_month = _make_ref(
        original_text="I lived in Berlin in March 2026.",
        predicate="location",
        value="Berlin",
        status=FactStatus.EXPIRED,
        temporal_start=_month_bound(2026, 3, covers_full_unit=True),
        temporal_end=_month_bound(2026, 3, covers_full_unit=True),
    )
    _, _, next_day = _make_ref(
        original_text="I moved to Rome on 2026-03-16.",
        predicate="location",
        value="Rome",
        status=FactStatus.EXPIRED,
        valid_from=datetime(2026, 3, 16, 0, 0, tzinfo=timezone.utc),
        valid_until=datetime(2026, 3, 16, 0, 0, tzinfo=timezone.utc) + timedelta(hours=12),
    )

    # Exact day inside full-month span -> DEFINITE CONTRADICTION symmetrically
    c_lr = detector.detect(mar_day, [mar_month])
    c_rl = detector.detect(mar_month, [mar_day])
    assert len(c_lr) == 1 and len(c_rl) == 1
    assert c_lr[0].conflict_type is ConflictType.CONTRADICTION
    assert c_rl[0].conflict_type is ConflictType.CONTRADICTION
    assert c_lr[0].temporal_comparison.certainty is OverlapCertainty.DEFINITE
    assert c_rl[0].temporal_comparison.certainty is OverlapCertainty.DEFINITE

    # Disjoint exact day 2026-03-15 vs 2026-03-16 -> UPDATE vs HISTORICAL_CHANGE
    assert detector.detect(next_day, [mar_day])[0].conflict_type is ConflictType.UPDATE
    assert detector.detect(mar_day, [next_day])[0].conflict_type is ConflictType.HISTORICAL_CHANGE

    # Symmetric DUPLICATE check
    _, _, dup_mar_day = _make_ref(
        original_text="Confirmed Paris on 2026-03-15.",
        predicate="lives_in",
        value="paris",
        status=FactStatus.EXPIRED,
        temporal_start=_day_bound(2026, 3, 15),
        temporal_end=_day_bound(2026, 3, 15),
    )
    assert detector.detect(dup_mar_day, [mar_day])[0].conflict_type is ConflictType.DUPLICATE
    assert detector.detect(mar_day, [dup_mar_day])[0].conflict_type is ConflictType.DUPLICATE
