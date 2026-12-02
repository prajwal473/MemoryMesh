"""Unit tests for the MemoryMesh precision-aware temporal interval engine."""

import calendar
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from app.models.memory import (
    ExtractedFact,
    FactStatus,
    TemporalBound,
    TemporalPrecision,
)
from app.temporal import (
    OverlapCertainty,
    TemporalEnvelope,
    TemporalIntervalService,
    TemporalRelation,
)


def _month_bound(
    year: int,
    month: int,
    *,
    covers_full_unit: bool = False,
) -> TemporalBound:
    """Build a UTC month-precision TemporalBound without inventing an exact day."""
    last_day = calendar.monthrange(year, month)[1]
    return TemporalBound(
        raw_expression=f"{year:04d}-{month:02d}",
        precision=TemporalPrecision.MONTH,
        asserted_date=None,
        earliest=datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc),
        latest=datetime(year, month, last_day, 23, 59, 59, 999999, tzinfo=timezone.utc),
        covers_full_unit=covers_full_unit,
    )


def _year_bound(year: int, *, covers_full_unit: bool = False) -> TemporalBound:
    """Build a UTC year-precision TemporalBound without inventing an exact day."""
    return TemporalBound(
        raw_expression=f"{year:04d}",
        precision=TemporalPrecision.YEAR,
        asserted_date=None,
        earliest=datetime(year, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
        latest=datetime(year, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
        covers_full_unit=covers_full_unit,
    )


def _day_bound(year: int, month: int, day: int) -> TemporalBound:
    """Build a UTC exact calendar-day TemporalBound."""
    start = datetime(year, month, day, 0, 0, 0, tzinfo=timezone.utc)
    end = datetime(year, month, day, 23, 59, 59, 999999, tzinfo=timezone.utc)
    return TemporalBound(
        raw_expression=f"{year:04d}-{month:02d}-{day:02d}",
        precision=TemporalPrecision.EXACT,
        asserted_date=start,
        earliest=start,
        latest=end,
    )


def _point_bound(dt: datetime) -> TemporalBound:
    """Build a zero-width exact timestamp TemporalBound."""
    return TemporalBound(
        raw_expression=dt.isoformat(),
        precision=TemporalPrecision.EXACT,
        asserted_date=dt,
        earliest=dt,
        latest=dt,
    )


@pytest.fixture
def service() -> TemporalIntervalService:
    """Provide a fresh TemporalIntervalService instance."""
    return TemporalIntervalService()


# --- Regression tests for core interval comparison ---


def test_exact_interval_comparison_disjoint_and_overlapping(
    service: TemporalIntervalService,
) -> None:
    """Exact intervals detect DISJOINT_BEFORE, DISJOINT_AFTER, and DEFINITE overlap."""
    early = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Alpha",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        valid_until=datetime(2024, 6, 30, tzinfo=timezone.utc),
        status=FactStatus.EXPIRED,
    )
    mid = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Beta",
        valid_from=datetime(2024, 5, 1, tzinfo=timezone.utc),
        valid_until=datetime(2024, 12, 31, tzinfo=timezone.utc),
        status=FactStatus.EXPIRED,
    )
    late = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Gamma",
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        valid_until=datetime(2025, 6, 1, tzinfo=timezone.utc),
        status=FactStatus.EXPIRED,
    )

    assert service.compare(early, late) is TemporalRelation.DISJOINT_BEFORE
    assert service.compare(late, early) is TemporalRelation.DISJOINT_AFTER

    overlap = service.compare_detailed(early, mid)
    assert overlap.relation is TemporalRelation.OVERLAPPING
    assert overlap.certainty is OverlapCertainty.DEFINITE


def test_month_boundaries_march_vs_april_2026_disjoint(
    service: TemporalIntervalService,
) -> None:
    """March 2026 vs. April 2026 are strictly disjoint in both directions."""
    march = ExtractedFact(
        subject="user",
        predicate="location",
        value="Bangalore",
        temporal_start=_month_bound(2026, 3),
        temporal_end=_month_bound(2026, 3),
        status=FactStatus.EXPIRED,
    )
    april = ExtractedFact(
        subject="user",
        predicate="location",
        value="Mumbai",
        temporal_start=_month_bound(2026, 4),
        temporal_end=_month_bound(2026, 4),
        status=FactStatus.EXPIRED,
    )

    assert service.compare(march, april) is TemporalRelation.DISJOINT_BEFORE
    assert service.compare(april, march) is TemporalRelation.DISJOINT_AFTER


def test_year_boundaries_2025_vs_2026_disjoint(
    service: TemporalIntervalService,
) -> None:
    """Year 2025 vs. year 2026 are strictly disjoint."""
    year_2025 = ExtractedFact(
        subject="user",
        predicate="location",
        value="Pune",
        temporal_start=_year_bound(2025),
        temporal_end=_year_bound(2025),
        status=FactStatus.EXPIRED,
    )
    year_2026 = ExtractedFact(
        subject="user",
        predicate="location",
        value="Mumbai",
        temporal_start=_year_bound(2026),
        temporal_end=_year_bound(2026),
        status=FactStatus.EXPIRED,
    )

    assert service.compare(year_2025, year_2026) is TemporalRelation.DISJOINT_BEFORE
    assert service.compare(year_2026, year_2025) is TemporalRelation.DISJOINT_AFTER


def test_leap_year_february_boundaries(service: TemporalIntervalService) -> None:
    """Leap-year Feb 2024 includes Feb 29 and precedes Mar 1 without overlap."""
    feb_2024 = ExtractedFact(
        subject="user",
        predicate="location",
        value="Tokyo",
        temporal_start=_month_bound(2024, 2),
        temporal_end=_month_bound(2024, 2),
        status=FactStatus.EXPIRED,
    )
    leap_day = ExtractedFact(
        subject="user",
        predicate="location",
        value="Kyoto",
        temporal_start=_day_bound(2024, 2, 29),
        temporal_end=_day_bound(2024, 2, 29),
        status=FactStatus.EXPIRED,
    )
    march_first = ExtractedFact(
        subject="user",
        predicate="location",
        value="Osaka",
        temporal_start=_day_bound(2024, 3, 1),
        temporal_end=_day_bound(2024, 3, 1),
        status=FactStatus.EXPIRED,
    )

    feb_env = service.to_envelope(feb_2024)
    assert feb_env.end_latest == datetime(
        2024, 2, 29, 23, 59, 59, 999999, tzinfo=timezone.utc
    )

    leap_overlap = service.compare_detailed(feb_2024, leap_day)
    assert leap_overlap.relation is TemporalRelation.OVERLAPPING
    assert leap_overlap.certainty is OverlapCertainty.POSSIBLE

    assert service.compare(feb_2024, march_first) is TemporalRelation.DISJOINT_BEFORE

    feb_2026_env = service.to_envelope(
        ExtractedFact(
            subject="user",
            predicate="location",
            value="Tokyo",
            temporal_start=_month_bound(2026, 2),
            temporal_end=_month_bound(2026, 2),
            status=FactStatus.EXPIRED,
        )
    )
    assert feb_2026_env.end_latest == datetime(
        2026, 2, 28, 23, 59, 59, 999999, tzinfo=timezone.utc
    )


def test_open_ended_active_facts_and_disjoint_historical_period(
    service: TemporalIntervalService,
) -> None:
    """ACTIVE facts with unknown end are open-ended; bounded 2021-2023 vs 2026+ is disjoint."""
    historical = ExtractedFact(
        subject="user",
        predicate="location",
        value="Pune",
        temporal_start=_year_bound(2021),
        temporal_end=_year_bound(2023),
        status=FactStatus.EXPIRED,
    )
    current_active = ExtractedFact(
        subject="user",
        predicate="location",
        value="Mumbai",
        temporal_start=_year_bound(2026),
        temporal_end=TemporalBound(precision=TemporalPrecision.UNKNOWN),
        status=FactStatus.ACTIVE,
    )
    earlier_active = ExtractedFact(
        subject="user",
        predicate="location",
        value="Bangalore",
        temporal_start=_year_bound(2022),
        temporal_end=TemporalBound(precision=TemporalPrecision.UNKNOWN),
        status=FactStatus.ACTIVE,
    )

    current_env = service.to_envelope(current_active)
    historical_env = service.to_envelope(historical)
    assert current_env.is_open_ended is True
    assert current_env.end_earliest is None
    assert current_env.end_latest is None
    assert historical_env.is_open_ended is False

    assert service.compare(historical, current_active) is TemporalRelation.DISJOINT_BEFORE
    assert service.compare(current_active, historical) is TemporalRelation.DISJOINT_AFTER

    active_clash = service.compare_detailed(earlier_active, current_active)
    assert active_clash.relation is TemporalRelation.OVERLAPPING
    assert active_clash.certainty is OverlapCertainty.DEFINITE


def test_definite_vs_possible_overlap_distinction(
    service: TemporalIntervalService,
) -> None:
    """Distinguishes guaranteed core containment (DEFINITE) from boundary overlap (POSSIBLE)."""
    span_2023_2025 = ExtractedFact(
        subject="user",
        predicate="location",
        value="Mumbai",
        temporal_start=_year_bound(2023),
        temporal_end=_year_bound(2025),
        status=FactStatus.EXPIRED,
    )
    event_in_2024 = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        temporal_start=_year_bound(2024),
        temporal_end=_year_bound(2024),
        status=FactStatus.EXPIRED,
    )
    definite_cmp = service.compare_detailed(span_2023_2025, event_in_2024)
    assert definite_cmp.relation is TemporalRelation.OVERLAPPING
    assert definite_cmp.certainty is OverlapCertainty.DEFINITE

    span_2023_2024 = ExtractedFact(
        subject="user",
        predicate="location",
        value="Delhi",
        temporal_start=_year_bound(2023),
        temporal_end=_year_bound(2024),
        status=FactStatus.EXPIRED,
    )
    span_2024_2025 = ExtractedFact(
        subject="user",
        predicate="location",
        value="Pune",
        temporal_start=_year_bound(2024),
        temporal_end=_year_bound(2025),
        status=FactStatus.EXPIRED,
    )
    possible_cmp = service.compare_detailed(span_2023_2024, span_2024_2025)
    assert possible_cmp.relation is TemporalRelation.OVERLAPPING
    assert possible_cmp.certainty is OverlapCertainty.POSSIBLE


# --- Task 1: Mixed temporal bounds ---


def test_unknown_temporal_start_uses_valid_from_fallback(
    service: TemporalIntervalService,
) -> None:
    """UNKNOWN temporal_start does not mask a valid valid_from timestamp."""
    dt = datetime(2026, 3, 15, 0, 0, tzinfo=timezone.utc)
    fact = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        valid_from=dt,
        temporal_start=TemporalBound(precision=TemporalPrecision.UNKNOWN),
        status=FactStatus.ACTIVE,
    )

    env = service.to_envelope(fact)
    assert env.start_precision is TemporalPrecision.EXACT
    assert env.start_earliest == dt
    assert env.start_latest == dt
    assert env.is_open_ended is True


def test_unknown_temporal_end_uses_valid_until_fallback(
    service: TemporalIntervalService,
) -> None:
    """UNKNOWN temporal_end does not mask a valid valid_until timestamp."""
    dt_end = datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc)
    fact = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Acme",
        valid_until=dt_end,
        temporal_end=TemporalBound(precision=TemporalPrecision.UNKNOWN),
        status=FactStatus.EXPIRED,
    )

    env = service.to_envelope(fact)
    assert env.end_precision is TemporalPrecision.EXACT
    assert env.end_earliest == dt_end
    assert env.end_latest == dt_end
    assert env.is_open_ended is False


def test_consistent_mixed_valid_and_temporal_bounds(
    service: TemporalIntervalService,
) -> None:
    """Consistent day-level TemporalBound and valid_from/valid_until convert cleanly."""
    dt_start = datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc)
    dt_end = datetime(2026, 3, 15, 0, 0, tzinfo=timezone.utc)
    fact = ExtractedFact(
        subject="user",
        predicate="location",
        value="Seattle",
        valid_from=dt_start,
        valid_until=dt_end,
        temporal_start=_day_bound(2026, 3, 1),
        temporal_end=_day_bound(2026, 3, 15),
        status=FactStatus.EXPIRED,
    )

    env = service.to_envelope(fact)
    assert env.start_precision is TemporalPrecision.EXACT
    assert env.end_precision is TemporalPrecision.EXACT
    assert env.start_earliest == dt_start
    assert env.end_latest == datetime(2026, 3, 15, 23, 59, 59, 999999, tzinfo=timezone.utc)


def test_conflicting_mixed_bounds_rejected_across_fact_and_service(
    service: TemporalIntervalService,
) -> None:
    """Contradictory valid_* and temporal_* representations fail explicitly."""
    # 1. valid_from after temporal_end
    with pytest.raises(ValidationError):
        ExtractedFact(
            subject="user",
            predicate="location",
            value="Mumbai",
            valid_from=datetime(2026, 4, 1, tzinfo=timezone.utc),
            temporal_end=_month_bound(2026, 3),
        )

    # 2. valid_until before temporal_start
    with pytest.raises(ValidationError):
        ExtractedFact(
            subject="user",
            predicate="location",
            value="Mumbai",
            temporal_start=_month_bound(2026, 3),
            valid_until=datetime(2026, 2, 1, tzinfo=timezone.utc),
        )

    # 3. Same-side conflict bypassed via model_construct still rejected by to_envelope
    bypassed = ExtractedFact.model_construct(
        subject="user",
        predicate="location",
        value="Mumbai",
        valid_from=datetime(2026, 4, 1, tzinfo=timezone.utc),
        temporal_start=_day_bound(2026, 3, 15),
        status=FactStatus.ACTIVE,
    )
    with pytest.raises(ValueError, match="asserted_date"):
        service.to_envelope(bypassed)


# --- Task 2: Coarse temporal precision ---


def test_identical_full_month_intervals_are_definite_overlap(
    service: TemporalIntervalService,
) -> None:
    """Two facts covering the entire month of March 2026 definitely overlap."""
    google_march = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        temporal_start=_month_bound(2026, 3, covers_full_unit=True),
        temporal_end=_month_bound(2026, 3, covers_full_unit=True),
        status=FactStatus.EXPIRED,
    )
    microsoft_march = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Microsoft",
        temporal_start=_month_bound(2026, 3, covers_full_unit=True),
        temporal_end=_month_bound(2026, 3, covers_full_unit=True),
        status=FactStatus.EXPIRED,
    )

    result = service.compare_detailed(google_march, microsoft_march)
    assert result.relation is TemporalRelation.OVERLAPPING
    assert result.certainty is OverlapCertainty.DEFINITE


def test_identical_full_year_intervals_are_definite_overlap(
    service: TemporalIntervalService,
) -> None:
    """Two facts covering the entire year 2025 definitely overlap."""
    fact_a = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        temporal_start=_year_bound(2025, covers_full_unit=True),
        temporal_end=_year_bound(2025, covers_full_unit=True),
        status=FactStatus.EXPIRED,
    )
    fact_b = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Microsoft",
        temporal_start=_year_bound(2025, covers_full_unit=True),
        temporal_end=_year_bound(2025, covers_full_unit=True),
        status=FactStatus.EXPIRED,
    )

    result = service.compare_detailed(fact_a, fact_b)
    assert result.relation is TemporalRelation.OVERLAPPING
    assert result.certainty is OverlapCertainty.DEFINITE


def test_full_month_vs_sometime_in_month_is_definite_overlap(
    service: TemporalIntervalService,
) -> None:
    """A full-month span definitely overlaps an event occurring sometime in that month."""
    full_march = ExtractedFact(
        subject="user",
        predicate="location",
        value="Bangalore",
        temporal_start=_month_bound(2026, 3, covers_full_unit=True),
        temporal_end=_month_bound(2026, 3, covers_full_unit=True),
        status=FactStatus.EXPIRED,
    )
    sometime_march = ExtractedFact(
        subject="user",
        predicate="location",
        value="Mumbai",
        temporal_start=_month_bound(2026, 3, covers_full_unit=False),
        temporal_end=_month_bound(2026, 3, covers_full_unit=False),
        status=FactStatus.EXPIRED,
    )

    result = service.compare_detailed(full_march, sometime_march)
    assert result.relation is TemporalRelation.OVERLAPPING
    assert result.certainty is OverlapCertainty.DEFINITE


def test_uncertain_sometime_in_march_and_year_are_same_coarse_bucket(
    service: TemporalIntervalService,
) -> None:
    """Two non-full-unit facts within March 2026 or within 2025 return SAME_COARSE_BUCKET."""
    march_a = ExtractedFact(
        subject="user",
        predicate="location",
        value="Bangalore",
        temporal_start=_month_bound(2026, 3),
        temporal_end=_month_bound(2026, 3),
        status=FactStatus.EXPIRED,
    )
    march_b = ExtractedFact(
        subject="user",
        predicate="location",
        value="Mumbai",
        temporal_start=_month_bound(2026, 3),
        temporal_end=_month_bound(2026, 3),
        status=FactStatus.EXPIRED,
    )
    march_cmp = service.compare_detailed(march_a, march_b)
    assert march_cmp.relation is TemporalRelation.SAME_COARSE_BUCKET
    assert march_cmp.certainty is OverlapCertainty.POSSIBLE

    year_a = ExtractedFact(
        subject="user",
        predicate="location",
        value="Pune",
        temporal_start=_year_bound(2025),
        temporal_end=_year_bound(2025),
        status=FactStatus.EXPIRED,
    )
    year_b = ExtractedFact(
        subject="user",
        predicate="location",
        value="Delhi",
        temporal_start=_year_bound(2025),
        temporal_end=_year_bound(2025),
        status=FactStatus.EXPIRED,
    )
    year_cmp = service.compare_detailed(year_a, year_b)
    assert year_cmp.relation is TemporalRelation.SAME_COARSE_BUCKET
    assert year_cmp.certainty is OverlapCertainty.POSSIBLE


def test_bangalore_mumbai_delhi_transitions_in_march_2026(
    service: TemporalIntervalService,
) -> None:
    """Sequential Bangalore -> Mumbai -> Delhi moves in March 2026 stay SAME_COARSE_BUCKET."""
    bangalore = ExtractedFact(
        subject="user",
        predicate="location",
        value="Bangalore",
        temporal_end=_month_bound(2026, 3),
        status=FactStatus.SUPERSEDED,
    )
    mumbai = ExtractedFact(
        subject="user",
        predicate="location",
        value="Mumbai",
        temporal_start=_month_bound(2026, 3),
        temporal_end=_month_bound(2026, 3),
        status=FactStatus.SUPERSEDED,
    )
    delhi = ExtractedFact(
        subject="user",
        predicate="location",
        value="Delhi",
        temporal_start=_month_bound(2026, 3),
        status=FactStatus.ACTIVE,
    )

    for left, right in (
        (bangalore, mumbai),
        (mumbai, delhi),
        (bangalore, delhi),
    ):
        cmp_result = service.compare_detailed(left, right)
        assert cmp_result.relation is TemporalRelation.SAME_COARSE_BUCKET
        assert cmp_result.certainty is OverlapCertainty.POSSIBLE


def test_coarse_transition_with_known_outer_bounds(
    service: TemporalIntervalService,
) -> None:
    """Transition into a bounded 2026-03..2026-05 interval returns SAME_COARSE_BUCKET."""
    until_mar = ExtractedFact(
        subject="user",
        predicate="location",
        value="Bangalore",
        temporal_end=_month_bound(2026, 3),
        status=FactStatus.SUPERSEDED,
    )
    mar_to_may = ExtractedFact(
        subject="user",
        predicate="location",
        value="Mumbai",
        temporal_start=_month_bound(2026, 3),
        temporal_end=_month_bound(2026, 5),
        status=FactStatus.EXPIRED,
    )

    cmp_result = service.compare_detailed(until_mar, mar_to_may)
    assert cmp_result.relation is TemporalRelation.SAME_COARSE_BUCKET
    assert cmp_result.certainty is OverlapCertainty.POSSIBLE


# --- Task 3: Exact interval boundary semantics ---


def test_adjacent_half_open_exact_intervals_are_disjoint(
    service: TemporalIntervalService,
) -> None:
    """Half-open [March 1, March 15) and [March 15, March 31) are strictly disjoint."""
    first = ExtractedFact(
        subject="user",
        predicate="location",
        value="Bangalore",
        valid_from=datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc),
        valid_until=datetime(2026, 3, 15, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.SUPERSEDED,
    )
    second = ExtractedFact(
        subject="user",
        predicate="location",
        value="Mumbai",
        valid_from=datetime(2026, 3, 15, 0, 0, tzinfo=timezone.utc),
        valid_until=datetime(2026, 3, 31, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.EXPIRED,
    )

    assert service.compare(first, second) is TemporalRelation.DISJOINT_BEFORE
    assert service.compare(second, first) is TemporalRelation.DISJOINT_AFTER


def test_overlapping_exact_timestamp_intervals(
    service: TemporalIntervalService,
) -> None:
    """Two overlapping half-open exact intervals report DEFINITE overlap."""
    first = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        valid_from=datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc),
        valid_until=datetime(2026, 3, 20, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.EXPIRED,
    )
    second = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Microsoft",
        valid_from=datetime(2026, 3, 15, 0, 0, tzinfo=timezone.utc),
        valid_until=datetime(2026, 3, 31, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.EXPIRED,
    )

    result = service.compare_detailed(first, second)
    assert result.relation is TemporalRelation.OVERLAPPING
    assert result.certainty is OverlapCertainty.DEFINITE


def test_two_point_events_at_same_instant_definitely_overlap(
    service: TemporalIntervalService,
) -> None:
    """Two zero-width point events at the same instant T definitely overlap."""
    instant = datetime(2026, 3, 15, 12, 0, tzinfo=timezone.utc)
    point_a = ExtractedFact(
        subject="user",
        predicate="event",
        value="Offer",
        temporal_start=_point_bound(instant),
        temporal_end=_point_bound(instant),
        status=FactStatus.EXPIRED,
    )
    point_b = ExtractedFact(
        subject="user",
        predicate="event",
        value="Relocation",
        temporal_start=_point_bound(instant),
        temporal_end=_point_bound(instant),
        status=FactStatus.EXPIRED,
    )

    result = service.compare_detailed(point_a, point_b)
    assert result.relation is TemporalRelation.OVERLAPPING
    assert result.certainty is OverlapCertainty.DEFINITE


def test_point_event_at_interval_boundaries(
    service: TemporalIntervalService,
) -> None:
    """Point at inclusive start overlaps DEFINITE; point at exclusive end is disjoint."""
    t_start = datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc)
    t_end = datetime(2026, 3, 15, 0, 0, tzinfo=timezone.utc)
    interval = ExtractedFact(
        subject="user",
        predicate="location",
        value="Bangalore",
        valid_from=t_start,
        valid_until=t_end,
        status=FactStatus.EXPIRED,
    )
    point_at_start = ExtractedFact(
        subject="user",
        predicate="event",
        value="Arrival",
        temporal_start=_point_bound(t_start),
        temporal_end=_point_bound(t_start),
        status=FactStatus.EXPIRED,
    )
    point_at_end = ExtractedFact(
        subject="user",
        predicate="event",
        value="Departure",
        temporal_start=_point_bound(t_end),
        temporal_end=_point_bound(t_end),
        status=FactStatus.EXPIRED,
    )

    start_cmp = service.compare_detailed(point_at_start, interval)
    assert start_cmp.relation is TemporalRelation.OVERLAPPING
    assert start_cmp.certainty is OverlapCertainty.DEFINITE

    assert service.compare(interval, point_at_end) is TemporalRelation.DISJOINT_BEFORE
    assert service.compare(point_at_end, interval) is TemporalRelation.DISJOINT_AFTER


def test_date_only_exact_precision_vs_timestamp_precision(
    service: TemporalIntervalService,
) -> None:
    """Date-only exact precision preserves 24h day uncertainty vs. exact timestamps."""
    day_mar_15 = ExtractedFact(
        subject="user",
        predicate="event",
        value="Interview",
        temporal_start=_day_bound(2026, 3, 15),
        temporal_end=_day_bound(2026, 3, 15),
        status=FactStatus.EXPIRED,
    )
    subday_window = ExtractedFact(
        subject="user",
        predicate="event",
        value="Flight",
        valid_from=datetime(2026, 3, 15, 10, 0, tzinfo=timezone.utc),
        valid_until=datetime(2026, 3, 15, 12, 0, tzinfo=timezone.utc),
        status=FactStatus.EXPIRED,
    )
    enclosing_window = ExtractedFact(
        subject="user",
        predicate="location",
        value="Delhi",
        valid_from=datetime(2026, 3, 14, 0, 0, tzinfo=timezone.utc),
        valid_until=datetime(2026, 3, 16, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.EXPIRED,
    )
    next_day_window = ExtractedFact(
        subject="user",
        predicate="location",
        value="Mumbai",
        valid_from=datetime(2026, 3, 16, 0, 0, tzinfo=timezone.utc),
        valid_until=datetime(2026, 3, 20, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.EXPIRED,
    )

    subday_cmp = service.compare_detailed(day_mar_15, subday_window)
    assert subday_cmp.relation is TemporalRelation.OVERLAPPING
    assert subday_cmp.certainty is OverlapCertainty.POSSIBLE

    enclosing_cmp = service.compare_detailed(day_mar_15, enclosing_window)
    assert enclosing_cmp.relation is TemporalRelation.OVERLAPPING
    assert enclosing_cmp.certainty is OverlapCertainty.DEFINITE

    assert service.compare(day_mar_15, next_day_window) is TemporalRelation.DISJOINT_BEFORE


def test_timezone_handling_compares_instants_across_offsets(
    service: TemporalIntervalService,
) -> None:
    """Different timezone offsets (e.g. IST vs UTC) are compared accurately by UTC instant."""
    ist = timezone(timedelta(hours=5, minutes=30))
    fact_ist = ExtractedFact(
        subject="user",
        predicate="location",
        value="Mumbai",
        valid_from=datetime(2026, 3, 1, 1, 0, tzinfo=ist),   # 2026-02-28 19:30 UTC
        valid_until=datetime(2026, 3, 1, 4, 0, tzinfo=ist),  # 2026-02-28 22:30 UTC
        status=FactStatus.EXPIRED,
    )
    fact_utc_later = ExtractedFact(
        subject="user",
        predicate="location",
        value="Delhi",
        valid_from=datetime(2026, 2, 28, 23, 0, tzinfo=timezone.utc),
        valid_until=datetime(2026, 3, 2, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.EXPIRED,
    )
    fact_utc_overlap = ExtractedFact(
        subject="user",
        predicate="location",
        value="Pune",
        valid_from=datetime(2026, 2, 28, 21, 0, tzinfo=timezone.utc),
        valid_until=datetime(2026, 3, 1, 2, 0, tzinfo=timezone.utc),
        status=FactStatus.EXPIRED,
    )

    assert service.compare(fact_ist, fact_utc_later) is TemporalRelation.DISJOINT_BEFORE
    assert service.compare(fact_ist, fact_utc_overlap) is TemporalRelation.OVERLAPPING


# --- Task 4: Open-ended overlap & CONFLICTING preservation ---


def test_unknown_start_historical_exact_end_vs_ongoing_active(
    service: TemporalIntervalService,
) -> None:
    """Unknown-start historical fact ending after ACTIVE start definitely overlaps."""
    hist_ended_june = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        valid_until=datetime(2026, 6, 30, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.EXPIRED,
    )
    active_from_march = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Microsoft",
        valid_from=datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.ACTIVE,
    )
    active_from_july = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Amazon",
        valid_from=datetime(2026, 7, 1, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.ACTIVE,
    )

    overlap_cmp = service.compare_detailed(hist_ended_june, active_from_march)
    assert overlap_cmp.relation is TemporalRelation.OVERLAPPING
    assert overlap_cmp.certainty is OverlapCertainty.DEFINITE

    assert service.compare(hist_ended_june, active_from_july) is TemporalRelation.DISJOINT_BEFORE


def test_unknown_start_historical_vs_bounded_historical(
    service: TemporalIntervalService,
) -> None:
    """Unknown-start historical fact vs bounded past interval stays UNKNOWN when ambiguous."""
    unknown_start_ended_june = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        valid_until=datetime(2026, 6, 30, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.EXPIRED,
    )
    bounded_spring = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Microsoft",
        valid_from=datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc),
        valid_until=datetime(2026, 4, 1, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.EXPIRED,
    )

    assert service.compare(unknown_start_ended_june, bounded_spring) is TemporalRelation.UNKNOWN


def test_historical_fact_with_unknown_end_not_open_ended(
    service: TemporalIntervalService,
) -> None:
    """Historical facts with known start and unknown end do not become open-ended."""
    historical_unknown_end = ExtractedFact(
        subject="user",
        predicate="employer",
        value="StartupX",
        valid_from=datetime(2026, 3, 15, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.EXPIRED,
    )
    later_bounded = ExtractedFact(
        subject="user",
        predicate="employer",
        value="CorpY",
        valid_from=datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc),
        valid_until=datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.EXPIRED,
    )

    env = service.to_envelope(historical_unknown_end)
    assert env.is_open_ended is False
    assert service.compare(historical_unknown_end, later_bounded) is TemporalRelation.UNKNOWN


def test_active_unknown_start_vs_active_exact_start_and_unknown_bounds(
    service: TemporalIntervalService,
) -> None:
    """ACTIVE unknown start is UNKNOWN against past bounds, POSSIBLE overlap against ACTIVE."""
    active_unknown = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        status=FactStatus.ACTIVE,
    )
    active_exact = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Microsoft",
        valid_from=datetime(2026, 3, 15, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.ACTIVE,
    )
    bounded_past = ExtractedFact(
        subject="user",
        predicate="employer",
        value="CorpY",
        temporal_start=_year_bound(2021),
        temporal_end=_year_bound(2023),
        status=FactStatus.EXPIRED,
    )

    assert service.compare(active_unknown, bounded_past) is TemporalRelation.UNKNOWN

    cmp_active = service.compare_detailed(active_unknown, active_exact)
    assert cmp_active.relation is TemporalRelation.OVERLAPPING
    assert cmp_active.certainty is OverlapCertainty.POSSIBLE


def test_is_ongoing_separates_open_ended_state_from_conflict_status(
    service: TemporalIntervalService,
) -> None:
    """is_ongoing controls open-ended interpretation independently of CONFLICTING status."""
    start_dt = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)

    # 1. ACTIVE + unknown end + is_ongoing=None -> inferred open-ended
    active_unspecified = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        valid_from=start_dt,
        status=FactStatus.ACTIVE,
        is_ongoing=None,
    )
    assert service.to_envelope(active_unspecified).is_open_ended is True

    # 2. CONFLICTING + unknown end + is_ongoing=None -> NOT inferred open-ended
    conflicting_unspecified = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        valid_from=start_dt,
        status=FactStatus.CONFLICTING,
        is_ongoing=None,
    )
    assert service.to_envelope(conflicting_unspecified).is_open_ended is False

    # 3. CONFLICTING + unknown end + is_ongoing=True -> preserves open-ended semantics
    conflicting_ongoing = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        valid_from=start_dt,
        status=FactStatus.CONFLICTING,
        is_ongoing=True,
    )
    assert service.to_envelope(conflicting_ongoing).is_open_ended is True

    # 4. EXPIRED + unknown end + is_ongoing=False -> not open-ended
    expired_not_ongoing = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        valid_from=start_dt,
        status=FactStatus.EXPIRED,
        is_ongoing=False,
    )
    assert service.to_envelope(expired_not_ongoing).is_open_ended is False

    # Explicit is_ongoing=False overrides even ACTIVE status
    active_not_ongoing = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        valid_from=start_dt,
        status=FactStatus.ACTIVE,
        is_ongoing=False,
    )
    assert service.to_envelope(active_not_ongoing).is_open_ended is False

    # 5. ACTIVE + explicit valid_until + is_ongoing=True -> rejected
    with pytest.raises(ValidationError):
        ExtractedFact(
            subject="user",
            predicate="employer",
            value="Google",
            valid_from=start_dt,
            valid_until=datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc),
            status=FactStatus.ACTIVE,
            is_ongoing=True,
        )

    # 6. Known temporal_end + is_ongoing=True -> rejected
    with pytest.raises(ValidationError):
        ExtractedFact(
            subject="user",
            predicate="employer",
            value="Google",
            valid_from=start_dt,
            temporal_end=_month_bound(2026, 6),
            status=FactStatus.ACTIVE,
            is_ongoing=True,
        )


def test_ongoing_fact_vs_unknown_end_historical_facts_symmetric(
    service: TemporalIntervalService,
) -> None:
    """Ongoing vs. unknown-end historical overlap checks guaranteed start ordering symmetrically."""
    ongoing_jan = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        valid_from=datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.ACTIVE,
        is_ongoing=True,
    )
    ongoing_mid_march = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        valid_from=datetime(2026, 3, 15, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.ACTIVE,
        is_ongoing=True,
    )

    # 1. Exact historical start after ongoing start -> DEFINITE overlap
    hist_exact_after = ExtractedFact(
        subject="user",
        predicate="employer",
        value="StartupX",
        valid_from=datetime(2026, 3, 15, 0, 0, tzinfo=timezone.utc),
        status=FactStatus.EXPIRED,
        is_ongoing=False,
    )
    for left, right in (
        (ongoing_jan, hist_exact_after),
        (hist_exact_after, ongoing_jan),
    ):
        cmp_res = service.compare_detailed(left, right)
        assert cmp_res.relation is TemporalRelation.OVERLAPPING
        assert cmp_res.certainty is OverlapCertainty.DEFINITE

    # 2. Uncertain historical start entirely after ongoing start -> DEFINITE overlap
    hist_march_unknown_end = ExtractedFact(
        subject="user",
        predicate="employer",
        value="StartupY",
        temporal_start=_month_bound(2026, 3),
        status=FactStatus.EXPIRED,
        is_ongoing=False,
    )
    for left, right in (
        (ongoing_jan, hist_march_unknown_end),
        (hist_march_unknown_end, ongoing_jan),
    ):
        cmp_res = service.compare_detailed(left, right)
        assert cmp_res.relation is TemporalRelation.OVERLAPPING
        assert cmp_res.certainty is OverlapCertainty.DEFINITE

    # 3. Uncertain historical start that could precede ongoing start -> UNKNOWN
    for left, right in (
        (ongoing_mid_march, hist_march_unknown_end),
        (hist_march_unknown_end, ongoing_mid_march),
    ):
        cmp_res = service.compare_detailed(left, right)
        assert cmp_res.relation is TemporalRelation.UNKNOWN
        assert cmp_res.certainty is OverlapCertainty.UNKNOWN

    # 4. Historical fact with unknown start and unknown end -> UNKNOWN
    hist_all_unknown = ExtractedFact(
        subject="user",
        predicate="employer",
        value="StartupZ",
        status=FactStatus.EXPIRED,
        is_ongoing=False,
    )
    for left, right in (
        (ongoing_jan, hist_all_unknown),
        (hist_all_unknown, ongoing_jan),
    ):
        cmp_res = service.compare_detailed(left, right)
        assert cmp_res.relation is TemporalRelation.UNKNOWN
        assert cmp_res.certainty is OverlapCertainty.UNKNOWN


# --- Task 5: TemporalEnvelope validation ---


def test_temporal_envelope_validation_rules() -> None:
    """TemporalEnvelope enforces precision/bound invariants while allowing uncertain intervals."""
    t1 = datetime(2026, 3, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 3, 10, tzinfo=timezone.utc)
    t3 = datetime(2026, 3, 20, tzinfo=timezone.utc)

    # Legitimate uncertain envelope accepted
    valid_uncertain = TemporalEnvelope(
        start_earliest=t1,
        start_latest=t2,
        end_earliest=t2,
        end_latest=t3,
        start_precision=TemporalPrecision.MONTH,
        end_precision=TemporalPrecision.MONTH,
    )
    assert valid_uncertain.start_earliest == t1

    # UNKNOWN precision cannot contain bounds or full-unit flag
    with pytest.raises(ValidationError):
        TemporalEnvelope(start_precision=TemporalPrecision.UNKNOWN, start_earliest=t1)
    with pytest.raises(ValidationError):
        TemporalEnvelope(end_precision=TemporalPrecision.UNKNOWN, end_latest=t2)
    with pytest.raises(ValidationError):
        TemporalEnvelope(start_precision=TemporalPrecision.UNKNOWN, start_covers_full_unit=True)

    # Known precision requires bounds
    with pytest.raises(ValidationError):
        TemporalEnvelope(start_precision=TemporalPrecision.MONTH)
    with pytest.raises(ValidationError):
        TemporalEnvelope(end_precision=TemporalPrecision.EXACT)

    # Full-unit flag only valid for MONTH or YEAR
    with pytest.raises(ValidationError):
        TemporalEnvelope(
            start_precision=TemporalPrecision.EXACT,
            start_earliest=t1,
            start_latest=t1,
            start_covers_full_unit=True,
        )

    # Inverted bounds rejected
    with pytest.raises(ValidationError):
        TemporalEnvelope(
            start_precision=TemporalPrecision.EXACT,
            start_earliest=t2,
            start_latest=t1,
        )
    with pytest.raises(ValidationError):
        TemporalEnvelope(
            end_precision=TemporalPrecision.EXACT,
            end_earliest=t2,
            end_latest=t1,
        )
    with pytest.raises(ValidationError):
        TemporalEnvelope(
            start_precision=TemporalPrecision.EXACT,
            end_precision=TemporalPrecision.EXACT,
            start_earliest=t2,
            start_latest=t2,
            end_earliest=t1,
            end_latest=t1,
        )

    # Open-ended consistency enforced
    with pytest.raises(ValidationError):
        TemporalEnvelope(
            end_precision=TemporalPrecision.EXACT,
            end_earliest=t1,
            end_latest=t2,
            is_open_ended=True,
        )

    # Naive datetimes rejected
    with pytest.raises(ValidationError):
        TemporalEnvelope(
            start_precision=TemporalPrecision.EXACT,
            start_earliest=datetime(2026, 3, 1),
        )
