"""Standalone precision-aware temporal interval comparison service.

Boundary convention:
- Exact timestamp intervals with distinct start and end instants (``start < end``)
  follow half-open ``[start, end)`` semantics: ``start`` is inclusive and
  ``end`` is exclusive, so adjacent intervals such as ``[Mar 1, Mar 15)`` and
  ``[Mar 15, Mar 31)`` are disjoint.
- Zero-width exact point events (``start == end``) are treated as closed
  singletons ``{T}``: two points at ``T`` overlap, ``{start}`` overlaps
  ``[start, end)``, and ``{end}`` is disjoint from ``[start, end)``.
- Date-only exact assertions (e.g. ``"2026-03-15"``) preserve a 24-hour
  day-level uncertainty envelope ``[00:00:00, 23:59:59.999999]`` rather than
  collapsing to midnight.
- Coarse ``MONTH`` and ``YEAR`` bounds default to ``covers_full_unit=False``
  ("sometime within the unit"); full-unit spans must explicitly set
  ``covers_full_unit=True``.
"""

from datetime import datetime
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from app.models.memory import (
    AwareDatetime,
    ExtractedFact,
    FactStatus,
    TemporalBound,
    TemporalPrecision,
    _resolve_effective_range,
)


class TemporalRelation(StrEnum):
    """Topological temporal relationship between two fact intervals."""

    OVERLAPPING = "overlapping"
    DISJOINT_BEFORE = "disjoint_before"
    DISJOINT_AFTER = "disjoint_after"
    SAME_COARSE_BUCKET = "same_coarse_bucket"
    UNKNOWN = "unknown"


class OverlapCertainty(StrEnum):
    """Confidence level of a temporal overlap determination."""

    DEFINITE = "definite"
    POSSIBLE = "possible"
    NONE = "none"
    UNKNOWN = "unknown"


class TemporalEnvelope(BaseModel):
    """Normalized representation of a fact's valid-time interval.

    Uses ``None`` plus ``is_open_ended`` rather than fabricated sentinel datetimes
    to distinguish unknown boundaries from ongoing active/conflicting facts.
    """

    model_config = ConfigDict(validate_assignment=True)

    start_earliest: AwareDatetime | None = None
    start_latest: AwareDatetime | None = None
    end_earliest: AwareDatetime | None = None
    end_latest: AwareDatetime | None = None
    start_precision: TemporalPrecision = TemporalPrecision.UNKNOWN
    end_precision: TemporalPrecision = TemporalPrecision.UNKNOWN
    start_raw: str | None = None
    end_raw: str | None = None
    start_covers_full_unit: bool = False
    end_covers_full_unit: bool = False
    is_open_ended: bool = False

    @model_validator(mode="after")
    def validate_envelope_bounds(self) -> Self:
        """Validate internal consistency of start/end uncertainty ranges and flags."""
        if self.start_precision is TemporalPrecision.UNKNOWN:
            if (
                self.start_earliest is not None
                or self.start_latest is not None
                or self.start_covers_full_unit
            ):
                raise ValueError(
                    "UNKNOWN start_precision cannot have start bounds or full-unit flag."
                )
        elif self.start_earliest is None and self.start_latest is None:
            raise ValueError("Known start_precision requires start bounds.")

        if self.end_precision is TemporalPrecision.UNKNOWN:
            if (
                self.end_earliest is not None
                or self.end_latest is not None
                or self.end_covers_full_unit
            ):
                raise ValueError(
                    "UNKNOWN end_precision cannot have end bounds or full-unit flag."
                )
        elif self.end_earliest is None and self.end_latest is None:
            raise ValueError("Known end_precision requires end bounds.")

        if self.start_covers_full_unit and self.start_precision not in {
            TemporalPrecision.MONTH,
            TemporalPrecision.YEAR,
        }:
            raise ValueError(
                "start_covers_full_unit is only valid for MONTH or YEAR precision."
            )

        if self.end_covers_full_unit and self.end_precision not in {
            TemporalPrecision.MONTH,
            TemporalPrecision.YEAR,
        }:
            raise ValueError(
                "end_covers_full_unit is only valid for MONTH or YEAR precision."
            )

        if (
            self.start_earliest is not None
            and self.start_latest is not None
            and self.start_latest < self.start_earliest
        ):
            raise ValueError("start_latest must be on or after start_earliest.")

        if (
            self.end_earliest is not None
            and self.end_latest is not None
            and self.end_latest < self.end_earliest
        ):
            raise ValueError("end_latest must be on or after end_earliest.")

        if (
            self.start_earliest is not None
            and self.end_latest is not None
            and self.end_latest < self.start_earliest
        ):
            raise ValueError("end_latest cannot precede start_earliest.")

        if self.is_open_ended and (
            self.end_precision is not TemporalPrecision.UNKNOWN
            or self.end_earliest is not None
            or self.end_latest is not None
            or self.end_covers_full_unit
        ):
            raise ValueError(
                "is_open_ended requires UNKNOWN end_precision with no explicit end bounds."
            )

        return self


class TemporalComparison(BaseModel):
    """Detailed result of comparing two TemporalEnvelope instances."""

    relation: TemporalRelation
    certainty: OverlapCertainty
    reason: str
    left_envelope: TemporalEnvelope
    right_envelope: TemporalEnvelope


def _extract_boundary(
    *,
    bound: TemporalBound | None,
    fallback_dt: AwareDatetime | None,
) -> tuple[
    AwareDatetime | None,
    AwareDatetime | None,
    TemporalPrecision,
    str | None,
    bool,
]:
    """Extract normalized (earliest, latest, precision, raw, covers_full_unit)."""
    if bound is not None and bound.precision is not TemporalPrecision.UNKNOWN:
        if bound.precision is TemporalPrecision.EXACT:
            earliest = bound.earliest or bound.asserted_date or fallback_dt
            latest = bound.latest or bound.asserted_date or earliest
            return earliest, latest, TemporalPrecision.EXACT, bound.raw_expression, False
        return (
            bound.earliest,
            bound.latest,
            bound.precision,
            bound.raw_expression,
            bound.covers_full_unit,
        )

    if fallback_dt is not None:
        return (
            fallback_dt,
            fallback_dt,
            TemporalPrecision.EXACT,
            fallback_dt.isoformat(),
            False,
        )

    return None, None, TemporalPrecision.UNKNOWN, None, False


def _is_coarse(precision: TemporalPrecision) -> bool:
    """Return True for month- or year-level coarse temporal precision."""
    return precision in {TemporalPrecision.MONTH, TemporalPrecision.YEAR}


def _is_point_event(env: TemporalEnvelope) -> bool:
    """Return True when the envelope represents a zero-width exact instant {T}."""
    return (
        not env.is_open_ended
        and env.start_precision is TemporalPrecision.EXACT
        and env.end_precision is TemporalPrecision.EXACT
        and env.start_earliest is not None
        and env.start_earliest == env.start_latest == env.end_earliest == env.end_latest
    )


def _is_exact_half_open_end(env: TemporalEnvelope) -> bool:
    """Return True when the right endpoint is a sharp exclusive timestamp [..., T)."""
    return (
        not env.is_open_ended
        and env.end_precision is TemporalPrecision.EXACT
        and env.end_earliest is not None
        and env.end_earliest == env.end_latest
        and not _is_point_event(env)
    )


def _is_strictly_before(left: TemporalEnvelope, right: TemporalEnvelope) -> bool:
    """Return True when left must end strictly before right can begin."""
    if left.end_latest is None or right.start_earliest is None:
        return False
    if left.end_latest < right.start_earliest:
        return True
    if left.end_latest == right.start_earliest and _is_exact_half_open_end(left):
        return True
    return False


def _same_coarse_boundary(left: TemporalEnvelope, right: TemporalEnvelope) -> bool:
    """Detect non-disjoint intervals sharing an ambiguous coarse month/year bucket."""
    # Case 1: Both intervals sit within the same single coarse month or year, and
    # neither spans the entire unit (full-unit spans definitely overlap).
    left_full_unit = left.start_covers_full_unit and left.end_covers_full_unit
    right_full_unit = right.start_covers_full_unit and right.end_covers_full_unit
    if (
        _is_coarse(left.start_precision)
        and left.start_precision is left.end_precision
        and right.start_precision is left.start_precision
        and right.end_precision is left.start_precision
        and left.start_earliest is not None
        and left.end_latest is not None
        and left.start_earliest == right.start_earliest
        and left.end_latest == right.end_latest
        and not left_full_unit
        and not right_full_unit
    ):
        return True

    # Case 2: Transition where one interval ends in a coarse bucket B (with unknown
    # start or contained inside B) and the second interval begins in that same bucket B,
    # regardless of whether the second interval has a known end boundary.
    left_single_or_open_start = left.start_earliest is None or (
        left.start_precision is left.end_precision
        and left.start_earliest == left.end_earliest
        and left.start_latest == left.end_latest
    )
    if (
        _is_coarse(left.end_precision)
        and left.end_precision is right.start_precision
        and left.end_earliest is not None
        and left.end_latest is not None
        and left.end_earliest == right.start_earliest
        and left.end_latest == right.start_latest
        and left_single_or_open_start
        and not left.end_covers_full_unit
        and not right.start_covers_full_unit
    ):
        return True

    right_single_or_open_start = right.start_earliest is None or (
        right.start_precision is right.end_precision
        and right.start_earliest == right.end_earliest
        and right.start_latest == right.end_latest
    )
    if (
        _is_coarse(right.end_precision)
        and right.end_precision is left.start_precision
        and right.end_earliest is not None
        and right.end_latest is not None
        and right.end_earliest == left.start_earliest
        and right.end_latest == left.start_latest
        and right_single_or_open_start
        and not right.end_covers_full_unit
        and not left.start_covers_full_unit
    ):
        return True

    return False


def _guaranteed_core(
    env: TemporalEnvelope,
) -> tuple[datetime | None, datetime | None]:
    """Return guaranteed (core_start, core_end), honoring full-unit assertions."""
    core_start = env.start_earliest if env.start_covers_full_unit else env.start_latest
    core_end = env.end_latest if env.end_covers_full_unit else env.end_earliest
    return core_start, core_end


def _bounded_cores_intersect(
    left: TemporalEnvelope,
    right: TemporalEnvelope,
    left_core_start: datetime,
    left_core_end: datetime,
    right_core_start: datetime,
    right_core_end: datetime,
) -> bool:
    """Check intersection of two non-empty guaranteed cores, respecting half-open ends."""
    if left_core_start > left_core_end or right_core_start > right_core_end:
        return False

    overlap_start = max(left_core_start, right_core_start)
    overlap_end = min(left_core_end, right_core_end)
    if overlap_start < overlap_end:
        return True
    if overlap_start > overlap_end:
        return False

    # Touching at a single instant overlap_start == overlap_end: only an overlap if
    # neither side treats that instant as an exclusive half-open endpoint.
    left_excludes_boundary = (
        _is_exact_half_open_end(left) and left_core_end == overlap_start
    )
    right_excludes_boundary = (
        _is_exact_half_open_end(right) and right_core_end == overlap_start
    )
    return not (left_excludes_boundary or right_excludes_boundary)


def _open_ended_meets_bounded(
    open_env: TemporalEnvelope,
    open_core_start: datetime,
    bounded_env: TemporalEnvelope,
    bounded_core_end: datetime,
) -> bool:
    """Return True when an ongoing interval definitely overlaps a bounded fact's end."""
    if _is_exact_half_open_end(bounded_env):
        return bounded_core_end > open_core_start
    return bounded_core_end >= open_core_start


def _cores_definitely_overlap(left: TemporalEnvelope, right: TemporalEnvelope) -> bool:
    """Return True when both intervals share a guaranteed non-empty core overlap."""
    left_core_start, left_core_end = _guaranteed_core(left)
    right_core_start, right_core_end = _guaranteed_core(right)

    # Both open-ended with known starts definitely overlap from max(start).
    if (
        left.is_open_ended
        and right.is_open_ended
        and left_core_start is not None
        and right_core_start is not None
    ):
        return True

    # Left open-ended, right has a guaranteed end: overlaps if right reaches left's start,
    # even when right's own start is unknown.
    if (
        left.is_open_ended
        and left_core_start is not None
        and right_core_end is not None
        and _open_ended_meets_bounded(left, left_core_start, right, right_core_end)
    ):
        return True

    if (
        right.is_open_ended
        and right_core_start is not None
        and left_core_end is not None
        and _open_ended_meets_bounded(right, right_core_start, left, left_core_end)
    ):
        return True

    # Ongoing open-ended fact starting at or before the other fact's earliest start
    # definitely overlaps at the start of the other fact, even if its end is unknown.
    if (
        left.is_open_ended
        and left_core_start is not None
        and right.start_earliest is not None
        and right.start_earliest >= left_core_start
    ):
        return True

    if (
        right.is_open_ended
        and right_core_start is not None
        and left.start_earliest is not None
        and left.start_earliest >= right_core_start
    ):
        return True

    # Both have known bounded cores.
    if (
        left_core_start is not None
        and left_core_end is not None
        and right_core_start is not None
        and right_core_end is not None
    ):
        if _bounded_cores_intersect(
            left,
            right,
            left_core_start,
            left_core_end,
            right_core_start,
            right_core_end,
        ):
            return True

        # Containment: one fact's entire possible range lies inside the other's core
        # (e.g., an event in "2024" inside "2023".."2025", or a day inside [Mar 14, Mar 16)).
        if (
            left_core_start <= left_core_end
            and right.start_earliest is not None
            and right.end_latest is not None
            and left_core_start <= right.start_earliest
            and (
                right.end_latest < left_core_end
                or (
                    right.end_latest == left_core_end
                    and not _is_exact_half_open_end(left)
                )
            )
        ):
            return True

        if (
            right_core_start <= right_core_end
            and left.start_earliest is not None
            and left.end_latest is not None
            and right_core_start <= left.start_earliest
            and (
                left.end_latest < right_core_end
                or (
                    left.end_latest == right_core_end
                    and not _is_exact_half_open_end(right)
                )
            )
        ):
            return True

    return False


class TemporalIntervalService:
    """Converts ExtractedFact models into TemporalEnvelopes and compares intervals."""

    def to_envelope(self, fact: ExtractedFact) -> TemporalEnvelope:
        """Convert an ``ExtractedFact`` into a normalized ``TemporalEnvelope``.

        Resolves mixed ``valid_*`` and ``temporal_*`` fields consistently,
        never invents exact dates from month/year bounds, and never uses
        ``MemoryRecord.created_at`` as a substitute for valid time.
        """
        # Ensure cross-field consistency even if fact was bypassed via model_construct.
        _resolve_effective_range(fact.temporal_start, fact.valid_from)
        _resolve_effective_range(fact.temporal_end, fact.valid_until)

        (
            start_earliest,
            start_latest,
            start_precision,
            start_raw,
            start_full_unit,
        ) = _extract_boundary(
            bound=fact.temporal_start,
            fallback_dt=fact.valid_from,
        )
        (
            end_earliest,
            end_latest,
            end_precision,
            end_raw,
            end_full_unit,
        ) = _extract_boundary(
            bound=fact.temporal_end,
            fallback_dt=fact.valid_until,
        )

        has_unknown_end = (
            end_precision is TemporalPrecision.UNKNOWN
            and end_earliest is None
            and end_latest is None
        )
        if fact.is_ongoing is True:
            if not has_unknown_end:
                raise ValueError(
                    "is_ongoing=True requires an unknown end boundary."
                )
            is_open_ended = True
        elif fact.is_ongoing is False:
            is_open_ended = False
        else:
            # When is_ongoing is unspecified, infer open-ended only for ACTIVE
            # facts with an unknown end; never infer ongoing from CONFLICTING alone.
            is_open_ended = fact.status is FactStatus.ACTIVE and has_unknown_end

        return TemporalEnvelope(
            start_earliest=start_earliest,
            start_latest=start_latest,
            end_earliest=end_earliest,
            end_latest=end_latest,
            start_precision=start_precision,
            end_precision=end_precision,
            start_raw=start_raw,
            end_raw=end_raw,
            start_covers_full_unit=start_full_unit,
            end_covers_full_unit=end_full_unit,
            is_open_ended=is_open_ended,
        )

    def compare(
        self,
        left: ExtractedFact | TemporalEnvelope,
        right: ExtractedFact | TemporalEnvelope,
    ) -> TemporalRelation:
        """Return the ``TemporalRelation`` between two facts or envelopes."""
        return self.compare_detailed(left, right).relation

    def compare_detailed(
        self,
        left: ExtractedFact | TemporalEnvelope,
        right: ExtractedFact | TemporalEnvelope,
    ) -> TemporalComparison:
        """Compare two facts or envelopes and report relation and overlap certainty."""
        left_env = (
            left if isinstance(left, TemporalEnvelope) else self.to_envelope(left)
        )
        right_env = (
            right if isinstance(right, TemporalEnvelope) else self.to_envelope(right)
        )

        # 1. Strictly disjoint intervals (including adjacent half-open endpoints).
        if _is_strictly_before(left_env, right_env):
            return TemporalComparison(
                relation=TemporalRelation.DISJOINT_BEFORE,
                certainty=OverlapCertainty.NONE,
                reason="Left interval ends strictly before right interval can begin.",
                left_envelope=left_env,
                right_envelope=right_env,
            )

        if _is_strictly_before(right_env, left_env):
            return TemporalComparison(
                relation=TemporalRelation.DISJOINT_AFTER,
                certainty=OverlapCertainty.NONE,
                reason="Right interval ends strictly before left interval can begin.",
                left_envelope=left_env,
                right_envelope=right_env,
            )

        # 2. Same coarse bucket (month or year) without full-unit or exact ordering.
        if _same_coarse_boundary(left_env, right_env):
            return TemporalComparison(
                relation=TemporalRelation.SAME_COARSE_BUCKET,
                certainty=OverlapCertainty.POSSIBLE,
                reason="Intervals share a coarse month/year bucket without exact ordering.",
                left_envelope=left_env,
                right_envelope=right_env,
            )

        # 3. Definite overlap when guaranteed interval cores intersect.
        if _cores_definitely_overlap(left_env, right_env):
            return TemporalComparison(
                relation=TemporalRelation.OVERLAPPING,
                certainty=OverlapCertainty.DEFINITE,
                reason="Guaranteed validity cores overlap.",
                left_envelope=left_env,
                right_envelope=right_env,
            )

        # 4. Both ongoing open-ended facts overlap into the present even with unknown starts.
        if left_env.is_open_ended and right_env.is_open_ended:
            return TemporalComparison(
                relation=TemporalRelation.OVERLAPPING,
                certainty=OverlapCertainty.POSSIBLE,
                reason="Both facts are open-ended ongoing claims holding concurrently.",
                left_envelope=left_env,
                right_envelope=right_env,
            )

        # 5. Possible overlap when fully specified outer envelopes overlap at boundaries.
        if self._outer_envelopes_may_overlap(left_env, right_env):
            return TemporalComparison(
                relation=TemporalRelation.OVERLAPPING,
                certainty=OverlapCertainty.POSSIBLE,
                reason="Outer interval envelopes overlap, though coarse or partial bounds prevent certainty.",
                left_envelope=left_env,
                right_envelope=right_env,
            )

        # 6. Insufficient temporal information to establish overlap or separation.
        return TemporalComparison(
            relation=TemporalRelation.UNKNOWN,
            certainty=OverlapCertainty.UNKNOWN,
            reason="Insufficient temporal bounds to determine overlap or separation.",
            left_envelope=left_env,
            right_envelope=right_env,
        )

    def _outer_envelopes_may_overlap(
        self,
        left: TemporalEnvelope,
        right: TemporalEnvelope,
    ) -> bool:
        """Check whether fully specified outer intervals may overlap at boundaries."""
        left_has_bounds = (
            left.start_earliest is not None
            and (left.end_latest is not None or left.is_open_ended)
        )
        right_has_bounds = (
            right.start_earliest is not None
            and (right.end_latest is not None or right.is_open_ended)
        )
        return left_has_bounds and right_has_bounds
