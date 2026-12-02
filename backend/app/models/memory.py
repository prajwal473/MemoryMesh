"""Foundational memory and extracted-fact data models for MemoryMesh."""

from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Any, Self
from uuid import UUID, uuid4

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator


class MemorySource(StrEnum):
    """Origin channel of a user memory record."""

    USER_INPUT = "user_input"
    CONVERSATION = "conversation"
    DOCUMENT = "document"
    SYSTEM = "system"
    IMPORT = "import"


class ExtractionStatus(StrEnum):
    """Lifecycle status of fact extraction for a memory record."""

    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class FactStatus(StrEnum):
    """Lifecycle and conflict state of an extracted fact."""

    ACTIVE = "active"
    SUPERSEDED = "superseded"
    CONFLICTING = "conflicting"
    EXPIRED = "expired"
    RETRACTED = "retracted"
    TENTATIVE = "tentative"


class ClaimIntent(StrEnum):
    """Epistemic or lifecycle operation expressed by an extracted claim."""

    ASSERT = "assert"
    TERMINATE = "terminate"
    RETRACT = "retract"


class TemporalPrecision(StrEnum):
    """Granularity of a temporal expression without fabricating missing details."""

    EXACT = "exact"
    MONTH = "month"
    YEAR = "year"
    UNKNOWN = "unknown"


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def _validate_timezone_aware(value: datetime) -> datetime:
    """Ensure datetime instances include explicit timezone information."""
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError("Datetime must be timezone-aware.")
    return value


def _validate_non_empty_text(value: str) -> str:
    """Ensure text contains non-whitespace characters while preserving it verbatim."""
    if not value.strip():
        raise ValueError("Text cannot be empty or whitespace-only.")
    return value


def _validate_non_empty_term(value: str) -> str:
    """Ensure a structured triple term is non-empty and strip outer whitespace."""
    stripped = value.strip()
    if not stripped:
        raise ValueError("Field cannot be empty or whitespace-only.")
    return stripped


AwareDatetime = Annotated[datetime, AfterValidator(_validate_timezone_aware)]
NonEmptyText = Annotated[str, AfterValidator(_validate_non_empty_text)]
NonEmptyTerm = Annotated[str, AfterValidator(_validate_non_empty_term)]


class TemporalBound(BaseModel):
    """Precision-aware temporal bound distinguishing intervals from exact dates."""

    model_config = ConfigDict(validate_assignment=True)

    raw_expression: str | None = None
    precision: TemporalPrecision = TemporalPrecision.UNKNOWN
    asserted_date: AwareDatetime | None = None
    earliest: AwareDatetime | None = None
    latest: AwareDatetime | None = None
    covers_full_unit: bool = False

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        """Ensure interval boundaries, asserted_date, and flags match precision."""
        if (
            self.earliest is not None
            and self.latest is not None
            and self.latest < self.earliest
        ):
            raise ValueError("latest must be on or after earliest.")
        if (
            self.precision is not TemporalPrecision.EXACT
            and self.asserted_date is not None
        ):
            raise ValueError("asserted_date is only valid when precision is EXACT.")
        if self.precision is TemporalPrecision.UNKNOWN and (
            self.asserted_date is not None
            or self.earliest is not None
            or self.latest is not None
        ):
            raise ValueError(
                "UNKNOWN precision cannot contain asserted_date, earliest, or latest."
            )
        if (
            self.precision is not TemporalPrecision.UNKNOWN
            and self.asserted_date is None
            and self.earliest is None
            and self.latest is None
        ):
            raise ValueError(
                "Non-UNKNOWN precision requires at least one datetime bound."
            )
        if self.covers_full_unit and self.precision not in {
            TemporalPrecision.MONTH,
            TemporalPrecision.YEAR,
        }:
            raise ValueError(
                "covers_full_unit is only valid for MONTH or YEAR precision."
            )
        return self


def _resolve_effective_range(
    bound: TemporalBound | None,
    fallback_dt: AwareDatetime | None,
) -> tuple[AwareDatetime | None, AwareDatetime | None, bool]:
    """Resolve effective (earliest, latest, is_exact_point) and check same-side consistency."""
    if bound is not None and bound.precision is not TemporalPrecision.UNKNOWN:
        if fallback_dt is not None:
            if bound.precision is not TemporalPrecision.EXACT:
                raise ValueError(
                    "Exact valid_from/valid_until conflicts with non-EXACT TemporalBound."
                )
            if bound.asserted_date is not None and fallback_dt != bound.asserted_date:
                raise ValueError(
                    "valid_from/valid_until must match TemporalBound.asserted_date."
                )
            if (
                bound.earliest is not None and fallback_dt < bound.earliest
            ) or (bound.latest is not None and fallback_dt > bound.latest):
                raise ValueError(
                    "valid_from/valid_until must fall within TemporalBound [earliest, latest]."
                )

        earliest = bound.earliest or bound.asserted_date or fallback_dt
        latest = bound.latest or bound.asserted_date or earliest
        is_exact_point = (
            bound.precision is TemporalPrecision.EXACT
            and earliest is not None
            and latest is not None
            and earliest == latest
        )
        return earliest, latest, is_exact_point

    if fallback_dt is not None:
        return fallback_dt, fallback_dt, True

    return None, None, False


def _validate_temporal_interval_fields(
    *,
    valid_from: AwareDatetime | None,
    valid_until: AwareDatetime | None,
    temporal_start: TemporalBound | None,
    temporal_end: TemporalBound | None,
    is_ongoing: bool | None,
) -> None:
    """Validate temporal bounds, zero-width point rules, and ongoing invariants."""
    if valid_from is not None and valid_until is not None and valid_until <= valid_from:
        raise ValueError("valid_until must be later than valid_from.")

    if is_ongoing is True and (
        valid_until is not None
        or (
            temporal_end is not None
            and temporal_end.precision is not TemporalPrecision.UNKNOWN
        )
    ):
        raise ValueError(
            "is_ongoing=True cannot coexist with valid_until or a known temporal_end."
        )

    start_earliest, start_latest, start_is_point = _resolve_effective_range(
        temporal_start, valid_from
    )
    end_earliest, end_latest, end_is_point = _resolve_effective_range(
        temporal_end, valid_until
    )

    if start_earliest is not None and end_latest is not None:
        if end_latest < start_earliest:
            raise ValueError("temporal_end cannot precede temporal_start.")
        is_zero_width_point = (
            start_is_point
            and end_is_point
            and start_earliest == end_latest
            and valid_from is None
            and valid_until is None
        )
        if (
            end_latest == start_earliest
            and not is_zero_width_point
            and start_latest == start_earliest
            and end_earliest == end_latest
        ):
            raise ValueError("temporal_end must extend beyond temporal_start.")


def _validate_intent_status_combination(
    intent: ClaimIntent,
    status: FactStatus,
) -> None:
    """Validate ClaimIntent against FactStatus lifecycle rules."""
    if intent is ClaimIntent.TERMINATE and status in {
        FactStatus.ACTIVE,
        FactStatus.RETRACTED,
        FactStatus.TENTATIVE,
    }:
        raise ValueError(
            "TERMINATE intent cannot have ACTIVE, RETRACTED, or TENTATIVE status."
        )
    if intent is ClaimIntent.RETRACT and status in {
        FactStatus.ACTIVE,
        FactStatus.EXPIRED,
        FactStatus.SUPERSEDED,
        FactStatus.TENTATIVE,
    }:
        raise ValueError(
            "RETRACT intent cannot have ACTIVE, EXPIRED, SUPERSEDED, or TENTATIVE status."
        )


class ExtractedFact(BaseModel):
    """Structured fact triple with temporal bounds and confidence metadata."""

    model_config = ConfigDict(validate_assignment=True)

    id: UUID = Field(default_factory=uuid4)
    subject: NonEmptyTerm
    predicate: NonEmptyTerm
    value: NonEmptyTerm
    valid_from: AwareDatetime | None = None
    valid_until: AwareDatetime | None = None
    temporal_start: TemporalBound | None = None
    temporal_end: TemporalBound | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, allow_inf_nan=False)
    status: FactStatus = FactStatus.ACTIVE
    intent: ClaimIntent = ClaimIntent.ASSERT
    is_ongoing: bool | None = None
    evidence: str | None = None

    @model_validator(mode="after")
    def validate_temporal_interval(self) -> Self:
        """Ensure temporal bounds, ongoing flag, and intent/status invariants hold."""
        _validate_temporal_interval_fields(
            valid_from=self.valid_from,
            valid_until=self.valid_until,
            temporal_start=self.temporal_start,
            temporal_end=self.temporal_end,
            is_ongoing=self.is_ongoing,
        )
        _validate_intent_status_combination(self.intent, self.status)
        return self


class MemoryRecord(BaseModel):
    """Immutable-text user memory record and its extracted structured facts."""

    model_config = ConfigDict(validate_assignment=True)

    id: UUID = Field(default_factory=uuid4)
    original_text: NonEmptyText = Field(frozen=True)
    created_at: AwareDatetime = Field(default_factory=_utc_now)
    source: MemorySource = MemorySource.USER_INPUT
    extracted_facts: list[ExtractedFact] = Field(default_factory=list)
    extraction_status: ExtractionStatus = ExtractionStatus.PENDING
    metadata: dict[str, Any] | None = None
