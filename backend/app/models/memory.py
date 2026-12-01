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

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        """Ensure interval boundaries and asserted_date match the declared precision."""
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
        return self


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
    evidence: str | None = None

    @model_validator(mode="after")
    def validate_temporal_interval(self) -> Self:
        """Ensure temporal bounds and intent/status invariants are consistent."""
        if (
            self.valid_from is not None
            and self.valid_until is not None
            and self.valid_until <= self.valid_from
        ):
            raise ValueError("valid_until must be later than valid_from.")
        if (
            self.temporal_start is not None
            and self.temporal_end is not None
            and self.temporal_start.earliest is not None
            and self.temporal_end.latest is not None
            and self.temporal_end.latest <= self.temporal_start.earliest
        ):
            raise ValueError("temporal_end must extend beyond temporal_start.")
        if self.intent is ClaimIntent.TERMINATE and self.status in {
            FactStatus.ACTIVE,
            FactStatus.RETRACTED,
            FactStatus.TENTATIVE,
        }:
            raise ValueError(
                "TERMINATE intent cannot have ACTIVE, RETRACTED, or TENTATIVE status."
            )
        if self.intent is ClaimIntent.RETRACT and self.status in {
            FactStatus.ACTIVE,
            FactStatus.EXPIRED,
            FactStatus.SUPERSEDED,
            FactStatus.TENTATIVE,
        }:
            raise ValueError(
                "RETRACT intent cannot have ACTIVE, EXPIRED, SUPERSEDED, or TENTATIVE status."
            )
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
