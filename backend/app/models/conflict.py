"""Foundational conflict, provenance, and resolution-decision data models."""

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.models.memory import (
    AwareDatetime,
    ClaimIntent,
    ExtractedFact,
    FactStatus,
    MemoryRecord,
    NonEmptyTerm,
    NonEmptyText,
    TemporalBound,
    _validate_intent_status_combination,
    _validate_temporal_interval_fields,
)
from app.temporal.intervals import TemporalComparison


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


class ConflictType(StrEnum):
    """Classification of the relationship or conflict between two facts."""

    DUPLICATE = "duplicate"
    UPDATE = "update"
    CONTRADICTION = "contradiction"
    TERMINATION = "termination"
    RETRACTION = "retraction"
    HISTORICAL_CHANGE = "historical_change"


class ConflictStatus(StrEnum):
    """Workflow lifecycle status of a ConflictRecord."""

    OPEN = "open"
    AUTO_RESOLVED = "auto_resolved"
    MANUALLY_RESOLVED = "manually_resolved"
    DISMISSED = "dismissed"


class ResolutionAction(StrEnum):
    """Explicit state-transition action taken for a conflict."""

    SUPERSEDE_EXISTING = "supersede_existing"
    EXPIRE_EXISTING = "expire_existing"
    RETRACT_EXISTING = "retract_existing"
    RETRACT_INCOMING = "retract_incoming"
    KEEP_BOTH = "keep_both"
    MARK_CONFLICTING = "mark_conflicting"
    MERGE_DUPLICATE = "merge_duplicate"
    NO_ACTION = "no_action"


class ResolutionActor(StrEnum):
    """Actor responsible for a resolution decision."""

    SYSTEM = "system"
    USER = "user"


class FrozenTemporalBound(TemporalBound):
    """Immutable TemporalBound snapshot embedded inside FactReference."""

    model_config = ConfigDict(frozen=True)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, TemporalBound):
            return (
                self.raw_expression,
                self.precision,
                self.asserted_date,
                self.earliest,
                self.latest,
                self.covers_full_unit,
            ) == (
                other.raw_expression,
                other.precision,
                other.asserted_date,
                other.earliest,
                other.latest,
                other.covers_full_unit,
            )
        return NotImplemented

    def __hash__(self) -> int:
        return hash(
            (
                self.raw_expression,
                self.precision,
                self.asserted_date,
                self.earliest,
                self.latest,
                self.covers_full_unit,
            )
        )


class FactReference(BaseModel):
    """Immutable point-in-time provenance reference to an ExtractedFact."""

    model_config = ConfigDict(frozen=True)

    memory_id: UUID
    fact_id: UUID
    subject: NonEmptyTerm
    predicate: NonEmptyTerm
    value: NonEmptyTerm
    evidence: NonEmptyText
    memory_created_at: AwareDatetime
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    fact_status: FactStatus
    fact_intent: ClaimIntent = ClaimIntent.ASSERT
    valid_from: AwareDatetime | None = None
    valid_until: AwareDatetime | None = None
    temporal_start: FrozenTemporalBound | None = None
    temporal_end: FrozenTemporalBound | None = None
    is_ongoing: bool | None = None

    @field_validator("temporal_start", "temporal_end", mode="before")
    @classmethod
    def _freeze_temporal_bound(cls, value: Any) -> Any:
        """Clone incoming TemporalBound objects into immutable snapshots."""
        if value is None or isinstance(value, FrozenTemporalBound):
            return value
        if isinstance(value, TemporalBound):
            return FrozenTemporalBound.model_validate(value.model_dump())
        return value

    @model_validator(mode="after")
    def validate_invariants(self) -> Self:
        """Enforce temporal interval, ongoing-flag, and intent/status invariants."""
        _validate_temporal_interval_fields(
            valid_from=self.valid_from,
            valid_until=self.valid_until,
            temporal_start=self.temporal_start,
            temporal_end=self.temporal_end,
            is_ongoing=self.is_ongoing,
        )
        _validate_intent_status_combination(self.fact_intent, self.fact_status)
        return self

    @classmethod
    def from_record(cls, memory: MemoryRecord, fact: ExtractedFact) -> Self:
        """Create a validated FactReference verifying UUID membership in ``memory``."""
        matches = [item for item in memory.extracted_facts if item.id == fact.id]
        if not matches:
            raise ValueError(
                f"ExtractedFact {fact.id} does not belong to MemoryRecord {memory.id}."
            )
        if len(matches) > 1:
            raise ValueError(
                f"Duplicate ExtractedFact id {fact.id} found in MemoryRecord {memory.id}."
            )
        if matches[0] != fact:
            raise ValueError(
                f"ExtractedFact {fact.id} does not match the stored fact in MemoryRecord {memory.id}."
            )

        evidence = (
            fact.evidence
            if fact.evidence is not None and fact.evidence.strip()
            else memory.original_text
        )
        return cls(
            memory_id=memory.id,
            fact_id=fact.id,
            subject=fact.subject,
            predicate=fact.predicate,
            value=fact.value,
            evidence=evidence,
            memory_created_at=memory.created_at,
            confidence=fact.confidence,
            fact_status=fact.status,
            fact_intent=fact.intent,
            valid_from=fact.valid_from,
            valid_until=fact.valid_until,
            temporal_start=fact.temporal_start,
            temporal_end=fact.temporal_end,
            is_ongoing=fact.is_ongoing,
        )


class ResolutionDecision(BaseModel):
    """Immutable audit record describing a conflict resolution decision."""

    model_config = ConfigDict(frozen=True)

    action: ResolutionAction
    decided_by: ResolutionActor
    winning_fact_id: UUID | None = None
    affected_fact_ids: tuple[UUID, ...] = ()
    rationale: NonEmptyText
    decided_at: AwareDatetime = Field(default_factory=_utc_now)

    @model_validator(mode="after")
    def validate_unique_affected_ids(self) -> Self:
        """Ensure affected_fact_ids contains no duplicate UUIDs."""
        if len(set(self.affected_fact_ids)) != len(self.affected_fact_ids):
            raise ValueError("affected_fact_ids must not contain duplicate UUIDs.")
        return self


class ConflictRecord(BaseModel):
    """Immutable validated link between two facts, their temporal comparison, and decision.

    Use ``with_decision()`` to produce a newly validated ``ConflictRecord`` with an
    updated status and ``ResolutionDecision`` rather than mutating fields in place.
    """

    model_config = ConfigDict(frozen=True)

    id: UUID = Field(default_factory=uuid4)
    conflict_type: ConflictType
    status: ConflictStatus = ConflictStatus.OPEN
    subject: NonEmptyTerm
    predicate: NonEmptyTerm
    existing_fact: FactReference
    incoming_fact: FactReference
    temporal_comparison: TemporalComparison
    decision: ResolutionDecision | None = None
    detected_at: AwareDatetime = Field(default_factory=_utc_now)

    @model_validator(mode="after")
    def validate_conflict_invariants(self) -> Self:
        """Enforce self-conflict, subject match, status/decision, and ID invariants."""
        if self.existing_fact.fact_id == self.incoming_fact.fact_id:
            raise ValueError("A fact cannot conflict with itself.")

        expected_subject = self.subject.casefold()
        if self.existing_fact.subject.casefold() != expected_subject:
            raise ValueError(
                "existing_fact.subject must match ConflictRecord.subject."
            )
        if self.incoming_fact.subject.casefold() != expected_subject:
            raise ValueError(
                "incoming_fact.subject must match ConflictRecord.subject."
            )

        pair_ids = {self.existing_fact.fact_id, self.incoming_fact.fact_id}

        if self.status is ConflictStatus.OPEN:
            if self.decision is not None:
                raise ValueError("OPEN ConflictRecord must not have a decision.")
            return self

        if self.decision is None:
            raise ValueError(
                f"ConflictRecord with status {self.status.value!r} requires a decision."
            )

        if (
            self.status is ConflictStatus.AUTO_RESOLVED
            and self.decision.decided_by is not ResolutionActor.SYSTEM
        ):
            raise ValueError("AUTO_RESOLVED conflicts must be decided_by SYSTEM.")

        if (
            self.status in {ConflictStatus.MANUALLY_RESOLVED, ConflictStatus.DISMISSED}
            and self.decision.decided_by is not ResolutionActor.USER
        ):
            raise ValueError(
                f"{self.status.value} conflicts must be decided_by USER."
            )

        if (
            self.decision.winning_fact_id is not None
            and self.decision.winning_fact_id not in pair_ids
        ):
            raise ValueError(
                "decision.winning_fact_id must reference existing_fact or incoming_fact."
            )

        if any(fact_id not in pair_ids for fact_id in self.decision.affected_fact_ids):
            raise ValueError(
                "decision.affected_fact_ids may only reference facts in this conflict."
            )

        return self

    def with_decision(
        self,
        status: ConflictStatus,
        decision: ResolutionDecision,
    ) -> Self:
        """Return a newly validated ConflictRecord with the given status and decision."""
        payload = self.model_dump()
        payload["status"] = status
        payload["decision"] = decision
        return type(self).model_validate(payload)
