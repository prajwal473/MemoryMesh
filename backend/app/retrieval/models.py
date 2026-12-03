"""Stage 6.1 Pydantic retrieval contracts, scoring models, and result invariants."""

from datetime import datetime, timezone
from enum import StrEnum
import math
from typing import Any, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.models.conflict import ConflictRecord
from app.models.memory import (
    AwareDatetime,
    ExtractedFact,
    FactStatus,
    MemorySource,
    NonEmptyTerm,
    NonEmptyText,
    TemporalBound,
    TemporalPrecision,
)
from app.temporal.intervals import TemporalComparison, TemporalEnvelope

SCORE_WEIGHT_SUBJECT = 0.25
SCORE_WEIGHT_PREDICATE = 0.25
SCORE_WEIGHT_LEXICAL = 0.20
SCORE_WEIGHT_TEMPORAL = 0.20
SCORE_WEIGHT_STATUS = 0.06
SCORE_WEIGHT_CONFLICT = 0.04


def _utc_now() -> datetime:
    """Return current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def _reject_bool_for_int(value: Any, *, field_name: str) -> Any:
    if type(value) is bool:
        raise ValueError(f"{field_name} must be a positive integer, not bool.")
    return value


def _reject_bool_for_float(value: Any, *, field_name: str) -> Any:
    if type(value) is bool:
        raise ValueError(f"{field_name} must be a finite float, not bool.")
    if isinstance(value, (int, float)) and not math.isfinite(float(value)):
        raise ValueError(f"{field_name} must be finite.")
    return value


class TemporalIntent(StrEnum):
    """Temporal focus expressed or inferred from a retrieval query."""

    CURRENT = "current"
    HISTORICAL = "historical"
    POINT_OR_RANGE = "point_or_range"
    ANY = "any"


class FactTemporalClassification(StrEnum):
    """Temporal and lifecycle classification of a retrieved fact relative to query intent."""

    CURRENT_ACTIVE = "current_active"
    CURRENT_POSSIBLE = "current_possible"
    HISTORICAL = "historical"
    FUTURE = "future"
    CONFLICTING_UNRESOLVED = "conflicting_unresolved"
    RETRACTED = "retracted"
    TENTATIVE = "tentative"
    UNKNOWN_TIME = "unknown_time"


class RetrievalAnswerability(StrEnum):
    """High-level epistemic answerability state derived from retrieved facts and conflicts."""

    SUPPORTED_CURRENT = "supported_current"
    POSSIBLE_CURRENT = "possible_current"
    SUPPORTED_HISTORICAL = "supported_historical"
    UNRESOLVED_CONTRADICTION = "unresolved_contradiction"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class TemporalConstraint(BaseModel):
    """Precision-preserving temporal constraint extracted from a retrieval query."""

    model_config = ConfigDict(frozen=True)

    raw_expression: str | None = None
    start_precision: TemporalPrecision = TemporalPrecision.UNKNOWN
    end_precision: TemporalPrecision = TemporalPrecision.UNKNOWN
    start_bound: TemporalBound | None = None
    end_bound: TemporalBound | None = None
    target_envelope: TemporalEnvelope | None = None

    @model_validator(mode="after")
    def validate_constraint_consistency(self) -> Self:
        """Ensure extracted temporal bounds and envelope precisions align cleanly."""
        if self.raw_expression is not None and not self.raw_expression.strip():
            raise ValueError("raw_expression cannot be empty or whitespace-only.")
        if (
            self.start_bound is not None
            and self.start_bound.precision is not self.start_precision
        ):
            raise ValueError("start_precision must match start_bound.precision.")
        if (
            self.end_bound is not None
            and self.end_bound.precision is not self.end_precision
        ):
            raise ValueError("end_precision must match end_bound.precision.")
        if self.target_envelope is not None:
            if self.target_envelope.start_precision is not self.start_precision:
                raise ValueError(
                    "start_precision must match target_envelope.start_precision."
                )
            if self.target_envelope.end_precision is not self.end_precision:
                raise ValueError(
                    "end_precision must match target_envelope.end_precision."
                )
        return self


class RetrievalQuery(BaseModel):
    """Deterministic parsed representation of a memory retrieval query."""

    model_config = ConfigDict(frozen=True)

    original_query: NonEmptyText
    normalized_query: NonEmptyText
    subject_hints: tuple[NonEmptyTerm, ...] = ()
    predicate_hints: tuple[NonEmptyTerm, ...] = ()
    predicate_surface_keys: tuple[NonEmptyTerm, ...] = ()
    lexical_tokens: tuple[NonEmptyTerm, ...] = ()
    temporal_intent: TemporalIntent = TemporalIntent.ANY
    temporal_constraint: TemporalConstraint | None = None
    as_of: AwareDatetime = Field(default_factory=_utc_now)
    include_retracted_audit: bool = False
    limit: int = Field(default=10, gt=0, le=100)

    @field_validator("limit", mode="before")
    @classmethod
    def _validate_limit_not_bool(cls, value: Any) -> Any:
        return _reject_bool_for_int(value, field_name="limit")

    @field_validator("as_of", mode="after")
    @classmethod
    def _normalize_as_of_to_utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_temporal_requirements(self) -> Self:
        """Ensure POINT_OR_RANGE queries carry an explicit target TemporalEnvelope."""
        if self.temporal_intent is TemporalIntent.POINT_OR_RANGE:
            if (
                self.temporal_constraint is None
                or self.temporal_constraint.target_envelope is None
            ):
                raise ValueError(
                    "POINT_OR_RANGE temporal_intent requires temporal_constraint.target_envelope."
                )
        return self


class ScoreBreakdown(BaseModel):
    """Bounded deterministic relevance score components with separate confidence tie-breaker."""

    model_config = ConfigDict(frozen=True)

    subject: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    predicate: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    lexical: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    temporal: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    status: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    conflict: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    confidence_tie_breaker: float = Field(
        default=0.0, ge=0.0, le=1.0, allow_inf_nan=False
    )
    total_score: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)

    @field_validator(
        "subject",
        "predicate",
        "lexical",
        "temporal",
        "status",
        "conflict",
        "confidence_tie_breaker",
        "total_score",
        mode="before",
    )
    @classmethod
    def _validate_numeric_not_bool(cls, value: Any, info: Any) -> Any:
        return _reject_bool_for_float(value, field_name=info.field_name)

    @model_validator(mode="after")
    def validate_or_compute_total_score(self) -> Self:
        """Compute total_score strictly from domain weights (excluding confidence_tie_breaker)."""
        expected = round(
            SCORE_WEIGHT_SUBJECT * self.subject
            + SCORE_WEIGHT_PREDICATE * self.predicate
            + SCORE_WEIGHT_LEXICAL * self.lexical
            + SCORE_WEIGHT_TEMPORAL * self.temporal
            + SCORE_WEIGHT_STATUS * self.status
            + SCORE_WEIGHT_CONFLICT * self.conflict,
            9,
        )
        expected = min(1.0, max(0.0, expected))
        if "total_score" in self.model_fields_set:
            if abs(self.total_score - expected) > 1e-6:
                raise ValueError(
                    f"total_score {self.total_score} does not match weighted formula {expected}."
                )
        else:
            object.__setattr__(self, "total_score", expected)
        return self


class RetrievedFactItem(BaseModel):
    """Retrieved ExtractedFact enriched with memory provenance, classification, and score."""

    model_config = ConfigDict(frozen=True)

    fact: ExtractedFact
    memory_id: UUID
    memory_original_text: NonEmptyText
    memory_created_at: AwareDatetime
    memory_source: MemorySource
    canonical_predicate: NonEmptyTerm
    classification: FactTemporalClassification
    temporal_comparison: TemporalComparison | None = None
    conflict_ids: tuple[UUID, ...] = ()
    is_contradiction_participant: bool = False
    is_resolved_loser: bool = False
    score: ScoreBreakdown

    @model_validator(mode="after")
    def validate_retraction_classification(self) -> Self:
        """Ensure RETRACTED ExtractedFacts carry RETRACTED classification consistently."""
        if (
            self.fact.status is FactStatus.RETRACTED
            and self.classification is not FactTemporalClassification.RETRACTED
        ):
            raise ValueError(
                "RETRACTED ExtractedFact must use FactTemporalClassification.RETRACTED."
            )
        if (
            self.classification is FactTemporalClassification.RETRACTED
            and self.fact.status is not FactStatus.RETRACTED
        ):
            raise ValueError(
                "FactTemporalClassification.RETRACTED requires FactStatus.RETRACTED."
            )
        return self


class RetrievedConflictContext(BaseModel):
    """ConflictRecord context surfaced alongside retrieved facts."""

    model_config = ConfigDict(frozen=True)

    conflict: ConflictRecord
    involved_in_top_results: bool = True


class RetrievalWarning(BaseModel):
    """Structured diagnostic warning for downstream answer generation."""

    model_config = ConfigDict(frozen=True)

    code: NonEmptyTerm
    message: NonEmptyText
    related_fact_ids: tuple[UUID, ...] = ()
    related_conflict_ids: tuple[UUID, ...] = ()


class RetrievalResult(BaseModel):
    """Immutable conflict-aware and temporally classified retrieval output."""

    model_config = ConfigDict(frozen=True)

    query: RetrievalQuery
    answerability: RetrievalAnswerability
    facts: tuple[RetrievedFactItem, ...] = ()
    retracted_facts: tuple[RetrievedFactItem, ...] = ()
    conflicts: tuple[RetrievedConflictContext, ...] = ()
    warnings: tuple[RetrievalWarning, ...] = ()
    total_candidates_evaluated: int = Field(default=0, ge=0)

    @field_validator("total_candidates_evaluated", mode="before")
    @classmethod
    def _validate_candidates_count_not_bool(cls, value: Any) -> Any:
        return _reject_bool_for_int(value, field_name="total_candidates_evaluated")

    @model_validator(mode="after")
    def validate_result_invariants(self) -> Self:
        """Enforce zero-retraction-leakage and uniqueness across result buckets."""
        seen_facts: set[UUID] = set()
        for item in self.facts:
            if (
                item.fact.status is FactStatus.RETRACTED
                or item.classification is FactTemporalClassification.RETRACTED
            ):
                raise ValueError(
                    f"RETRACTED fact {item.fact.id} cannot appear in confirmed RetrievalResult.facts."
                )
            if item.fact.id in seen_facts:
                raise ValueError(
                    f"Duplicate fact id {item.fact.id} in RetrievalResult.facts."
                )
            seen_facts.add(item.fact.id)

        seen_retracted: set[UUID] = set()
        for item in self.retracted_facts:
            if item.classification is not FactTemporalClassification.RETRACTED:
                raise ValueError(
                    f"Item {item.fact.id} in retracted_facts must have RETRACTED classification."
                )
            if item.fact.id in seen_retracted:
                raise ValueError(
                    f"Duplicate fact id {item.fact.id} in RetrievalResult.retracted_facts."
                )
            seen_retracted.add(item.fact.id)

        return self
