"""Stage 7.1 & 7.2 immutable Pydantic contracts for planning, evidence, and grounded answers."""

from collections.abc import Sequence
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.models.conflict import ConflictStatus, ConflictType, ResolutionAction
from app.models.memory import (
    AwareDatetime,
    ClaimIntent,
    FactStatus,
    MemorySource,
    NonEmptyTerm,
    NonEmptyText,
    TemporalBound,
)
from app.retrieval.models import (
    FactTemporalClassification,
    RetrievalAnswerability,
    RetrievalQuery,
    RetrievalWarning,
    TemporalIntent,
)
from app.temporal.intervals import TemporalComparison, TemporalEnvelope

MAX_SUB_QUERIES = 4


def _utc_now() -> datetime:
    """Return current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def _reject_bool_for_int(value: Any, *, field_name: str) -> Any:
    if type(value) is bool:
        raise ValueError(f"{field_name} must be an int, not bool.")
    return value


def _reject_bool_for_float(value: Any, *, field_name: str) -> Any:
    if type(value) is bool:
        raise ValueError(f"{field_name} must be a float, not bool.")
    return value


def _reject_bool_sequence(values: Any, *, field_name: str) -> Any:
    if isinstance(values, (list, tuple)):
        for item in values:
            if type(item) is bool:
                raise ValueError(f"{field_name} entries must be int, not bool.")
    return values


class QuestionKind(StrEnum):
    """High-level question classification produced deterministically by QuestionAnalyzer."""

    SINGLE = "single"
    HISTORICAL = "historical"
    COMPARATIVE = "comparative"
    MULTI_PART = "multi_part"
    FOLLOW_UP = "follow_up"


class SupportLevel(StrEnum):
    """Epistemic support level for a single subquery or aggregated EvidenceBundle."""

    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNRESOLVED_CONFLICT = "unresolved_conflict"
    UNSUPPORTED = "unsupported"


class EvidenceRole(StrEnum):
    """Isolated evidence role separating confirmed, historical, uncertain, conflict, and retracted items."""

    CONFIRMED_CURRENT = "confirmed_current"
    HISTORICAL = "historical"
    POSSIBLE_OR_UNCERTAIN = "possible_or_uncertain"
    TENTATIVE = "tentative"
    FUTURE = "future"
    CONFLICTING_UNRESOLVED = "conflicting_unresolved"
    RETRACTED_AUDIT = "retracted_audit"


CLASSIFICATION_TO_EVIDENCE_ROLE: dict[FactTemporalClassification, EvidenceRole] = {
    FactTemporalClassification.CURRENT_ACTIVE: EvidenceRole.CONFIRMED_CURRENT,
    FactTemporalClassification.HISTORICAL: EvidenceRole.HISTORICAL,
    FactTemporalClassification.CURRENT_POSSIBLE: EvidenceRole.POSSIBLE_OR_UNCERTAIN,
    FactTemporalClassification.UNKNOWN_TIME: EvidenceRole.POSSIBLE_OR_UNCERTAIN,
    FactTemporalClassification.TENTATIVE: EvidenceRole.TENTATIVE,
    FactTemporalClassification.FUTURE: EvidenceRole.FUTURE,
    FactTemporalClassification.CONFLICTING_UNRESOLVED: EvidenceRole.CONFLICTING_UNRESOLVED,
    FactTemporalClassification.RETRACTED: EvidenceRole.RETRACTED_AUDIT,
}

ALLOWED_CLASSIFICATIONS_BY_FACT_STATUS: dict[
    FactStatus, frozenset[FactTemporalClassification]
] = {
    FactStatus.ACTIVE: frozenset(
        {
            FactTemporalClassification.CURRENT_ACTIVE,
            FactTemporalClassification.CURRENT_POSSIBLE,
            FactTemporalClassification.HISTORICAL,
            FactTemporalClassification.FUTURE,
            FactTemporalClassification.CONFLICTING_UNRESOLVED,
            FactTemporalClassification.UNKNOWN_TIME,
        }
    ),
    FactStatus.EXPIRED: frozenset(
        {
            FactTemporalClassification.CURRENT_ACTIVE,
            FactTemporalClassification.CURRENT_POSSIBLE,
            FactTemporalClassification.HISTORICAL,
            FactTemporalClassification.FUTURE,
            FactTemporalClassification.CONFLICTING_UNRESOLVED,
            FactTemporalClassification.UNKNOWN_TIME,
        }
    ),
    FactStatus.SUPERSEDED: frozenset(
        {
            FactTemporalClassification.HISTORICAL,
            FactTemporalClassification.FUTURE,
            FactTemporalClassification.CONFLICTING_UNRESOLVED,
            FactTemporalClassification.UNKNOWN_TIME,
        }
    ),
    FactStatus.CONFLICTING: frozenset(
        {
            FactTemporalClassification.CONFLICTING_UNRESOLVED,
            FactTemporalClassification.HISTORICAL,
            FactTemporalClassification.FUTURE,
        }
    ),
    FactStatus.TENTATIVE: frozenset(
        {
            FactTemporalClassification.TENTATIVE,
            FactTemporalClassification.HISTORICAL,
            FactTemporalClassification.FUTURE,
        }
    ),
    FactStatus.RETRACTED: frozenset({FactTemporalClassification.RETRACTED}),
}


def compute_bundle_support_level(levels: Sequence[SupportLevel]) -> SupportLevel:
    """Aggregate per-subquery support levels without letting one conflict erase others."""
    if not levels:
        return SupportLevel.UNSUPPORTED
    unique = set(levels)
    if len(unique) == 1:
        return levels[0]
    if SupportLevel.SUPPORTED in unique or SupportLevel.PARTIALLY_SUPPORTED in unique:
        return SupportLevel.PARTIALLY_SUPPORTED
    if SupportLevel.UNRESOLVED_CONFLICT in unique:
        return SupportLevel.UNRESOLVED_CONFLICT
    return SupportLevel.PARTIALLY_SUPPORTED


class ConversationTurn(BaseModel):
    """Immutable record of a prior QA turn for bounded follow-up resolution."""

    model_config = ConfigDict(frozen=True)

    question: NonEmptyText
    answer_summary: NonEmptyText | None = None
    resolved_subjects: tuple[NonEmptyTerm, ...] = ()
    resolved_predicates: tuple[NonEmptyTerm, ...] = ()
    temporal_intent: TemporalIntent | None = None
    temporal_raw_expression: NonEmptyText | None = None


class ConversationContext(BaseModel):
    """Caller-supplied immutable history of prior conversation turns."""

    model_config = ConfigDict(frozen=True)

    turns: tuple[ConversationTurn, ...] = ()

    @property
    def latest_turn(self) -> ConversationTurn | None:
        """Return the most recent ConversationTurn, or None when empty."""
        return self.turns[-1] if self.turns else None


class SubQuerySpec(BaseModel):
    """Single decomposed sub-question mapped to a validated Stage 6 RetrievalQuery."""

    model_config = ConfigDict(frozen=True)

    sub_question: NonEmptyText
    retrieval_query: RetrievalQuery
    is_follow_up_resolved: bool = False
    is_ambiguous_follow_up: bool = False
    ambiguity_note: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_ambiguity_note_consistency(self) -> Self:
        """Ensure ambiguous follow-ups carry an explicit diagnostic note."""
        if self.is_ambiguous_follow_up and self.ambiguity_note is None:
            raise ValueError(
                "ambiguity_note is required when is_ambiguous_follow_up is True."
            )
        if self.is_follow_up_resolved and self.is_ambiguous_follow_up:
            raise ValueError(
                "A SubQuerySpec cannot be both follow_up_resolved and ambiguous_follow_up."
            )
        return self


class QuestionPlan(BaseModel):
    """Deterministic Stage 7.1 plan binding a user question to 1..4 RetrievalQueries."""

    model_config = ConfigDict(frozen=True)

    original_question: NonEmptyText
    normalized_question: NonEmptyText
    question_kind: QuestionKind
    as_of: AwareDatetime = Field(default_factory=_utc_now)
    sub_queries: tuple[SubQuerySpec, ...] = Field(
        min_length=1, max_length=MAX_SUB_QUERIES
    )
    is_ambiguous_follow_up: bool = False
    truncated_sub_queries: bool = False
    planning_notes: tuple[NonEmptyText, ...] = ()

    @field_validator("as_of", mode="after")
    @classmethod
    def _normalize_as_of_to_utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_sub_query_alignment(self) -> Self:
        """Ensure every sub-query shares as_of and plan ambiguity reflects sub-queries."""
        for spec in self.sub_queries:
            if spec.retrieval_query.as_of != self.as_of:
                raise ValueError(
                    "Every SubQuerySpec.retrieval_query.as_of must match QuestionPlan.as_of."
                )
        expected_ambiguous = any(spec.is_ambiguous_follow_up for spec in self.sub_queries)
        if self.is_ambiguous_follow_up != expected_ambiguous:
            raise ValueError(
                "QuestionPlan.is_ambiguous_follow_up must match whether any SubQuerySpec is ambiguous."
            )
        return self


class UntrustedMemoryText(BaseModel):
    """Untrusted verbatim user/memory prose quarantined from authoritative system fields."""

    model_config = ConfigDict(frozen=True)

    memory_original_text: NonEmptyText
    fact_evidence_text: NonEmptyText | None = None


class EvidenceFactEntry(BaseModel):
    """Immutable fact provenance record combining authoritative metadata and quarantined text."""

    model_config = ConfigDict(frozen=True)

    fact_id: UUID
    memory_id: UUID
    subject: NonEmptyTerm
    predicate: NonEmptyTerm
    canonical_predicate: NonEmptyTerm
    value: NonEmptyTerm
    role: EvidenceRole
    fact_status: FactStatus
    fact_intent: ClaimIntent
    classification: FactTemporalClassification
    valid_from: AwareDatetime | None = None
    valid_until: AwareDatetime | None = None
    temporal_start: TemporalBound | None = None
    temporal_end: TemporalBound | None = None
    is_ongoing: bool | None = None
    temporal_label: NonEmptyText
    temporal_comparison: TemporalComparison | None = None
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    score_total: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    conflict_ids: tuple[UUID, ...] = ()
    is_contradiction_participant: bool = False
    is_resolved_loser: bool = False
    memory_created_at: AwareDatetime
    memory_source: MemorySource
    untrusted_text: UntrustedMemoryText

    @field_validator("confidence", "score_total", mode="before")
    @classmethod
    def _reject_bool_scores(cls, value: Any, info: Any) -> Any:
        return _reject_bool_for_float(value, field_name=info.field_name)

    @field_validator("valid_from", "valid_until", "memory_created_at", mode="after")
    @classmethod
    def _normalize_datetimes_to_utc(cls, value: datetime | None) -> datetime | None:
        return None if value is None else value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_role_status_invariants(self) -> Self:
        """Enforce consistent FactStatus, classification, role, and retraction isolation."""
        if (
            self.fact_status is FactStatus.RETRACTED
            or self.classification is FactTemporalClassification.RETRACTED
        ):
            if self.role is not EvidenceRole.RETRACTED_AUDIT:
                raise ValueError(
                    "RETRACTED facts must exclusively use EvidenceRole.RETRACTED_AUDIT."
                )
        elif self.role is EvidenceRole.RETRACTED_AUDIT:
            raise ValueError(
                "EvidenceRole.RETRACTED_AUDIT requires a RETRACTED fact_status and classification."
            )

        expected_role = CLASSIFICATION_TO_EVIDENCE_ROLE[self.classification]
        if self.role is not expected_role:
            raise ValueError(
                f"EvidenceRole {self.role.value!r} does not match classification {self.classification.value!r} "
                f"(expected {expected_role.value!r})."
            )

        allowed_classifications = ALLOWED_CLASSIFICATIONS_BY_FACT_STATUS[self.fact_status]
        if self.classification not in allowed_classifications:
            raise ValueError(
                f"FactStatus {self.fact_status.value!r} is incompatible with classification {self.classification.value!r}."
            )

        if self.is_contradiction_participant and self.role in {
            EvidenceRole.CONFIRMED_CURRENT,
            EvidenceRole.POSSIBLE_OR_UNCERTAIN,
        }:
            raise ValueError(
                f"Contradiction participant {self.fact_id} cannot hold role {self.role.value!r}."
            )

        if len(set(self.conflict_ids)) != len(self.conflict_ids):
            raise ValueError("conflict_ids must not contain duplicate UUIDs.")
        return self


class EvidenceConflictParticipant(BaseModel):
    """Snapshot summary of one side of a ConflictRecord."""

    model_config = ConfigDict(frozen=True)

    fact_id: UUID
    memory_id: UUID
    subject: NonEmptyTerm
    predicate: NonEmptyTerm
    value: NonEmptyTerm
    fact_status: FactStatus
    untrusted_evidence_text: NonEmptyText
    memory_created_at: AwareDatetime | None = None
    temporal_label: NonEmptyText | None = None

    @field_validator("memory_created_at", mode="after")
    @classmethod
    def _normalize_memory_created_at_utc(
        cls, value: datetime | None
    ) -> datetime | None:
        return None if value is None else value.astimezone(timezone.utc)


class EvidenceConflictEntry(BaseModel):
    """Immutable conflict provenance preserved for downstream explanation and validation."""

    model_config = ConfigDict(frozen=True)

    conflict_id: UUID
    conflict_type: ConflictType
    status: ConflictStatus
    subject: NonEmptyTerm
    predicate: NonEmptyTerm
    existing_participant: EvidenceConflictParticipant
    incoming_participant: EvidenceConflictParticipant
    detected_at: AwareDatetime
    decision_action: ResolutionAction | None = None
    winning_fact_id: UUID | None = None
    decision_rationale: NonEmptyText | None = None
    involved_in_top_results: bool = True

    @field_validator("detected_at", mode="after")
    @classmethod
    def _normalize_detected_at_utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_open_vs_resolved_decision(self) -> Self:
        """Mirror ConflictRecord invariants: distinct participants, valid winner, and decision rationale."""
        if self.existing_participant.fact_id == self.incoming_participant.fact_id:
            raise ValueError("Conflict participants must have distinct fact_ids.")

        pair_ids = {
            self.existing_participant.fact_id,
            self.incoming_participant.fact_id,
        }
        if self.winning_fact_id is not None and self.winning_fact_id not in pair_ids:
            raise ValueError(
                "winning_fact_id must reference existing_participant or incoming_participant."
            )

        if self.status is ConflictStatus.OPEN:
            if (
                self.decision_action is not None
                or self.winning_fact_id is not None
                or self.decision_rationale is not None
            ):
                raise ValueError(
                    "OPEN EvidenceConflictEntry cannot have decision metadata."
                )
        else:
            if self.decision_action is None:
                raise ValueError(
                    f"Terminal conflict {self.conflict_id} requires decision_action."
                )
            if self.decision_rationale is None:
                raise ValueError(
                    f"Terminal conflict {self.conflict_id} requires decision_rationale."
                )
        return self


class SubQueryEvidence(BaseModel):
    """Per-subquery retrieval outcome and support assessment."""

    model_config = ConfigDict(frozen=True)

    sub_question: NonEmptyText
    retrieval_query: RetrievalQuery
    answerability: RetrievalAnswerability
    support_level: SupportLevel
    fact_ids: tuple[UUID, ...] = ()
    retracted_fact_ids: tuple[UUID, ...] = ()
    open_conflict_ids: tuple[UUID, ...] = ()
    resolved_conflict_ids: tuple[UUID, ...] = ()
    warning_codes: tuple[NonEmptyTerm, ...] = ()
    total_candidates_evaluated: int = Field(default=0, ge=0)

    @field_validator("total_candidates_evaluated", mode="before")
    @classmethod
    def _validate_candidates_not_bool(cls, value: Any) -> Any:
        return _reject_bool_for_int(value, field_name="total_candidates_evaluated")

    @model_validator(mode="after")
    def validate_unique_and_disjoint_ids(self) -> Self:
        """Reject duplicate or cross-partition IDs within a SubQueryEvidence entry."""
        id_lists = (
            ("fact_ids", self.fact_ids),
            ("retracted_fact_ids", self.retracted_fact_ids),
            ("open_conflict_ids", self.open_conflict_ids),
            ("resolved_conflict_ids", self.resolved_conflict_ids),
        )
        for field_name, values in id_lists:
            if len(set(values)) != len(values):
                raise ValueError(f"{field_name} must not contain duplicate UUIDs.")
        if set(self.fact_ids) & set(self.retracted_fact_ids):
            raise ValueError(
                "A fact_id cannot appear in both fact_ids and retracted_fact_ids."
            )
        if set(self.open_conflict_ids) & set(self.resolved_conflict_ids):
            raise ValueError(
                "A conflict_id cannot appear in both open_conflict_ids and resolved_conflict_ids."
            )
        return self


class EvidenceBundle(BaseModel):
    """Immutable Stage 7.1 evidence package isolated by role, temporality, and conflicts."""

    model_config = ConfigDict(frozen=True)

    plan: QuestionPlan
    subquery_evidence: tuple[SubQueryEvidence, ...] = Field(
        min_length=1, max_length=MAX_SUB_QUERIES
    )
    support_level: SupportLevel
    confirmed_current_facts: tuple[EvidenceFactEntry, ...] = ()
    historical_facts: tuple[EvidenceFactEntry, ...] = ()
    uncertain_facts: tuple[EvidenceFactEntry, ...] = ()
    tentative_facts: tuple[EvidenceFactEntry, ...] = ()
    future_facts: tuple[EvidenceFactEntry, ...] = ()
    conflicting_facts: tuple[EvidenceFactEntry, ...] = ()
    retracted_audit_facts: tuple[EvidenceFactEntry, ...] = ()
    open_conflicts: tuple[EvidenceConflictEntry, ...] = ()
    resolved_conflicts: tuple[EvidenceConflictEntry, ...] = ()
    warnings: tuple[RetrievalWarning, ...] = ()

    @property
    def as_of(self) -> datetime:
        """Return the canonical UTC as_of instant from the underlying QuestionPlan."""
        return self.plan.as_of

    @property
    def non_retracted_fact_ids(self) -> frozenset[UUID]:
        """Return UUIDs of all non-retracted facts across every non-retracted bucket."""
        buckets = (
            self.confirmed_current_facts,
            self.historical_facts,
            self.uncertain_facts,
            self.tentative_facts,
            self.future_facts,
            self.conflicting_facts,
        )
        return frozenset(entry.fact_id for bucket in buckets for entry in bucket)

    @property
    def retracted_fact_ids(self) -> frozenset[UUID]:
        """Return UUIDs of quarantined retracted audit facts."""
        return frozenset(entry.fact_id for entry in self.retracted_audit_facts)

    @property
    def open_conflict_ids(self) -> frozenset[UUID]:
        """Return UUIDs of unresolved OPEN conflicts present in the bundle."""
        return frozenset(conflict.conflict_id for conflict in self.open_conflicts)

    @model_validator(mode="after")
    def validate_bundle_invariants(self) -> Self:
        """Enforce zero retraction leakage, conflict status partitioning, and uniqueness."""
        if len(self.subquery_evidence) != len(self.plan.sub_queries):
            raise ValueError(
                "subquery_evidence count must match plan.sub_queries count."
            )

        for index, (spec, sub_ev) in enumerate(
            zip(self.plan.sub_queries, self.subquery_evidence, strict=True)
        ):
            if sub_ev.sub_question != spec.sub_question:
                raise ValueError(
                    f"subquery_evidence[{index}].sub_question does not match plan.sub_queries[{index}].sub_question."
                )
            if sub_ev.retrieval_query != spec.retrieval_query:
                raise ValueError(
                    f"subquery_evidence[{index}].retrieval_query does not match plan.sub_queries[{index}].retrieval_query."
                )

        expected_support = compute_bundle_support_level(
            tuple(sub_ev.support_level for sub_ev in self.subquery_evidence)
        )
        if self.support_level is not expected_support:
            raise ValueError(
                f"EvidenceBundle.support_level {self.support_level.value!r} does not match "
                f"aggregated subquery support level {expected_support.value!r}."
            )

        expected_buckets: tuple[tuple[str, tuple[EvidenceFactEntry, ...], frozenset[EvidenceRole]], ...] = (
            ("confirmed_current_facts", self.confirmed_current_facts, frozenset({EvidenceRole.CONFIRMED_CURRENT})),
            ("historical_facts", self.historical_facts, frozenset({EvidenceRole.HISTORICAL})),
            ("uncertain_facts", self.uncertain_facts, frozenset({EvidenceRole.POSSIBLE_OR_UNCERTAIN})),
            ("tentative_facts", self.tentative_facts, frozenset({EvidenceRole.TENTATIVE})),
            ("future_facts", self.future_facts, frozenset({EvidenceRole.FUTURE})),
            ("conflicting_facts", self.conflicting_facts, frozenset({EvidenceRole.CONFLICTING_UNRESOLVED})),
            ("retracted_audit_facts", self.retracted_audit_facts, frozenset({EvidenceRole.RETRACTED_AUDIT})),
        )

        seen_non_retracted: set[UUID] = set()
        for bucket_name, entries, allowed_roles in expected_buckets:
            is_retracted_bucket = bucket_name == "retracted_audit_facts"
            seen_in_bucket: set[UUID] = set()
            for entry in entries:
                if entry.role not in allowed_roles:
                    raise ValueError(
                        f"Fact {entry.fact_id} with role {entry.role.value!r} cannot be placed in {bucket_name}."
                    )
                if not is_retracted_bucket and (
                    entry.fact_status is FactStatus.RETRACTED
                    or entry.classification is FactTemporalClassification.RETRACTED
                ):
                    raise ValueError(
                        f"RETRACTED fact {entry.fact_id} cannot enter {bucket_name}."
                    )
                if entry.fact_id in seen_in_bucket:
                    raise ValueError(
                        f"Duplicate fact_id {entry.fact_id} in {bucket_name}."
                    )
                seen_in_bucket.add(entry.fact_id)
                if not is_retracted_bucket:
                    if entry.fact_id in seen_non_retracted:
                        raise ValueError(
                            f"Fact {entry.fact_id} appears in multiple non-retracted buckets."
                        )
                    seen_non_retracted.add(entry.fact_id)

        seen_open_conflicts: set[UUID] = set()
        for conflict in self.open_conflicts:
            if conflict.status is not ConflictStatus.OPEN:
                raise ValueError(
                    f"Conflict {conflict.conflict_id} in open_conflicts must have OPEN status."
                )
            if conflict.conflict_id in seen_open_conflicts:
                raise ValueError(
                    f"Duplicate conflict_id {conflict.conflict_id} in open_conflicts."
                )
            seen_open_conflicts.add(conflict.conflict_id)

        seen_resolved_conflicts: set[UUID] = set()
        for conflict in self.resolved_conflicts:
            if conflict.status is ConflictStatus.OPEN:
                raise ValueError(
                    f"Conflict {conflict.conflict_id} in resolved_conflicts cannot be OPEN."
                )
            if conflict.conflict_id in seen_resolved_conflicts:
                raise ValueError(
                    f"Duplicate conflict_id {conflict.conflict_id} in resolved_conflicts."
                )
            seen_resolved_conflicts.add(conflict.conflict_id)

        seen_retracted = {entry.fact_id for entry in self.retracted_audit_facts}
        for index, sub_ev in enumerate(self.subquery_evidence):
            missing_facts = set(sub_ev.fact_ids) - seen_non_retracted
            if missing_facts:
                raise ValueError(
                    f"subquery_evidence[{index}].fact_ids references unknown fact_id(s): "
                    f"{sorted(str(fid) for fid in missing_facts)}."
                )
            missing_retracted = set(sub_ev.retracted_fact_ids) - seen_retracted
            if missing_retracted:
                raise ValueError(
                    f"subquery_evidence[{index}].retracted_fact_ids references unknown fact_id(s): "
                    f"{sorted(str(fid) for fid in missing_retracted)}."
                )
            missing_open = set(sub_ev.open_conflict_ids) - seen_open_conflicts
            if missing_open:
                raise ValueError(
                    f"subquery_evidence[{index}].open_conflict_ids references unknown conflict_id(s): "
                    f"{sorted(str(cid) for cid in missing_open)}."
                )
            missing_resolved = set(sub_ev.resolved_conflict_ids) - seen_resolved_conflicts
            if missing_resolved:
                raise ValueError(
                    f"subquery_evidence[{index}].resolved_conflict_ids references unknown conflict_id(s): "
                    f"{sorted(str(cid) for cid in missing_resolved)}."
                )

        return self


# ---------------------------------------------------------------------------
# Stage 7.2 Contracts: Proposals, Validation, Citations & Grounded Answers
# ---------------------------------------------------------------------------


class ClaimKind(StrEnum):
    """Category of atomic claim proposed by the answer model."""

    FACT_ASSERTION = "fact_assertion"
    TENTATIVE_ASSERTION = "tentative_assertion"
    UNRESOLVED_CONFLICT_NOTICE = "unresolved_conflict_notice"
    INSUFFICIENT_EVIDENCE_NOTICE = "insufficient_evidence_notice"


class ClaimTemporalStatus(StrEnum):
    """Temporal modality asserted by a proposed or validated claim."""

    CURRENT = "current"
    HISTORICAL = "historical"
    UNCERTAIN_TIME = "uncertain_time"
    TENTATIVE = "tentative"
    FUTURE = "future"
    NOT_APPLICABLE = "not_applicable"


class RejectionReason(StrEnum):
    """Deterministic rejection cause assigned when a proposed claim fails grounding."""

    INVALID_SUBQUERY_INDEX = "invalid_subquery_index"
    AMBIGUOUS_FOLLOW_UP_UNRESOLVED = "ambiguous_follow_up_unresolved"
    MISSING_CITATION = "missing_citation"
    UNKNOWN_EVIDENCE_ID = "unknown_evidence_id"
    CROSS_SUBQUERY_CITATION = "cross_subquery_citation"
    RETRACTED_EVIDENCE_CITED = "retracted_evidence_cited"
    CONFLICTING_FACT_ASSERTED = "conflicting_fact_asserted"
    TEMPORAL_ROLE_MISMATCH = "temporal_role_mismatch"
    TENTATIVE_AS_CONFIRMED = "tentative_as_confirmed"
    UNSUPPORTED_SUBJECT_OR_PREDICATE = "unsupported_subject_or_predicate"
    UNSUPPORTED_VALUE = "unsupported_value"
    UNSUPPORTED_TEMPORAL_DETAIL = "unsupported_temporal_detail"
    UNGROUNDED_EXTRA_DETAILS = "ungrounded_extra_details"
    PARTIAL_RANGE_OVERCLAIM = "partial_range_overclaim"


class GroundedAnswerStatus(StrEnum):
    """Explicit execution and verification status for GroundedAnswer."""

    COMPLETED = "completed"
    COMPLETED_DETERMINISTIC = "completed_deterministic"
    DEGRADED_PROVIDER_FALLBACK = "degraded_provider_fallback"
    ALL_ELIGIBLE_CLAIMS_REJECTED = "all_eligible_claims_rejected"


class ProposedClaim(BaseModel):
    """Atomic candidate claim proposed by an LLM prior to independent validation."""

    model_config = ConfigDict(frozen=True)

    sub_question_index: int = Field(ge=0)
    claim_kind: ClaimKind
    subject: NonEmptyTerm | None = None
    predicate: NonEmptyTerm | None = None
    value: NonEmptyTerm | None = None
    temporal_status: ClaimTemporalStatus = ClaimTemporalStatus.NOT_APPLICABLE
    temporal_expression: NonEmptyText | None = None
    claim_statement: NonEmptyText | None = None
    cited_fact_ids: tuple[UUID, ...] = ()
    cited_conflict_ids: tuple[UUID, ...] = ()

    @field_validator("sub_question_index", mode="before")
    @classmethod
    def _reject_bool_sub_question_index(cls, value: Any) -> Any:
        return _reject_bool_for_int(value, field_name="sub_question_index")

    @model_validator(mode="after")
    def validate_claim_structure(self) -> Self:
        """Enforce unique citations and required slots per ClaimKind."""
        if len(set(self.cited_fact_ids)) != len(self.cited_fact_ids):
            raise ValueError("cited_fact_ids must not contain duplicate UUIDs.")
        if len(set(self.cited_conflict_ids)) != len(self.cited_conflict_ids):
            raise ValueError("cited_conflict_ids must not contain duplicate UUIDs.")

        if self.claim_kind in {ClaimKind.FACT_ASSERTION, ClaimKind.TENTATIVE_ASSERTION}:
            if self.subject is None or self.predicate is None or self.value is None:
                raise ValueError(
                    f"{self.claim_kind.value} requires subject, predicate, and value."
                )
            if not self.cited_fact_ids:
                raise ValueError(
                    f"{self.claim_kind.value} requires at least one cited_fact_id."
                )
        elif self.claim_kind is ClaimKind.UNRESOLVED_CONFLICT_NOTICE:
            if not self.cited_conflict_ids:
                raise ValueError(
                    "unresolved_conflict_notice requires at least one cited_conflict_id."
                )
        elif self.claim_kind is ClaimKind.INSUFFICIENT_EVIDENCE_NOTICE:
            if self.cited_fact_ids or self.cited_conflict_ids:
                raise ValueError(
                    "insufficient_evidence_notice cannot cite supporting fact or conflict IDs."
                )
            if self.value is not None:
                raise ValueError(
                    "insufficient_evidence_notice cannot assert a factual value."
                )

        return self


class ProposedAnswerPayload(BaseModel):
    """Structured JSON proposal produced by Gemini without raw final-answer prose."""

    model_config = ConfigDict(frozen=True)

    claims: tuple[ProposedClaim, ...] = ()
    insufficient_subquery_indices: tuple[int, ...] = ()

    @field_validator("insufficient_subquery_indices", mode="before")
    @classmethod
    def _reject_bool_insufficient_indices(cls, value: Any) -> Any:
        return _reject_bool_sequence(
            value, field_name="insufficient_subquery_indices"
        )

    @model_validator(mode="after")
    def validate_indices(self) -> Self:
        """Ensure insufficient_subquery_indices are non-negative and unique."""
        if any(idx < 0 for idx in self.insufficient_subquery_indices):
            raise ValueError("insufficient_subquery_indices must be non-negative.")
        if len(set(self.insufficient_subquery_indices)) != len(
            self.insufficient_subquery_indices
        ):
            raise ValueError(
                "insufficient_subquery_indices must not contain duplicate indices."
            )
        return self


class PartialTemporalCoverageNote(BaseModel):
    """Diagnostic documenting when Stage 6 retrieval narrowed or could not verify a requested span."""

    model_config = ConfigDict(frozen=True)

    sub_question_index: int = Field(ge=0)
    requested_expression: NonEmptyText
    requested_envelope: TemporalEnvelope | None = None
    constrained_expression: NonEmptyText | None = None
    constrained_envelope: TemporalEnvelope | None = None
    uncovered_description: NonEmptyText
    message: NonEmptyText

    @field_validator("sub_question_index", mode="before")
    @classmethod
    def _reject_bool_index(cls, value: Any) -> Any:
        return _reject_bool_for_int(value, field_name="sub_question_index")

    @model_validator(mode="after")
    def validate_envelopes(self) -> Self:
        """Ensure requested_envelope bounds are bounded and constrained_envelope does not fully cover it."""
        if self.requested_envelope is None:
            return self
        if (
            self.requested_envelope.start_earliest is None
            or self.requested_envelope.end_latest is None
        ):
            raise ValueError(
                "requested_envelope requires bounded start_earliest and end_latest."
            )
        if self.constrained_envelope is not None:
            con = self.constrained_envelope
            req = self.requested_envelope
            start_covered = (
                con.start_earliest is not None
                and con.start_earliest <= req.start_earliest
            )
            end_covered = con.is_open_ended or (
                con.end_latest is not None and con.end_latest >= req.end_latest
            )
            if start_covered and end_covered:
                raise ValueError(
                    "constrained_envelope already covers requested_envelope; no temporal coverage gap exists."
                )
        return self


class PromptBundle(BaseModel):
    """Deterministic prompt artifact separating system instructions from untrusted JSON evidence."""

    model_config = ConfigDict(frozen=True)

    system_instruction: NonEmptyText
    user_payload_json: NonEmptyText
    eligible_subquery_indices: tuple[int, ...] = ()
    partial_temporal_gaps: tuple[PartialTemporalCoverageNote, ...] = ()

    @field_validator("eligible_subquery_indices", mode="before")
    @classmethod
    def _reject_bool_eligible_indices(cls, value: Any) -> Any:
        return _reject_bool_sequence(
            value, field_name="eligible_subquery_indices"
        )

    @model_validator(mode="after")
    def validate_prompt_bundle(self) -> Self:
        """Enforce unique non-negative eligible indices and unique gap indices."""
        if any(idx < 0 for idx in self.eligible_subquery_indices):
            raise ValueError("eligible_subquery_indices must be non-negative.")
        if len(set(self.eligible_subquery_indices)) != len(
            self.eligible_subquery_indices
        ):
            raise ValueError(
                "eligible_subquery_indices must not contain duplicate indices."
            )
        gap_indices = [gap.sub_question_index for gap in self.partial_temporal_gaps]
        if len(set(gap_indices)) != len(gap_indices):
            raise ValueError(
                "partial_temporal_gaps must not contain duplicate sub_question_index entries."
            )
        return self


class AnswerGenerationRequest(BaseModel):
    """Immutable request passed to AnswerGeneratorProtocol implementations."""

    model_config = ConfigDict(frozen=True)

    plan: QuestionPlan
    evidence_bundle: EvidenceBundle
    prompt: PromptBundle

    @model_validator(mode="after")
    def validate_request_alignment(self) -> Self:
        """Verify prompt indices and evidence bundle satisfy eligibility rules."""
        if self.evidence_bundle.plan != self.plan:
            raise ValueError("evidence_bundle.plan must match AnswerGenerationRequest.plan.")
        role_by_id = {
            entry.fact_id: entry.role
            for entry in (
                *self.evidence_bundle.confirmed_current_facts,
                *self.evidence_bundle.historical_facts,
                *self.evidence_bundle.uncertain_facts,
                *self.evidence_bundle.tentative_facts,
                *self.evidence_bundle.future_facts,
                *self.evidence_bundle.conflicting_facts,
            )
        }
        eligible_roles = {EvidenceRole.CONFIRMED_CURRENT, EvidenceRole.HISTORICAL}
        subquery_count = len(self.plan.sub_queries)
        for idx in self.prompt.eligible_subquery_indices:
            if idx >= subquery_count:
                raise ValueError(
                    f"eligible_subquery_index {idx} exceeds subquery count {subquery_count}."
                )
            if self.plan.sub_queries[idx].is_ambiguous_follow_up:
                raise ValueError(
                    f"Ambiguous follow-up subquery {idx} cannot be LLM-eligible."
                )
            sub_ev = self.evidence_bundle.subquery_evidence[idx]
            if not any(
                role_by_id.get(fid) in eligible_roles for fid in sub_ev.fact_ids
            ):
                raise ValueError(
                    f"eligible_subquery_index {idx} is not evidence-eligible: requires CONFIRMED_CURRENT or HISTORICAL evidence."
                )
        for gap in self.prompt.partial_temporal_gaps:
            if gap.sub_question_index >= subquery_count:
                raise ValueError(
                    f"partial_temporal_gaps index {gap.sub_question_index} exceeds subquery count {subquery_count}."
                )
        return self


class ProviderResponseMetadata(BaseModel):
    """Sanitized provider execution telemetry without secrets or raw prose."""

    model_config = ConfigDict(frozen=True)

    provider_name: NonEmptyTerm
    model_name: NonEmptyTerm | None = None
    used_fallback: bool = False
    error_code: NonEmptyTerm | None = None
    finish_reason: NonEmptyTerm | None = None


class AnswerCitation(BaseModel):
    """Authoritative citation linking a validated answer to persisted fact provenance."""

    model_config = ConfigDict(frozen=True)

    fact_id: UUID
    memory_id: UUID
    memory_source: MemorySource
    memory_created_at: AwareDatetime
    role: EvidenceRole
    canonical_predicate: NonEmptyTerm
    value: NonEmptyTerm
    temporal_label: NonEmptyText

    @field_validator("memory_created_at", mode="after")
    @classmethod
    def _normalize_created_at_utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_citation_not_retracted(self) -> Self:
        """Retracted audit facts must never appear as supporting answer citations."""
        if self.role is EvidenceRole.RETRACTED_AUDIT:
            raise ValueError(
                f"RETRACTED_AUDIT fact {self.fact_id} cannot be used as an AnswerCitation."
            )
        return self


_VALIDATED_ROLE_RULES: dict[
    EvidenceRole, tuple[ClaimKind, frozenset[ClaimTemporalStatus]]
] = {
    EvidenceRole.CONFIRMED_CURRENT: (
        ClaimKind.FACT_ASSERTION,
        frozenset({ClaimTemporalStatus.CURRENT}),
    ),
    EvidenceRole.HISTORICAL: (
        ClaimKind.FACT_ASSERTION,
        frozenset({ClaimTemporalStatus.HISTORICAL}),
    ),
    EvidenceRole.FUTURE: (
        ClaimKind.FACT_ASSERTION,
        frozenset({ClaimTemporalStatus.FUTURE}),
    ),
    EvidenceRole.TENTATIVE: (
        ClaimKind.TENTATIVE_ASSERTION,
        frozenset({ClaimTemporalStatus.TENTATIVE}),
    ),
    EvidenceRole.POSSIBLE_OR_UNCERTAIN: (
        ClaimKind.TENTATIVE_ASSERTION,
        frozenset({ClaimTemporalStatus.UNCERTAIN_TIME}),
    ),
    EvidenceRole.CONFLICTING_UNRESOLVED: (
        ClaimKind.UNRESOLVED_CONFLICT_NOTICE,
        frozenset({ClaimTemporalStatus.NOT_APPLICABLE}),
    ),
}


class ValidatedClaim(BaseModel):
    """Independently verified atomic claim ready for deterministic rendering."""

    model_config = ConfigDict(frozen=True)

    sub_question_index: int = Field(ge=0)
    claim_kind: ClaimKind
    subject: NonEmptyTerm
    canonical_predicate: NonEmptyTerm
    value: NonEmptyTerm
    temporal_status: ClaimTemporalStatus
    temporal_label: NonEmptyText
    role: EvidenceRole
    classification: FactTemporalClassification
    cited_fact_ids: tuple[UUID, ...] = ()
    cited_conflict_ids: tuple[UUID, ...] = ()
    citations: tuple[AnswerCitation, ...] = ()

    @field_validator("sub_question_index", mode="before")
    @classmethod
    def _reject_bool_sub_question_index(cls, value: Any) -> Any:
        return _reject_bool_for_int(value, field_name="sub_question_index")

    @model_validator(mode="after")
    def validate_verified_invariants(self) -> Self:
        """Ensure validated claims obey strict role, claim_kind, temporal_status, and citation rules."""
        if self.role is EvidenceRole.RETRACTED_AUDIT:
            raise ValueError("ValidatedClaim cannot use RETRACTED_AUDIT evidence.")
        expected_role = CLASSIFICATION_TO_EVIDENCE_ROLE[self.classification]
        if self.role is not expected_role:
            raise ValueError(
                f"ValidatedClaim role {self.role.value!r} does not match classification {self.classification.value!r}."
            )

        required_kind, allowed_temporal = _VALIDATED_ROLE_RULES[self.role]
        if self.claim_kind is not required_kind:
            raise ValueError(
                f"EvidenceRole {self.role.value!r} requires claim_kind {required_kind.value!r}, "
                f"not {self.claim_kind.value!r}."
            )
        if self.temporal_status not in allowed_temporal:
            raise ValueError(
                f"EvidenceRole {self.role.value!r} cannot hold temporal_status {self.temporal_status.value!r}."
            )

        if len(set(self.cited_fact_ids)) != len(self.cited_fact_ids):
            raise ValueError("cited_fact_ids must not contain duplicate UUIDs.")
        if len(set(self.cited_conflict_ids)) != len(self.cited_conflict_ids):
            raise ValueError("cited_conflict_ids must not contain duplicate UUIDs.")
        citation_ids = [c.fact_id for c in self.citations]
        if len(set(citation_ids)) != len(citation_ids):
            raise ValueError("citations must not contain duplicate fact_ids.")

        for cit in self.citations:
            if cit.role is not self.role:
                raise ValueError(
                    f"AnswerCitation {cit.fact_id} role {cit.role.value!r} does not match claim role {self.role.value!r}."
                )

        if self.claim_kind in {ClaimKind.FACT_ASSERTION, ClaimKind.TENTATIVE_ASSERTION}:
            if not self.cited_fact_ids or not self.citations:
                raise ValueError(
                    f"Validated {self.claim_kind.value} requires cited_fact_ids and citations."
                )
            if set(citation_ids) != set(self.cited_fact_ids):
                raise ValueError(
                    "citations fact_ids must match cited_fact_ids exactly."
                )
            if self.cited_conflict_ids:
                raise ValueError(
                    f"Validated {self.claim_kind.value} cannot carry cited_conflict_ids."
                )
        elif self.claim_kind is ClaimKind.UNRESOLVED_CONFLICT_NOTICE:
            if not self.cited_conflict_ids:
                raise ValueError(
                    "Validated unresolved_conflict_notice requires cited_conflict_ids."
                )
        return self


class RejectedClaim(BaseModel):
    """Diagnostic trace for a proposed claim rejected by GroundingValidator."""

    model_config = ConfigDict(frozen=True)

    proposed_claim: ProposedClaim
    reason: RejectionReason
    detail: NonEmptyText


class ValidationReport(BaseModel):
    """Immutable outcome of GroundingValidator across all ProposedClaims."""

    model_config = ConfigDict(frozen=True)

    validated_claims: tuple[ValidatedClaim, ...] = ()
    rejected_claims: tuple[RejectedClaim, ...] = ()
    all_eligible_claims_rejected: bool = False

    @model_validator(mode="after")
    def validate_rejection_flag(self) -> Self:
        """Ensure all_eligible_claims_rejected is True only when >=1 claim rejected and 0 validated."""
        if self.all_eligible_claims_rejected and (
            self.validated_claims or not self.rejected_claims
        ):
            raise ValueError(
                "all_eligible_claims_rejected requires zero validated_claims and at least one rejected_claim."
            )
        return self


class SubQueryAnswer(BaseModel):
    """Grounded answer section and provenance isolated for a single SubQuerySpec."""

    model_config = ConfigDict(frozen=True)

    sub_question_index: int = Field(ge=0)
    sub_question: NonEmptyText
    support_level: SupportLevel
    summary_text: NonEmptyText
    validated_claims: tuple[ValidatedClaim, ...] = ()
    rejected_claims: tuple[RejectedClaim, ...] = ()
    open_conflicts: tuple[EvidenceConflictEntry, ...] = ()
    citations: tuple[AnswerCitation, ...] = ()
    warnings: tuple[NonEmptyText, ...] = ()
    partial_temporal_gap: PartialTemporalCoverageNote | None = None

    @field_validator("sub_question_index", mode="before")
    @classmethod
    def _reject_bool_sub_question_index(cls, value: Any) -> Any:
        return _reject_bool_for_int(value, field_name="sub_question_index")

    @model_validator(mode="after")
    def validate_subquery_answer(self) -> Self:
        """Enforce index alignment, conflict uniqueness, and non-retracted citations."""
        for claim in self.validated_claims:
            if claim.sub_question_index != self.sub_question_index:
                raise ValueError(
                    "ValidatedClaim.sub_question_index must match SubQueryAnswer.sub_question_index."
                )
        for rej in self.rejected_claims:
            if (
                rej.reason is not RejectionReason.INVALID_SUBQUERY_INDEX
                and rej.proposed_claim.sub_question_index != self.sub_question_index
            ):
                raise ValueError(
                    "RejectedClaim.proposed_claim.sub_question_index must match SubQueryAnswer.sub_question_index."
                )
        open_ids = [c.conflict_id for c in self.open_conflicts]
        if len(set(open_ids)) != len(open_ids):
            raise ValueError("open_conflicts must not contain duplicate conflict_ids.")
        for conflict in self.open_conflicts:
            if conflict.status is not ConflictStatus.OPEN:
                raise ValueError("SubQueryAnswer.open_conflicts must hold OPEN conflicts only.")
        cit_ids = [c.fact_id for c in self.citations]
        if len(set(cit_ids)) != len(cit_ids):
            raise ValueError("citations must not contain duplicate fact_ids.")
        if (
            self.partial_temporal_gap is not None
            and self.partial_temporal_gap.sub_question_index != self.sub_question_index
        ):
            raise ValueError(
                "partial_temporal_gap.sub_question_index must match SubQueryAnswer.sub_question_index."
            )
        return self


class GroundedAnswer(BaseModel):
    """Immutable, provenance-grounded Stage 7.2 answer built deterministically."""

    model_config = ConfigDict(frozen=True)

    question: NonEmptyText
    as_of: AwareDatetime = Field(default_factory=_utc_now)
    status: GroundedAnswerStatus
    overall_support_level: SupportLevel
    answer_text: NonEmptyText
    plan: QuestionPlan
    evidence_bundle: EvidenceBundle
    subquery_answers: tuple[SubQueryAnswer, ...] = Field(
        min_length=1, max_length=MAX_SUB_QUERIES
    )
    citations: tuple[AnswerCitation, ...] = ()
    rejected_claims: tuple[RejectedClaim, ...] = ()
    warnings: tuple[NonEmptyText, ...] = ()
    llm_calls_made: int = Field(default=0, ge=0, le=1)
    provider_metadata: ProviderResponseMetadata | None = None

    @field_validator("llm_calls_made", mode="before")
    @classmethod
    def _reject_bool_llm_calls(cls, value: Any) -> Any:
        return _reject_bool_for_int(value, field_name="llm_calls_made")

    @field_validator("as_of", mode="after")
    @classmethod
    def _normalize_as_of_utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_grounded_answer(self) -> Self:
        """Enforce plan alignment, deterministic support aggregation, and status invariants."""
        if self.evidence_bundle.plan != self.plan:
            raise ValueError("evidence_bundle.plan must match GroundedAnswer.plan.")
        if self.as_of != self.plan.as_of:
            raise ValueError("GroundedAnswer.as_of must match QuestionPlan.as_of.")
        if len(self.subquery_answers) != len(self.plan.sub_queries):
            raise ValueError(
                "subquery_answers count must match plan.sub_queries count."
            )

        valid_fact_ids = self.evidence_bundle.non_retracted_fact_ids
        retracted_fact_ids = self.evidence_bundle.retracted_fact_ids
        open_conflict_ids = self.evidence_bundle.open_conflict_ids

        subquery_citation_ids: set[UUID] = set()
        for idx, (spec, sq_ans) in enumerate(
            zip(self.plan.sub_queries, self.subquery_answers, strict=True)
        ):
            if sq_ans.sub_question_index != idx:
                raise ValueError(
                    f"subquery_answers[{idx}].sub_question_index must be {idx}."
                )
            if sq_ans.sub_question != spec.sub_question:
                raise ValueError(
                    f"subquery_answers[{idx}].sub_question does not match plan.sub_queries[{idx}].sub_question."
                )

            sub_ev = self.evidence_bundle.subquery_evidence[idx]
            sub_fact_set = set(sub_ev.fact_ids)
            sub_open_conflict_set = set(sub_ev.open_conflict_ids)

            for cit in sq_ans.citations:
                if (
                    cit.fact_id in retracted_fact_ids
                    or cit.role is EvidenceRole.RETRACTED_AUDIT
                ):
                    raise ValueError(
                        f"subquery_answers[{idx}].citations references RETRACTED fact {cit.fact_id}."
                    )
                if cit.fact_id not in valid_fact_ids:
                    raise ValueError(
                        f"subquery_answers[{idx}].citations references dangling fact_id {cit.fact_id}."
                    )
                if cit.fact_id not in sub_fact_set:
                    raise ValueError(
                        f"subquery_answers[{idx}].citations references cross-subquery fact_id {cit.fact_id}."
                    )
                subquery_citation_ids.add(cit.fact_id)

            for claim in sq_ans.validated_claims:
                for fid in claim.cited_fact_ids:
                    if fid in retracted_fact_ids:
                        raise ValueError(
                            f"subquery_answers[{idx}] validated claim cites RETRACTED fact {fid}."
                        )
                    if fid not in valid_fact_ids or fid not in sub_fact_set:
                        raise ValueError(
                            f"subquery_answers[{idx}] validated claim cites invalid/cross-subquery fact {fid}."
                        )
                for cid in claim.cited_conflict_ids:
                    if cid not in open_conflict_ids or cid not in sub_open_conflict_set:
                        raise ValueError(
                            f"subquery_answers[{idx}] validated claim cites invalid/cross-subquery conflict {cid}."
                        )

            for conflict in sq_ans.open_conflicts:
                if (
                    conflict.conflict_id not in open_conflict_ids
                    or conflict.conflict_id not in sub_open_conflict_set
                ):
                    raise ValueError(
                        f"subquery_answers[{idx}].open_conflicts references invalid conflict {conflict.conflict_id}."
                    )

        expected_support = compute_bundle_support_level(
            tuple(sq.support_level for sq in self.subquery_answers)
        )
        if self.overall_support_level is not expected_support:
            raise ValueError(
                f"overall_support_level {self.overall_support_level.value!r} does not match "
                f"aggregated subquery support level {expected_support.value!r}."
            )

        cit_ids = [c.fact_id for c in self.citations]
        if len(set(cit_ids)) != len(cit_ids):
            raise ValueError("GroundedAnswer.citations must not contain duplicate fact_ids.")
        for cit in self.citations:
            if (
                cit.fact_id in retracted_fact_ids
                or cit.role is EvidenceRole.RETRACTED_AUDIT
            ):
                raise ValueError(
                    f"GroundedAnswer.citations references RETRACTED fact {cit.fact_id}."
                )
            if cit.fact_id not in valid_fact_ids:
                raise ValueError(
                    f"GroundedAnswer.citations references dangling fact_id {cit.fact_id}."
                )
        if set(cit_ids) != subquery_citation_ids:
            raise ValueError(
                "GroundedAnswer.citations fact_ids must match the union of subquery_answers[*].citations."
            )

        if self.status is GroundedAnswerStatus.COMPLETED_DETERMINISTIC:
            if self.llm_calls_made != 0:
                raise ValueError(
                    "COMPLETED_DETERMINISTIC status requires llm_calls_made == 0."
                )
        elif self.status is GroundedAnswerStatus.COMPLETED:
            if self.llm_calls_made != 1:
                raise ValueError("COMPLETED status requires llm_calls_made == 1.")
            if self.provider_metadata is not None and self.provider_metadata.used_fallback:
                raise ValueError(
                    "COMPLETED status cannot have provider_metadata.used_fallback=True."
                )
        elif self.status is GroundedAnswerStatus.DEGRADED_PROVIDER_FALLBACK:
            if self.llm_calls_made != 1:
                raise ValueError(
                    "DEGRADED_PROVIDER_FALLBACK status requires llm_calls_made == 1."
                )
        elif self.status is GroundedAnswerStatus.ALL_ELIGIBLE_CLAIMS_REJECTED:
            total_validated = sum(len(sq.validated_claims) for sq in self.subquery_answers)
            if self.llm_calls_made != 1 or total_validated != 0 or not self.rejected_claims:
                raise ValueError(
                    "ALL_ELIGIBLE_CLAIMS_REJECTED requires llm_calls_made == 1, zero validated claims, and >=1 rejected claim."
                )

        return self
