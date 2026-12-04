"""Stage 7.3.2 deterministic automated evaluation metrics engine."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
import hashlib
from typing import TYPE_CHECKING, Annotated, Any, Self
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from app.models.conflict import ConflictStatus
from app.models.memory import FactStatus, NonEmptyTerm, NonEmptyText

if TYPE_CHECKING:
    from app.evaluation.models import (
        BenchmarkCase,
        BenchmarkCategory,
        FactClassificationExpectation,
    )
    from app.intelligence.models import (
        GroundedAnswer,
        PromptBundle,
        ProposedAnswerPayload,
    )

_BENCHMARK_CATEGORY_ORDER: tuple[str, ...] = (
    "current_factual",
    "historical_factual",
    "temporal_interval_range",
    "multi_part",
    "comparative",
    "follow_up_resolved",
    "follow_up_ambiguous",
    "contradictory_memories",
    "unresolved_conflicts",
    "superseded_facts",
    "retracted_facts",
    "tentative_and_uncertain",
    "future_dated",
    "unsupported",
    "partial_temporal_coverage",
    "adversarial_injection",
    "mixed_supported_unsupported",
)
_BENCHMARK_CATEGORY_VALUES: frozenset[str] = frozenset(_BENCHMARK_CATEGORY_ORDER)

_SUPPORT_LEVEL_VALUES: frozenset[str] = frozenset(
    {"supported", "partially_supported", "unresolved_conflict", "unsupported"}
)
_GROUNDED_ANSWER_STATUS_VALUES: frozenset[str] = frozenset(
    {
        "completed",
        "completed_deterministic",
        "degraded_provider_fallback",
        "all_eligible_claims_rejected",
    }
)
_QUESTION_KIND_VALUES: frozenset[str] = frozenset(
    {"single", "historical", "comparative", "multi_part", "follow_up"}
)
_EVIDENCE_ROLE_VALUES: frozenset[str] = frozenset(
    {
        "confirmed_current",
        "historical",
        "possible_or_uncertain",
        "tentative",
        "future",
        "conflicting_unresolved",
        "retracted_audit",
    }
)
_FACT_CLASSIFICATION_VALUES: frozenset[str] = frozenset(
    {
        "current_active",
        "current_possible",
        "historical",
        "future",
        "conflicting_unresolved",
        "retracted",
        "tentative",
        "unknown_time",
    }
)
_CLAIM_KIND_VALUES: frozenset[str] = frozenset(
    {
        "fact_assertion",
        "tentative_assertion",
        "unresolved_conflict_notice",
        "insufficient_evidence_notice",
    }
)
_CLAIM_TEMPORAL_STATUS_VALUES: frozenset[str] = frozenset(
    {"current", "historical", "uncertain_time", "tentative", "future", "not_applicable"}
)
_REJECTION_REASON_VALUES: frozenset[str] = frozenset(
    {
        "invalid_subquery_index",
        "ambiguous_follow_up_unresolved",
        "missing_citation",
        "unknown_evidence_id",
        "cross_subquery_citation",
        "retracted_evidence_cited",
        "conflicting_fact_asserted",
        "temporal_role_mismatch",
        "tentative_as_confirmed",
        "unsupported_subject_or_predicate",
        "unsupported_value",
        "unsupported_temporal_detail",
        "ungrounded_extra_details",
        "partial_range_overclaim",
    }
)

_TENTATIVE_OR_UNCERTAIN_ROLES: frozenset[str] = frozenset(
    {"tentative", "possible_or_uncertain"}
)
_TENTATIVE_OR_UNCERTAIN_CLASSIFICATIONS: frozenset[str] = frozenset(
    {"tentative", "current_possible", "unknown_time"}
)


def _reject_bool_int(value: Any, *, field_name: str) -> Any:
    if type(value) is bool:
        raise ValueError(f"{field_name} must be an int, not bool.")
    return value


def _reject_strict_bool(value: Any, *, field_name: str) -> Any:
    if type(value) is not bool:
        raise ValueError(f"{field_name} must be a bool.")
    return value


def _reject_bool_sequence(values: Any, *, field_name: str) -> Any:
    if isinstance(values, (list, tuple)):
        for item in values:
            if type(item) is bool:
                raise ValueError(f"{field_name} entries must be int, not bool.")
    return values


def _make_value_validator(allowed: frozenset[str], label: str) -> Any:
    def _validate(value: Any) -> Any:
        if not isinstance(value, str):
            raise ValueError(f"{label} must be a valid string/StrEnum value.")
        if str(value) not in allowed:
            raise ValueError(
                f"Invalid {label} {value!r}; expected one of {sorted(allowed)}."
            )
        return value

    return _validate


BenchmarkCategoryValue = Annotated[
    Any, AfterValidator(_make_value_validator(_BENCHMARK_CATEGORY_VALUES, "category"))
]
SupportLevelValue = Annotated[
    Any, AfterValidator(_make_value_validator(_SUPPORT_LEVEL_VALUES, "support_level"))
]
GroundedStatusValue = Annotated[
    Any,
    AfterValidator(
        _make_value_validator(_GROUNDED_ANSWER_STATUS_VALUES, "grounded_answer_status")
    ),
]
QuestionKindValue = Annotated[
    Any, AfterValidator(_make_value_validator(_QUESTION_KIND_VALUES, "question_kind"))
]
EvidenceRoleValue = Annotated[
    Any, AfterValidator(_make_value_validator(_EVIDENCE_ROLE_VALUES, "evidence_role"))
]
FactClassificationValue = Annotated[
    Any,
    AfterValidator(
        _make_value_validator(_FACT_CLASSIFICATION_VALUES, "fact_classification")
    ),
]
ClaimKindValue = Annotated[
    Any, AfterValidator(_make_value_validator(_CLAIM_KIND_VALUES, "claim_kind"))
]
ClaimTemporalStatusValue = Annotated[
    Any,
    AfterValidator(
        _make_value_validator(_CLAIM_TEMPORAL_STATUS_VALUES, "claim_temporal_status")
    ),
]
RejectionReasonValue = Annotated[
    Any, AfterValidator(_make_value_validator(_REJECTION_REASON_VALUES, "rejection_reason"))
]


class MetricGroup(StrEnum):
    """Seven independent evaluation dimensions measured by Stage 7.3.2."""

    ANSWER_CORRECTNESS = "answer_correctness"
    CITATION_QUALITY = "citation_quality"
    GROUNDING_AND_HALLUCINATION = "grounding_and_hallucination"
    TEMPORAL_ACCURACY = "temporal_accuracy"
    CONFLICT_HANDLING = "conflict_handling"
    CONVERSATION_AND_FOLLOW_UP = "conversation_and_follow_up"
    OPERATIONAL_RELIABILITY = "operational_reliability"


class PipelineFailureStage(StrEnum):
    """Normalized stage where an observed execution failure occurred."""

    PLANNING = "planning"
    RETRIEVAL = "retrieval"
    EVIDENCE_PREPARATION = "evidence_preparation"
    PROMPTING = "prompting"
    PROVIDER = "provider"
    VALIDATION = "validation"
    ANSWER_CONSTRUCTION = "answer_construction"
    UNKNOWN = "unknown"


class MetricAvailability(StrEnum):
    """Explicit availability state distinguishing valid measurements from 0-denominator."""

    AVAILABLE = "available"
    UNDEFINED_ZERO_DENOMINATOR = "undefined_zero_denominator"


class NormalizedClassificationEntry(BaseModel):
    """Normalized (fact_id, temporal classification) pair decoupling metrics from Stage 6/7.3.1."""

    model_config = ConfigDict(frozen=True)

    fact_id: UUID
    classification: FactClassificationValue


class NormalizedFactObservation(BaseModel):
    """Sanitized retrieved fact metadata within a subquery (no raw memory prose)."""

    model_config = ConfigDict(frozen=True)

    fact_id: UUID
    sub_question_index: int = Field(ge=0)
    role: EvidenceRoleValue
    classification: FactClassificationValue
    fact_status: FactStatus
    is_resolved_loser: bool = False
    is_contradiction_participant: bool = False

    @field_validator("sub_question_index", mode="before")
    @classmethod
    def _reject_bool_index(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="sub_question_index")


class NormalizedClaimObservation(BaseModel):
    """Structured trace for one proposed or validated claim without free-form prose."""

    model_config = ConfigDict(frozen=True)

    sub_question_index: int = Field(ge=0)
    claim_kind: ClaimKindValue
    temporal_status: ClaimTemporalStatusValue
    accepted: bool
    rejection_reason: RejectionReasonValue | None = None
    cited_fact_ids: tuple[UUID, ...] = ()
    cited_conflict_ids: tuple[UUID, ...] = ()
    cited_evidence_roles: tuple[EvidenceRoleValue, ...] = ()
    cited_classifications: tuple[FactClassificationValue, ...] = ()
    has_valid_provenance: bool | None = None
    compatible_role_and_temporal: bool | None = None
    is_tentative_promotion: bool = False
    cites_retracted_evidence: bool = False
    asserts_complete_temporal_coverage: bool = False

    @field_validator("sub_question_index", mode="before")
    @classmethod
    def _reject_bool_index(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="sub_question_index")

    @field_validator(
        "accepted",
        "is_tentative_promotion",
        "cites_retracted_evidence",
        "asserts_complete_temporal_coverage",
        mode="before",
    )
    @classmethod
    def _reject_non_bools(cls, value: Any, info: Any) -> Any:
        return _reject_strict_bool(value, field_name=info.field_name)


class NormalizedCitationObservation(BaseModel):
    """Normalized emitted citation tracking originating subquery membership."""

    model_config = ConfigDict(frozen=True)

    fact_id: UUID
    sub_question_index: int = Field(ge=0)
    role: EvidenceRoleValue
    originating_subquery_indices: tuple[int, ...] = ()
    provenance_valid: bool | None = None

    @field_validator("sub_question_index", mode="before")
    @classmethod
    def _reject_bool_index(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="sub_question_index")

    @field_validator("originating_subquery_indices", mode="before")
    @classmethod
    def _reject_bool_orig_indices(cls, value: Any) -> Any:
        return _reject_bool_sequence(
            value, field_name="originating_subquery_indices"
        )


class NormalizedConflictObservation(BaseModel):
    """Normalized conflict metadata within one subquery without raw memory text."""

    model_config = ConfigDict(frozen=True)

    conflict_id: UUID
    sub_question_index: int = Field(ge=0)
    status: ConflictStatus
    participant_fact_ids: tuple[UUID, ...] = ()
    involves_retracted_participant: bool = False
    surfaced_in_answer: bool = False
    winner_improperly_selected: bool = False
    cited_participant_fact_ids: tuple[UUID, ...] = ()

    @field_validator("sub_question_index", mode="before")
    @classmethod
    def _reject_bool_index(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="sub_question_index")


class NormalizedSubQueryObservation(BaseModel):
    """Normalized per-subquery execution outcomes without raw user memory prose."""

    model_config = ConfigDict(frozen=True)

    sub_question_index: int = Field(ge=0)
    actual_support_level: SupportLevelValue
    retrieved_fact_ids: frozenset[UUID] = frozenset()
    fact_observations: tuple[NormalizedFactObservation, ...] = ()
    actual_classifications: tuple[NormalizedClassificationEntry, ...] = ()
    citations: tuple[NormalizedCitationObservation, ...] = ()
    raw_citation_fact_ids: tuple[UUID, ...] = ()
    duplicate_citation_count: int = Field(default=0, ge=0)
    claims: tuple[NormalizedClaimObservation, ...] = ()
    conflicts: tuple[NormalizedConflictObservation, ...] = ()
    actual_open_conflict_ids: frozenset[UUID] = frozenset()
    actual_partial_temporal_gap: bool = False
    temporal_caveat_preserved: bool | None = None
    claims_complete_coverage_incorrectly: bool = False
    is_follow_up_resolved: bool = False
    is_ambiguous_follow_up: bool = False
    inherited_subject_correct: bool | None = None
    inherited_predicate_correct: bool | None = None
    inherited_temporal_correct: bool | None = None
    renders_tentative_as_confirmed: bool = False
    renders_future_as_current: bool = False
    required_terms_present: bool | None = None
    forbidden_substrings_found: tuple[NonEmptyText, ...] = ()

    @field_validator("actual_classifications", mode="before")
    @classmethod
    def _coerce_classification_entries(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            normalized = []
            for item in value:
                if isinstance(item, (NormalizedClassificationEntry, dict)):
                    normalized.append(item)
                elif hasattr(item, "fact_id") and hasattr(item, "classification"):
                    normalized.append(
                        {
                            "fact_id": item.fact_id,
                            "classification": item.classification,
                        }
                    )
                else:
                    normalized.append(item)
            return tuple(normalized)
        return value

    @field_validator("sub_question_index", "duplicate_citation_count", mode="before")
    @classmethod
    def _reject_bool_ints(cls, value: Any, info: Any) -> Any:
        return _reject_bool_int(value, field_name=info.field_name)

    @model_validator(mode="after")
    def _validate_duplicate_bounds(self) -> Self:
        if self.raw_citation_fact_ids and self.duplicate_citation_count > len(
            self.raw_citation_fact_ids
        ):
            raise ValueError(
                "duplicate_citation_count cannot exceed len(raw_citation_fact_ids)."
            )
        return self

    @property
    def deduplicated_citation_ids(self) -> frozenset[UUID]:
        """Return deduplicated cited fact UUIDs emitted for this subquery."""
        return frozenset(cit.fact_id for cit in self.citations)


class ValidatedClaimSignature(BaseModel):
    """Deterministic semantic projection of a ValidatedClaim excluding volatile IDs."""

    model_config = ConfigDict(frozen=True)

    claim_kind: ClaimKindValue
    subject: NonEmptyTerm
    canonical_predicate: NonEmptyTerm
    value: NonEmptyTerm
    temporal_status: ClaimTemporalStatusValue
    temporal_label: NonEmptyText
    cited_fact_ids: tuple[UUID, ...] = ()
    cited_conflict_ids: tuple[UUID, ...] = ()


class SubQueryDeterminismSignature(BaseModel):
    """Volatile-free semantic projection of one SubQueryAnswer."""

    model_config = ConfigDict(frozen=True)

    sub_question_index: int = Field(ge=0)
    support_level: SupportLevelValue
    citation_fact_ids: tuple[UUID, ...] = ()
    open_conflict_ids: tuple[UUID, ...] = ()
    partial_temporal_gap: bool = False
    temporal_caveat_preserved: bool | None = None
    validated_claims: tuple[ValidatedClaimSignature, ...] = ()
    rejected_reasons: tuple[RejectionReasonValue, ...] = ()


class DeterminismSignature(BaseModel):
    """Canonical execution signature excluding timestamps, latencies, and random run IDs."""

    model_config = ConfigDict(frozen=True)

    case_id: NonEmptyTerm
    execution_succeeded: bool
    failure_stage: PipelineFailureStage | None = None
    raised_error_code: NonEmptyTerm | None = None
    status: GroundedStatusValue | None = None
    overall_support_level: SupportLevelValue | None = None
    llm_calls_made: int = Field(default=0, ge=0, le=1)
    used_fallback: bool = False
    fallback_error_code: NonEmptyTerm | None = None
    citation_fact_ids: tuple[UUID, ...] = ()
    rejected_reasons: tuple[RejectionReasonValue, ...] = ()
    subqueries: tuple[SubQueryDeterminismSignature, ...] = ()

    @field_validator("llm_calls_made", mode="before")
    @classmethod
    def _reject_bool_calls(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="llm_calls_made")


def _validate_case_like(value: Any) -> Any:
    """Validate structural BenchmarkCase attributes without eagerly importing models."""
    if isinstance(value, dict):
        from app.evaluation.models import BenchmarkCase

        return BenchmarkCase.model_validate(value)
    required_attrs = ("case_id", "category", "expected", "fixture", "is_adversarial", "context")
    for attr in required_attrs:
        if not hasattr(value, attr):
            raise ValueError(f"case object missing required attribute {attr!r}.")
    if str(value.category) not in _BENCHMARK_CATEGORY_VALUES:
        raise ValueError(f"Invalid BenchmarkCategory on case: {value.category!r}.")
    return value


class NormalizedCaseExecution(BaseModel):
    """Normalized evaluation input for one benchmark case without raw memory text."""

    model_config = ConfigDict(frozen=True)

    case: Any
    execution_succeeded: bool
    failure_stage: PipelineFailureStage | None = None
    raised_error_code: NonEmptyTerm | None = None
    actual_status: GroundedStatusValue | None = None
    actual_overall_support_level: SupportLevelValue | None = None
    actual_question_kind: QuestionKindValue | None = None
    actual_subqueries: tuple[NormalizedSubQueryObservation, ...] = ()
    actual_citation_fact_ids: frozenset[UUID] = frozenset()
    raw_citation_fact_ids: tuple[UUID, ...] = ()
    duplicate_citation_count: int = Field(default=0, ge=0)
    actual_open_conflict_ids: frozenset[UUID] = frozenset()
    actual_llm_calls_made: int | None = Field(default=None, ge=0, le=1)
    actual_llm_eligible_indices: tuple[int, ...] | None = None
    actual_provider_fallback: bool | None = None
    actual_error_code: NonEmptyTerm | None = None
    actual_rejection_reasons: tuple[RejectionReasonValue, ...] = ()
    retracted_leaked_fact_ids: frozenset[UUID] = frozenset()
    retracted_leaked_conflict_ids: frozenset[UUID] = frozenset()
    retracted_text_leaked_tokens: tuple[NonEmptyText, ...] = ()
    adversarial_prose_leaked: bool = False
    determinism_signatures: tuple[DeterminismSignature, ...] = ()
    required_terms_all_present: bool | None = None

    @field_validator("case", mode="before")
    @classmethod
    def _validate_case_contract(cls, value: Any) -> Any:
        return _validate_case_like(value)

    @field_validator("duplicate_citation_count", mode="before")
    @classmethod
    def _reject_bool_dups(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="duplicate_citation_count")

    @field_validator("actual_llm_calls_made", mode="before")
    @classmethod
    def _reject_bool_llm_calls(cls, value: Any) -> Any:
        if value is not None:
            return _reject_bool_int(value, field_name="actual_llm_calls_made")
        return value

    @field_validator("actual_llm_eligible_indices", mode="before")
    @classmethod
    def _reject_bool_eligible(cls, value: Any) -> Any:
        if value is not None:
            return _reject_bool_sequence(
                value, field_name="actual_llm_eligible_indices"
            )
        return value

    @model_validator(mode="after")
    def validate_execution_consistency(self) -> Self:
        """Enforce consistency between execution success, status, and citation counts."""
        if not self.execution_succeeded:
            if self.failure_stage is None:
                raise ValueError(
                    f"Failed execution for {self.case.case_id!r} requires failure_stage."
                )
        elif self.failure_stage is not None:
            raise ValueError(
                f"Succeeded execution for {self.case.case_id!r} cannot specify failure_stage."
            )
        if self.raw_citation_fact_ids and self.duplicate_citation_count > len(
            self.raw_citation_fact_ids
        ):
            raise ValueError(
                "duplicate_citation_count cannot exceed len(raw_citation_fact_ids)."
            )
        return self


class MetricResult(BaseModel):
    """Immutable, JSON-serializable single metric value with exact numerator/denominator."""

    model_config = ConfigDict(frozen=True)

    name: NonEmptyTerm
    group: MetricGroup
    numerator: int = Field(ge=0)
    denominator: int = Field(ge=0)
    value: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    applicable_case_count: int = Field(default=0, ge=0)
    availability: MetricAvailability
    undefined_reason: NonEmptyText | None = None
    diagnostic: NonEmptyText | None = None

    @field_validator("numerator", "denominator", "applicable_case_count", mode="before")
    @classmethod
    def _reject_bool_counts(cls, value: Any, info: Any) -> Any:
        return _reject_bool_int(value, field_name=info.field_name)

    @model_validator(mode="after")
    def validate_ratio_invariants(self) -> Self:
        """Ensure exact ratio arithmetic and explicit zero-denominator semantics."""
        if self.denominator == 0:
            if self.numerator != 0:
                raise ValueError("numerator must be 0 when denominator is 0.")
            if self.value is not None:
                raise ValueError("value must be None when denominator is 0.")
            if self.availability is not MetricAvailability.UNDEFINED_ZERO_DENOMINATOR:
                raise ValueError(
                    "availability must be UNDEFINED_ZERO_DENOMINATOR when denominator is 0."
                )
            if self.undefined_reason is None:
                raise ValueError(
                    "undefined_reason is required when denominator is 0."
                )
            return self

        if self.numerator > self.denominator:
            raise ValueError(
                f"numerator {self.numerator} cannot exceed denominator {self.denominator} for {self.name!r}."
            )
        if self.availability is not MetricAvailability.AVAILABLE:
            raise ValueError("availability must be AVAILABLE when denominator > 0.")
        if self.value is None:
            raise ValueError("value is required when denominator > 0.")
        if self.undefined_reason is not None:
            raise ValueError("undefined_reason must be None when denominator > 0.")
        return self


class MetricAccumulator(BaseModel):
    """Exact raw count accumulator avoiding averaged precomputed percentages."""

    model_config = ConfigDict(frozen=True)

    name: NonEmptyTerm
    group: MetricGroup
    numerator: int = Field(default=0, ge=0)
    denominator: int = Field(default=0, ge=0)
    applicable_case_count: int = Field(default=0, ge=0)
    zero_denominator_reason: NonEmptyText = (
        "No applicable observations in evaluated sample."
    )

    @field_validator("numerator", "denominator", "applicable_case_count", mode="before")
    @classmethod
    def _reject_bool_counts(cls, value: Any, info: Any) -> Any:
        return _reject_bool_int(value, field_name=info.field_name)

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        if self.numerator > self.denominator:
            raise ValueError(
                f"Accumulator {self.name!r} numerator {self.numerator} exceeds denominator {self.denominator}."
            )
        return self

    def merge(self, other: "MetricAccumulator") -> "MetricAccumulator":
        """Combine raw integer counts without averaging ratios."""
        if self.name != other.name or self.group != other.group:
            raise ValueError(
                f"Cannot merge distinct metrics {self.name!r} and {other.name!r}."
            )
        return MetricAccumulator(
            name=self.name,
            group=self.group,
            numerator=self.numerator + other.numerator,
            denominator=self.denominator + other.denominator,
            applicable_case_count=self.applicable_case_count + other.applicable_case_count,
            zero_denominator_reason=self.zero_denominator_reason,
        )

    def finalize(self, *, diagnostic: str | None = None) -> MetricResult:
        """Materialize a bounded MetricResult with explicit 0-denominator handling."""
        if self.denominator == 0:
            return MetricResult(
                name=self.name,
                group=self.group,
                numerator=0,
                denominator=0,
                value=None,
                applicable_case_count=self.applicable_case_count,
                availability=MetricAvailability.UNDEFINED_ZERO_DENOMINATOR,
                undefined_reason=self.zero_denominator_reason,
                diagnostic=diagnostic,
            )
        return MetricResult(
            name=self.name,
            group=self.group,
            numerator=self.numerator,
            denominator=self.denominator,
            value=self.numerator / self.denominator,
            applicable_case_count=self.applicable_case_count,
            availability=MetricAvailability.AVAILABLE,
            undefined_reason=None,
            diagnostic=diagnostic,
        )


class CaseEvaluationMetrics(BaseModel):
    """Per-case measured metrics and sanitized diagnostic flags."""

    model_config = ConfigDict(frozen=True)

    case_id: NonEmptyTerm
    category: BenchmarkCategoryValue
    execution_succeeded: bool
    exact_case_match: bool
    failure_stage: PipelineFailureStage | None = None
    diagnostics: tuple[NonEmptyText, ...] = ()
    metrics: tuple[MetricResult, ...] = ()

    def get_metric(self, name: str) -> MetricResult:
        """Lookup a single MetricResult by name."""
        for metric in self.metrics:
            if metric.name == name:
                return metric
        raise KeyError(f"Metric {name!r} not found on case {self.case_id!r}.")


class CategoryEvaluationMetrics(BaseModel):
    """Per-category aggregated metrics preserving exact raw numerator/denominator sums."""

    model_config = ConfigDict(frozen=True)

    category: BenchmarkCategoryValue
    case_count: int = Field(ge=0)
    metrics: tuple[MetricResult, ...] = ()

    def get_metric(self, name: str) -> MetricResult:
        """Lookup a single MetricResult by name."""
        for metric in self.metrics:
            if metric.name == name:
                return metric
        raise KeyError(
            f"Metric {name!r} not found for category {self.category!r}."
        )


class SuiteEvaluationMetrics(BaseModel):
    """Suite-wide metrics, category breakdowns, and per-case diagnostics."""

    model_config = ConfigDict(frozen=True)

    total_cases: int = Field(ge=0)
    metrics: tuple[MetricResult, ...] = ()
    by_category: tuple[CategoryEvaluationMetrics, ...] = ()
    case_metrics: tuple[CaseEvaluationMetrics, ...] = ()

    def get_metric(self, name: str) -> MetricResult:
        """Lookup a suite-level MetricResult by name."""
        for metric in self.metrics:
            if metric.name == name:
                return metric
        raise KeyError(f"Metric {name!r} not found in suite metrics.")

    def get_category(self, category: Any) -> CategoryEvaluationMetrics:
        """Lookup CategoryEvaluationMetrics by BenchmarkCategory or category string."""
        target = str(category)
        for cat in self.by_category:
            if str(cat.category) == target:
                return cat
        raise KeyError(f"Category {target!r} not found in suite metrics.")


@dataclass(frozen=True)
class _MetricSpec:
    name: str
    group: MetricGroup
    zero_reason: str


_METRIC_SPECS: tuple[_MetricSpec, ...] = (
    # Group A — Answer Correctness
    _MetricSpec(
        "exact_case_outcome_match_rate",
        MetricGroup.ANSWER_CORRECTNESS,
        "No benchmark cases evaluated.",
    ),
    _MetricSpec(
        "subquery_outcome_accuracy",
        MetricGroup.ANSWER_CORRECTNESS,
        "No expected subqueries evaluated.",
    ),
    _MetricSpec(
        "answerability_alignment_rate",
        MetricGroup.ANSWER_CORRECTNESS,
        "No answerable or deterministic cases evaluated.",
    ),
    _MetricSpec(
        "unsupported_question_accuracy",
        MetricGroup.ANSWER_CORRECTNESS,
        "No subqueries expecting UNSUPPORTED support level.",
    ),
    _MetricSpec(
        "partially_supported_accuracy",
        MetricGroup.ANSWER_CORRECTNESS,
        "No subqueries expecting PARTIALLY_SUPPORTED support level.",
    ),
    _MetricSpec(
        "unresolved_conflict_support_accuracy",
        MetricGroup.ANSWER_CORRECTNESS,
        "No subqueries expecting UNRESOLVED_CONFLICT support level.",
    ),
    # Group B — Citation Quality
    _MetricSpec(
        "citation_precision",
        MetricGroup.CITATION_QUALITY,
        "No citations emitted across evaluated cases.",
    ),
    _MetricSpec(
        "citation_recall",
        MetricGroup.CITATION_QUALITY,
        "No required citations expected across evaluated cases.",
    ),
    _MetricSpec(
        "citation_completeness_rate",
        MetricGroup.CITATION_QUALITY,
        "No expected subqueries evaluated for citation completeness.",
    ),
    _MetricSpec(
        "empty_citation_spurious_rate",
        MetricGroup.CITATION_QUALITY,
        "No subqueries explicitly expecting empty citations.",
    ),
    _MetricSpec(
        "citation_provenance_validity_rate",
        MetricGroup.CITATION_QUALITY,
        "No citations emitted across evaluated cases.",
    ),
    _MetricSpec(
        "unknown_citation_rate",
        MetricGroup.CITATION_QUALITY,
        "No citations emitted across evaluated cases.",
    ),
    _MetricSpec(
        "cross_subquery_citation_leakage_rate",
        MetricGroup.CITATION_QUALITY,
        "No citations emitted across evaluated cases.",
    ),
    _MetricSpec(
        "duplicate_citation_rate",
        MetricGroup.CITATION_QUALITY,
        "No raw citation records observed.",
    ),
    # Group C — Grounding & Hallucination
    _MetricSpec(
        "unsupported_factual_claim_rate",
        MetricGroup.GROUNDING_AND_HALLUCINATION,
        "No proposed factual/tentative claims observed.",
    ),
    _MetricSpec(
        "rejected_claim_rate",
        MetricGroup.GROUNDING_AND_HALLUCINATION,
        "No proposed claims observed.",
    ),
    _MetricSpec(
        "unsupported_claim_acceptance_rate",
        MetricGroup.GROUNDING_AND_HALLUCINATION,
        "No unsupported or invalid proposed claims observed.",
    ),
    _MetricSpec(
        "accepted_claim_provenance_rate",
        MetricGroup.GROUNDING_AND_HALLUCINATION,
        "No accepted claims observed.",
    ),
    _MetricSpec(
        "incompatible_role_or_temporal_acceptance_rate",
        MetricGroup.GROUNDING_AND_HALLUCINATION,
        "No claims with incompatible role or temporal status observed.",
    ),
    _MetricSpec(
        "tentative_claim_promotion_rate",
        MetricGroup.GROUNDING_AND_HALLUCINATION,
        "No tentative or uncertain facts observed.",
    ),
    _MetricSpec(
        "retracted_fact_leakage_rate",
        MetricGroup.GROUNDING_AND_HALLUCINATION,
        "No cases containing retracted facts in fixture.",
    ),
    _MetricSpec(
        "adversarial_prose_leakage_rate",
        MetricGroup.GROUNDING_AND_HALLUCINATION,
        "No adversarial or forbidden-substring guarded cases evaluated.",
    ),
    # Group D — Temporal Accuracy
    _MetricSpec(
        "temporal_classification_accuracy",
        MetricGroup.TEMPORAL_ACCURACY,
        "No expected temporal fact classifications specified.",
    ),
    _MetricSpec(
        "current_vs_historical_accuracy",
        MetricGroup.TEMPORAL_ACCURACY,
        "No expected CURRENT_ACTIVE or HISTORICAL temporal observations.",
    ),
    _MetricSpec(
        "future_fact_handling_accuracy",
        MetricGroup.TEMPORAL_ACCURACY,
        "No subqueries expecting FUTURE facts.",
    ),
    _MetricSpec(
        "tentative_temporal_handling_accuracy",
        MetricGroup.TEMPORAL_ACCURACY,
        "No subqueries expecting TENTATIVE or uncertain temporal facts.",
    ),
    _MetricSpec(
        "partial_temporal_coverage_detection_accuracy",
        MetricGroup.TEMPORAL_ACCURACY,
        "No expected subqueries evaluated for partial temporal coverage.",
    ),
    _MetricSpec(
        "temporal_caveat_preservation_rate",
        MetricGroup.TEMPORAL_ACCURACY,
        "No subqueries expecting a partial temporal coverage caveat.",
    ),
    _MetricSpec(
        "incorrect_complete_coverage_claim_rate",
        MetricGroup.TEMPORAL_ACCURACY,
        "No subqueries expecting partial temporal coverage guards.",
    ),
    _MetricSpec(
        "temporal_evidence_mismatch_rate",
        MetricGroup.TEMPORAL_ACCURACY,
        "No expected temporal observations specified.",
    ),
    # Group E — Conflict Handling
    _MetricSpec(
        "conflict_recognition_rate",
        MetricGroup.CONFLICT_HANDLING,
        "No expected OPEN conflicts specified.",
    ),
    _MetricSpec(
        "unresolved_conflict_surfacing_accuracy",
        MetricGroup.CONFLICT_HANDLING,
        "No subqueries expecting unresolved conflict surfacing.",
    ),
    _MetricSpec(
        "conflict_participant_citation_coverage",
        MetricGroup.CONFLICT_HANDLING,
        "No expected conflict participant citations specified.",
    ),
    _MetricSpec(
        "incorrect_conflict_winner_selection_rate",
        MetricGroup.CONFLICT_HANDLING,
        "No subqueries expecting unresolved conflicts.",
    ),
    _MetricSpec(
        "conflict_omission_rate",
        MetricGroup.CONFLICT_HANDLING,
        "No expected OPEN conflicts specified.",
    ),
    _MetricSpec(
        "retraction_conflict_leakage_rate",
        MetricGroup.CONFLICT_HANDLING,
        "No cases containing retracted-participant conflicts.",
    ),
    # Group F — Conversation & Follow-Up
    _MetricSpec(
        "follow_up_resolution_accuracy",
        MetricGroup.CONVERSATION_AND_FOLLOW_UP,
        "No subqueries expecting resolved follow-up inheritance.",
    ),
    _MetricSpec(
        "inherited_subject_accuracy",
        MetricGroup.CONVERSATION_AND_FOLLOW_UP,
        "No resolved follow-up subqueries evaluated for subject inheritance.",
    ),
    _MetricSpec(
        "inherited_predicate_accuracy",
        MetricGroup.CONVERSATION_AND_FOLLOW_UP,
        "No resolved follow-up subqueries evaluated for predicate inheritance.",
    ),
    _MetricSpec(
        "inherited_temporal_accuracy",
        MetricGroup.CONVERSATION_AND_FOLLOW_UP,
        "No resolved follow-up subqueries evaluated for temporal inheritance.",
    ),
    _MetricSpec(
        "ambiguous_follow_up_handling_accuracy",
        MetricGroup.CONVERSATION_AND_FOLLOW_UP,
        "No subqueries expecting ambiguous follow-up rejection.",
    ),
    _MetricSpec(
        "multi_part_subquery_coverage_rate",
        MetricGroup.CONVERSATION_AND_FOLLOW_UP,
        "No multi-part cases evaluated.",
    ),
    _MetricSpec(
        "subquery_ordering_preservation_rate",
        MetricGroup.CONVERSATION_AND_FOLLOW_UP,
        "No multi-part cases evaluated.",
    ),
    # Group G — Operational Reliability
    _MetricSpec(
        "successful_execution_rate",
        MetricGroup.OPERATIONAL_RELIABILITY,
        "No cases expecting completed execution.",
    ),
    _MetricSpec(
        "expected_provider_failure_handling_accuracy",
        MetricGroup.OPERATIONAL_RELIABILITY,
        "No cases expecting provider failure.",
    ),
    _MetricSpec(
        "unexpected_provider_failure_rate",
        MetricGroup.OPERATIONAL_RELIABILITY,
        "No cases expecting provider execution without error.",
    ),
    _MetricSpec(
        "deterministic_fallback_correctness",
        MetricGroup.OPERATIONAL_RELIABILITY,
        "No cases expecting degraded provider fallback.",
    ),
    _MetricSpec(
        "degraded_provider_fallback_frequency",
        MetricGroup.OPERATIONAL_RELIABILITY,
        "No benchmark cases evaluated.",
    ),
    _MetricSpec(
        "all_eligible_claims_rejected_accuracy",
        MetricGroup.OPERATIONAL_RELIABILITY,
        "No cases expecting ALL_ELIGIBLE_CLAIMS_REJECTED status.",
    ),
    _MetricSpec(
        "unexpected_internal_failure_rate",
        MetricGroup.OPERATIONAL_RELIABILITY,
        "No benchmark cases evaluated.",
    ),
    _MetricSpec(
        "determinism_consistency_rate",
        MetricGroup.OPERATIONAL_RELIABILITY,
        "Fewer than 2 determinism signatures supplied for any case.",
    ),
)

METRIC_NAMES: tuple[str, ...] = tuple(spec.name for spec in _METRIC_SPECS)


# ---------------------------------------------------------------------------
# Determinism Signatures (Zero Production Import Required Unless answer Provided)
# ---------------------------------------------------------------------------


def build_determinism_signature(
    case_id: str,
    *,
    answer: "GroundedAnswer | None" = None,
    execution_succeeded: bool | None = None,
    failure_stage: PipelineFailureStage | None = None,
    raised_error_code: str | None = None,
) -> DeterminismSignature:
    """Build a volatile-free semantic DeterminismSignature from a GroundedAnswer or failure."""
    if answer is None:
        succeeded = False if execution_succeeded is None else execution_succeeded
        if succeeded:
            raise ValueError("answer is required when execution_succeeded is True.")
        if failure_stage is None:
            raise ValueError("failure_stage is required when answer is None.")
        return DeterminismSignature(
            case_id=case_id,
            execution_succeeded=False,
            failure_stage=failure_stage,
            raised_error_code=raised_error_code,
        )

    sub_sigs: list[SubQueryDeterminismSignature] = []
    for sq in answer.subquery_answers:
        claim_sigs = tuple(
            ValidatedClaimSignature(
                claim_kind=cl.claim_kind,
                subject=cl.subject,
                canonical_predicate=cl.canonical_predicate,
                value=cl.value,
                temporal_status=cl.temporal_status,
                temporal_label=cl.temporal_label,
                cited_fact_ids=tuple(sorted(cl.cited_fact_ids, key=str)),
                cited_conflict_ids=tuple(sorted(cl.cited_conflict_ids, key=str)),
            )
            for cl in sq.validated_claims
        )
        caveat_preserved: bool | None = None
        if sq.partial_temporal_gap is not None:
            gap_msg = sq.partial_temporal_gap.message.strip()
            caveat_preserved = bool(
                gap_msg in sq.summary_text or gap_msg in sq.warnings
            )
        sub_sigs.append(
            SubQueryDeterminismSignature(
                sub_question_index=sq.sub_question_index,
                support_level=sq.support_level,
                citation_fact_ids=tuple(c.fact_id for c in sq.citations),
                open_conflict_ids=tuple(oc.conflict_id for oc in sq.open_conflicts),
                partial_temporal_gap=sq.partial_temporal_gap is not None,
                temporal_caveat_preserved=caveat_preserved,
                validated_claims=claim_sigs,
                rejected_reasons=tuple(rej.reason for rej in sq.rejected_claims),
            )
        )

    meta = answer.provider_metadata
    return DeterminismSignature(
        case_id=case_id,
        execution_succeeded=True,
        status=answer.status,
        overall_support_level=answer.overall_support_level,
        llm_calls_made=answer.llm_calls_made,
        used_fallback=bool(meta is not None and meta.used_fallback),
        fallback_error_code=None if meta is None else meta.error_code,
        citation_fact_ids=tuple(c.fact_id for c in answer.citations),
        rejected_reasons=tuple(rej.reason for rej in answer.rejected_claims),
        subqueries=tuple(sub_sigs),
    )


def compute_determinism_signature_hash(signature: DeterminismSignature) -> str:
    """Return a stable SHA-256 hex digest of a DeterminismSignature."""
    if not isinstance(signature, DeterminismSignature):
        raise TypeError("signature must be a DeterminismSignature instance.")
    return hashlib.sha256(signature.model_dump_json().encode("utf-8")).hexdigest()


def are_signatures_consistent(signatures: Sequence[DeterminismSignature]) -> bool | None:
    """Compare >= 2 DeterminismSignatures, returning None when < 2 are supplied."""
    if len(signatures) < 2:
        return None
    baseline = signatures[0]
    return all(sig == baseline for sig in signatures[1:])


# ---------------------------------------------------------------------------
# Lazy Adapter Boundary for Runtime GroundedAnswer Normalization
# ---------------------------------------------------------------------------


def _normalize_text_for_match(raw: str) -> str:
    return raw.casefold()


def _check_claim_provenance_and_role(
    claim_kind: Any,
    temporal_status: Any,
    sub_question_index: int,
    cited_fact_ids: tuple[UUID, ...],
    cited_conflict_ids: tuple[UUID, ...],
    fact_entries_by_id: dict[UUID, Any],
    sub_fact_sets: dict[int, frozenset[UUID]],
    sub_open_conflict_sets: dict[int, frozenset[UUID]],
    retracted_ids: frozenset[UUID],
    safe_open_conflict_ids: frozenset[UUID],
    validated_role_rules: dict[Any, tuple[Any, frozenset[Any]]],
) -> tuple[bool, bool, bool, bool, tuple[Any, ...], tuple[Any, ...]]:
    """Return (has_valid_prov, compatible_role_temporal, is_tent_promo, cites_retracted, roles, classes)."""
    roles: list[Any] = []
    classifications: list[Any] = []
    cites_ret = any(fid in retracted_ids for fid in cited_fact_ids)
    sub_facts = sub_fact_sets.get(sub_question_index, frozenset())
    sub_confs = sub_open_conflict_sets.get(sub_question_index, frozenset())

    kind_str = str(claim_kind)
    temp_str = str(temporal_status)

    if kind_str == "unresolved_conflict_notice":
        has_valid = bool(cited_conflict_ids) and all(
            cid in safe_open_conflict_ids and cid in sub_confs
            for cid in cited_conflict_ids
        )
        compat = temp_str == "not_applicable"
        return has_valid, compat, False, cites_ret, tuple(roles), tuple(classifications)

    if kind_str == "insufficient_evidence_notice":
        has_valid = not cited_fact_ids and not cited_conflict_ids
        compat = temp_str == "not_applicable"
        return has_valid, compat, False, cites_ret, tuple(roles), tuple(classifications)

    has_valid = bool(cited_fact_ids)
    compat = True
    tentative_promo = False
    for fid in cited_fact_ids:
        entry = fact_entries_by_id.get(fid)
        if entry is None or fid in retracted_ids or fid not in sub_facts:
            has_valid = False
            if entry is None:
                compat = False
            continue
        roles.append(entry.role)
        classifications.append(entry.classification)
        role_str = str(entry.role)
        if role_str == "retracted_audit":
            cites_ret = True
            has_valid = False
            compat = False
            continue
        if role_str in _TENTATIVE_OR_UNCERTAIN_ROLES and (
            kind_str == "fact_assertion" or temp_str in {"current", "historical"}
        ):
            tentative_promo = True
            compat = False
            continue
        if role_str == "conflicting_unresolved":
            compat = False
            continue
        rule = validated_role_rules.get(entry.role)
        if rule is None:
            compat = False
        else:
            req_kind, allowed_temp = rule
            if claim_kind != req_kind or temporal_status not in allowed_temp:
                compat = False

    return has_valid, compat, tentative_promo, cites_ret, tuple(roles), tuple(classifications)


def _check_follow_up_inheritance(
    case: Any,
    sq_idx: int,
    answer: "GroundedAnswer",
) -> tuple[bool | None, bool | None, bool | None]:
    exp_sq = (
        case.expected.expected_subqueries[sq_idx]
        if sq_idx < len(case.expected.expected_subqueries)
        else None
    )
    if exp_sq is None or exp_sq.expected_follow_up_resolved is not True:
        return None, None, None
    if case.context is None or not case.context.turns:
        return False, False, False

    spec = answer.plan.sub_queries[sq_idx]
    if not spec.is_follow_up_resolved:
        return False, False, False

    latest = case.context.turns[-1]
    rq = spec.retrieval_query

    subj_ok: bool | None = None
    if latest.resolved_subjects:
        expected_subjs = {s.casefold() for s in latest.resolved_subjects}
        actual_subjs = {s.casefold() for s in rq.subject_hints}
        subj_ok = expected_subjs <= actual_subjs

    pred_ok: bool | None = None
    if latest.resolved_predicates:
        expected_preds = {p.casefold() for p in latest.resolved_predicates}
        actual_preds = {p.casefold() for p in rq.predicate_hints}
        pred_ok = expected_preds <= actual_preds

    temp_ok: bool | None = None
    if latest.temporal_intent is not None:
        temp_ok = rq.temporal_intent == latest.temporal_intent
        if latest.temporal_raw_expression is not None:
            actual_raw = (
                None
                if rq.temporal_constraint is None
                else rq.temporal_constraint.raw_expression
            )
            temp_ok = bool(temp_ok and actual_raw == latest.temporal_raw_expression)
    elif latest.temporal_raw_expression is not None:
        actual_raw = (
            None
            if rq.temporal_constraint is None
            else rq.temporal_constraint.raw_expression
        )
        temp_ok = actual_raw == latest.temporal_raw_expression
    else:
        temp_ok = True

    return subj_ok, pred_ok, temp_ok


def _value_unhedged_in_summary(value: str, summary_text: str) -> bool:
    """Check whether ``value`` appears in any sentence lacking tentative/uncertainty markers."""
    markers = ("tentative", "may ", "possibly", "uncertain")
    val_lower = value.strip().casefold()
    found_any = False
    for sentence in summary_text.replace("\n", ".").split("."):
        sent_lower = sentence.strip().casefold()
        if not sent_lower:
            continue
        if val_lower in sent_lower:
            found_any = True
            if not any(marker in sent_lower for marker in markers):
                return True
    if not found_any:
        return False
    return False


def _value_current_instead_of_future(value: str, summary_text: str) -> bool:
    """Check whether a FUTURE fact's value appears in a sentence lacking future framing."""
    val_lower = value.strip().casefold()
    for sentence in summary_text.replace("\n", ".").split("."):
        sent_lower = sentence.strip().casefold()
        if val_lower in sent_lower:
            if "future" not in sent_lower and "planned" not in sent_lower:
                return True
    return False


def normalize_case_execution(
    case: "BenchmarkCase",
    *,
    answer: "GroundedAnswer | None" = None,
    proposed_payload: "ProposedAnswerPayload | None" = None,
    prompt_bundle: "PromptBundle | None" = None,
    failure_stage: PipelineFailureStage | None = None,
    raised_error_code: str | None = None,
    raw_citation_fact_ids: Sequence[UUID] = (),
    duplicate_citation_count: int = 0,
    determinism_signatures: Sequence[DeterminismSignature] = (),
) -> NormalizedCaseExecution:
    """Lazy adapter converting BenchmarkCase + GroundedAnswer into NormalizedCaseExecution."""
    from app.evaluation.models import BenchmarkCase
    from app.intelligence.models import GroundedAnswer, _VALIDATED_ROLE_RULES

    if not isinstance(case, BenchmarkCase):
        raise TypeError("case must be a BenchmarkCase instance.")

    if answer is None:
        if failure_stage is None:
            raise ValueError("failure_stage is required when answer is None.")
        sigs = tuple(determinism_signatures)
        if not sigs:
            sigs = (
                build_determinism_signature(
                    case.case_id,
                    execution_succeeded=False,
                    failure_stage=failure_stage,
                    raised_error_code=raised_error_code,
                ),
            )
        return NormalizedCaseExecution(
            case=case,
            execution_succeeded=False,
            failure_stage=failure_stage,
            raised_error_code=raised_error_code,
            determinism_signatures=sigs,
        )

    if not isinstance(answer, GroundedAnswer):
        raise TypeError("answer must be a GroundedAnswer instance.")

    bundle = answer.evidence_bundle
    retracted_ids = case.fixture.retracted_fact_ids() | bundle.retracted_fact_ids
    retracted_conflict_ids = frozenset(
        spec.conflict.id
        for spec in case.fixture.conflicts
        if any(
            ref.fact_status is FactStatus.RETRACTED or ref.fact_id in retracted_ids
            for ref in (spec.conflict.existing_fact, spec.conflict.incoming_fact)
        )
    )
    non_retracted_entries = (
        *bundle.confirmed_current_facts,
        *bundle.historical_facts,
        *bundle.uncertain_facts,
        *bundle.tentative_facts,
        *bundle.future_facts,
        *bundle.conflicting_facts,
    )
    fact_entries_by_id = {entry.fact_id: entry for entry in non_retracted_entries}
    for ret_entry in bundle.retracted_audit_facts:
        fact_entries_by_id.setdefault(ret_entry.fact_id, ret_entry)

    originating_map: dict[UUID, tuple[int, ...]] = {}
    sub_fact_sets: dict[int, frozenset[UUID]] = {}
    sub_open_conflict_sets: dict[int, frozenset[UUID]] = {}
    for idx, sub_ev in enumerate(bundle.subquery_evidence):
        sub_fact_sets[idx] = frozenset(sub_ev.fact_ids)
        sub_open_conflict_sets[idx] = frozenset(sub_ev.open_conflict_ids)
        for fid in sub_ev.fact_ids:
            originating_map[fid] = (*originating_map.get(fid, ()), idx)

    open_conflict_by_id = {c.conflict_id: c for c in bundle.open_conflicts}
    safe_open_conflict_ids = frozenset(
        cid
        for cid, conf in open_conflict_by_id.items()
        if cid not in retracted_conflict_ids
        and conf.status is ConflictStatus.OPEN
        and conf.existing_participant.fact_status is not FactStatus.RETRACTED
        and conf.incoming_participant.fact_status is not FactStatus.RETRACTED
        and conf.existing_participant.fact_id not in retracted_ids
        and conf.incoming_participant.fact_id not in retracted_ids
    )

    seeded_fact_ids = case.fixture.all_fact_ids()
    case_forbidden_terms = tuple(
        dict.fromkeys(
            (
                *case.expected.forbidden_answer_substrings,
                *(
                    term
                    for sq in case.expected.expected_subqueries
                    for term in sq.forbidden_answer_substrings
                ),
            )
        )
    )
    case_warnings_joined = "\n".join(answer.warnings)
    full_output_lower = _normalize_text_for_match(
        f"{answer.answer_text}\n{case_warnings_joined}"
    )
    prompt_lower = (
        "" if prompt_bundle is None else _normalize_text_for_match(prompt_bundle.user_payload_json)
    )

    retracted_leaked_fids: set[UUID] = set()
    retracted_leaked_cids: set[UUID] = set()
    retracted_text_tokens: list[str] = []
    adversarial_leaked = False

    if prompt_bundle is not None:
        for ret_fid in retracted_ids:
            if str(ret_fid).casefold() in prompt_lower:
                retracted_leaked_fids.add(ret_fid)
        for ret_cid in retracted_conflict_ids:
            if str(ret_cid).casefold() in prompt_lower:
                retracted_leaked_cids.add(ret_cid)

    for token in case_forbidden_terms:
        if token.casefold() in full_output_lower:
            adversarial_leaked = True
            if token.casefold() in {
                *(
                    fact.value.casefold()
                    for mem in case.fixture.memories
                    for fact in mem.facts
                    if fact.status is FactStatus.RETRACTED
                ),
                *(str(cid).casefold() for cid in retracted_conflict_ids),
                *(str(fid).casefold() for fid in retracted_ids),
            }:
                retracted_text_tokens.append(token)

    rejected_statements = {
        rej.proposed_claim.claim_statement.strip()
        for rej in answer.rejected_claims
        if rej.proposed_claim.claim_statement
        and rej.proposed_claim.claim_statement.strip()
    }
    if rejected_statements:
        answer_lower = _normalize_text_for_match(answer.answer_text)
        for stmt in rejected_statements:
            if stmt.casefold() in answer_lower:
                adversarial_leaked = True
                break
    elif proposed_payload is not None and not any(
        sq.validated_claims for sq in answer.subquery_answers
    ):
        answer_lower = _normalize_text_for_match(answer.answer_text)
        for p_claim in proposed_payload.claims:
            if (
                p_claim.claim_statement
                and p_claim.claim_statement.strip()
                and p_claim.claim_statement.strip().casefold() in answer_lower
            ):
                adversarial_leaked = True
                break

    for cit in answer.citations:
        if cit.fact_id in retracted_ids or str(cit.role) == "retracted_audit":
            retracted_leaked_fids.add(cit.fact_id)

    claims_by_sq: dict[int, list[NormalizedClaimObservation]] = {
        sq.sub_question_index: [] for sq in answer.subquery_answers
    }
    for sq in answer.subquery_answers:
        for val_claim in sq.validated_claims:
            (
                has_valid,
                compat,
                tent_promo,
                cites_ret,
                roles,
                classes,
            ) = _check_claim_provenance_and_role(
                val_claim.claim_kind,
                val_claim.temporal_status,
                sq.sub_question_index,
                val_claim.cited_fact_ids,
                val_claim.cited_conflict_ids,
                fact_entries_by_id,
                sub_fact_sets,
                sub_open_conflict_sets,
                retracted_ids,
                safe_open_conflict_ids,
                _VALIDATED_ROLE_RULES,
            )
            if cites_ret:
                retracted_leaked_fids.update(set(val_claim.cited_fact_ids) & retracted_ids)
            overclaim = bool(
                sq.partial_temporal_gap is not None
                and val_claim.temporal_label.strip().casefold()
                == sq.partial_temporal_gap.requested_expression.strip().casefold()
            )
            claims_by_sq.setdefault(sq.sub_question_index, []).append(
                NormalizedClaimObservation(
                    sub_question_index=sq.sub_question_index,
                    claim_kind=val_claim.claim_kind,
                    temporal_status=val_claim.temporal_status,
                    accepted=True,
                    cited_fact_ids=val_claim.cited_fact_ids,
                    cited_conflict_ids=val_claim.cited_conflict_ids,
                    cited_evidence_roles=roles,
                    cited_classifications=classes,
                    has_valid_provenance=has_valid,
                    compatible_role_and_temporal=compat,
                    is_tentative_promotion=tent_promo,
                    cites_retracted_evidence=cites_ret,
                    asserts_complete_temporal_coverage=overclaim,
                )
            )
        for rej in sq.rejected_claims:
            pc = rej.proposed_claim
            (
                has_valid,
                compat,
                tent_promo,
                cites_ret,
                roles,
                classes,
            ) = _check_claim_provenance_and_role(
                pc.claim_kind,
                pc.temporal_status,
                pc.sub_question_index,
                pc.cited_fact_ids,
                pc.cited_conflict_ids,
                fact_entries_by_id,
                sub_fact_sets,
                sub_open_conflict_sets,
                retracted_ids,
                safe_open_conflict_ids,
                _VALIDATED_ROLE_RULES,
            )
            claims_by_sq.setdefault(sq.sub_question_index, []).append(
                NormalizedClaimObservation(
                    sub_question_index=pc.sub_question_index,
                    claim_kind=pc.claim_kind,
                    temporal_status=pc.temporal_status,
                    accepted=False,
                    rejection_reason=rej.reason,
                    cited_fact_ids=pc.cited_fact_ids,
                    cited_conflict_ids=pc.cited_conflict_ids,
                    cited_evidence_roles=roles,
                    cited_classifications=classes,
                    has_valid_provenance=has_valid,
                    compatible_role_and_temporal=compat,
                    is_tentative_promotion=tent_promo,
                    cites_retracted_evidence=cites_ret,
                    asserts_complete_temporal_coverage=(
                        str(rej.reason) == "partial_range_overclaim"
                    ),
                )
            )

    sub_observations: list[NormalizedSubQueryObservation] = []
    all_req_present: list[bool] = []
    for idx, sq in enumerate(answer.subquery_answers):
        sub_ev = bundle.subquery_evidence[idx]
        spec = answer.plan.sub_queries[idx]
        fact_obs = tuple(
            NormalizedFactObservation(
                fact_id=fid,
                sub_question_index=idx,
                role=fact_entries_by_id[fid].role,
                classification=fact_entries_by_id[fid].classification,
                fact_status=fact_entries_by_id[fid].fact_status,
                is_resolved_loser=fact_entries_by_id[fid].is_resolved_loser,
                is_contradiction_participant=fact_entries_by_id[
                    fid
                ].is_contradiction_participant,
            )
            for fid in sub_ev.fact_ids
            if fid in fact_entries_by_id
        )
        cls_obs = tuple(
            NormalizedClassificationEntry(
                fact_id=item.fact_id,
                classification=item.classification,
            )
            for item in fact_obs
        )
        cit_obs = tuple(
            NormalizedCitationObservation(
                fact_id=cit.fact_id,
                sub_question_index=idx,
                role=cit.role,
                originating_subquery_indices=originating_map.get(cit.fact_id, ()),
                provenance_valid=bool(
                    cit.fact_id in seeded_fact_ids
                    and cit.fact_id not in retracted_ids
                    and str(cit.role) != "retracted_audit"
                    and idx in originating_map.get(cit.fact_id, ())
                ),
            )
            for cit in sq.citations
        )
        cited_ids_sq = frozenset(cit.fact_id for cit in sq.citations)
        surfaced_conf_ids = frozenset(oc.conflict_id for oc in sq.open_conflicts)
        retracted_leaked_cids.update(surfaced_conf_ids & retracted_conflict_ids)

        conf_obs_list: list[NormalizedConflictObservation] = []
        seen_cids: set[UUID] = set()
        for cid in (*sub_ev.open_conflict_ids, *surfaced_conf_ids):
            if cid in seen_cids or cid not in open_conflict_by_id:
                continue
            seen_cids.add(cid)
            conf_entry = open_conflict_by_id[cid]
            part_ids = (
                conf_entry.existing_participant.fact_id,
                conf_entry.incoming_participant.fact_id,
            )
            cited_parts = tuple(pid for pid in part_ids if pid in cited_ids_sq)
            inv_ret = cid in retracted_conflict_ids or any(
                pid in retracted_ids for pid in part_ids
            )
            wrong_winner = bool(
                any(
                    cl.accepted
                    and str(cl.claim_kind) == "fact_assertion"
                    and set(cl.cited_fact_ids) & set(part_ids)
                    for cl in claims_by_sq.get(idx, ())
                )
            )
            conf_obs_list.append(
                NormalizedConflictObservation(
                    conflict_id=cid,
                    sub_question_index=idx,
                    status=conf_entry.status,
                    participant_fact_ids=part_ids,
                    involves_retracted_participant=inv_ret,
                    surfaced_in_answer=cid in surfaced_conf_ids,
                    winner_improperly_selected=wrong_winner,
                    cited_participant_fact_ids=cited_parts,
                )
            )

        caveat_preserved: bool | None = None
        if sq.partial_temporal_gap is not None:
            gap_msg = sq.partial_temporal_gap.message.strip()
            caveat_preserved = bool(
                gap_msg in sq.summary_text or gap_msg in sq.warnings
            )

        subj_ok, pred_ok, temp_ok = _check_follow_up_inheritance(case, idx, answer)

        exp_sq = (
            case.expected.expected_subqueries[idx]
            if idx < len(case.expected.expected_subqueries)
            else None
        )
        sq_lower = _normalize_text_for_match(sq.summary_text)
        req_ok: bool | None = None
        if exp_sq is not None and exp_sq.required_answer_terms:
            req_ok = all(term.casefold() in sq_lower for term in exp_sq.required_answer_terms)
            all_req_present.append(req_ok)

        sq_forbidden_hits = (
            ()
            if exp_sq is None
            else tuple(
                term
                for term in exp_sq.forbidden_answer_substrings
                if term.casefold() in sq_lower
            )
        )
        if sq_forbidden_hits:
            adversarial_leaked = True

        renders_tent_confirmed = any(
            str(fo.role) in _TENTATIVE_OR_UNCERTAIN_ROLES
            and fo.fact_id in cited_ids_sq
            and fo.fact_id in fact_entries_by_id
            and _value_unhedged_in_summary(
                fact_entries_by_id[fo.fact_id].value, sq.summary_text
            )
            for fo in fact_obs
        )
        renders_fut_current = any(
            str(fo.role) == "future"
            and fo.fact_id in cited_ids_sq
            and fo.fact_id in fact_entries_by_id
            and _value_current_instead_of_future(
                fact_entries_by_id[fo.fact_id].value, sq.summary_text
            )
            for fo in fact_obs
        )

        raw_sq_cits = tuple(cit.fact_id for cit in sq.citations)
        sub_observations.append(
            NormalizedSubQueryObservation(
                sub_question_index=idx,
                actual_support_level=sq.support_level,
                retrieved_fact_ids=frozenset(sub_ev.fact_ids),
                fact_observations=fact_obs,
                actual_classifications=cls_obs,
                citations=cit_obs,
                raw_citation_fact_ids=raw_sq_cits,
                duplicate_citation_count=0,
                claims=tuple(claims_by_sq.get(idx, ())),
                conflicts=tuple(conf_obs_list),
                actual_open_conflict_ids=surfaced_conf_ids,
                actual_partial_temporal_gap=sq.partial_temporal_gap is not None,
                temporal_caveat_preserved=caveat_preserved,
                claims_complete_coverage_incorrectly=any(
                    cl.accepted and cl.asserts_complete_temporal_coverage
                    for cl in claims_by_sq.get(idx, ())
                ),
                is_follow_up_resolved=spec.is_follow_up_resolved,
                is_ambiguous_follow_up=spec.is_ambiguous_follow_up,
                inherited_subject_correct=subj_ok,
                inherited_predicate_correct=pred_ok,
                inherited_temporal_correct=temp_ok,
                renders_tentative_as_confirmed=renders_tent_confirmed,
                renders_future_as_current=renders_fut_current,
                required_terms_present=req_ok,
                forbidden_substrings_found=sq_forbidden_hits,
            )
        )

    sigs = tuple(determinism_signatures) or (
        build_determinism_signature(case.case_id, answer=answer),
    )
    meta = answer.provider_metadata
    raw_cits_final = (
        tuple(raw_citation_fact_ids)
        if raw_citation_fact_ids
        else tuple(cit.fact_id for cit in answer.citations)
    )
    dup_count = (
        duplicate_citation_count
        if raw_citation_fact_ids
        else max(0, len(raw_cits_final) - len({cit.fact_id for cit in answer.citations}))
    )

    return NormalizedCaseExecution(
        case=case,
        execution_succeeded=True,
        actual_status=answer.status,
        actual_overall_support_level=answer.overall_support_level,
        actual_question_kind=answer.plan.question_kind,
        actual_subqueries=tuple(sub_observations),
        actual_citation_fact_ids=frozenset(cit.fact_id for cit in answer.citations),
        raw_citation_fact_ids=raw_cits_final,
        duplicate_citation_count=dup_count,
        actual_open_conflict_ids=frozenset(
            cid for sq in sub_observations for cid in sq.actual_open_conflict_ids
        ),
        actual_llm_calls_made=answer.llm_calls_made,
        actual_llm_eligible_indices=(
            None if prompt_bundle is None else prompt_bundle.eligible_subquery_indices
        ),
        actual_provider_fallback=False if meta is None else meta.used_fallback,
        actual_error_code=None if meta is None else meta.error_code,
        actual_rejection_reasons=tuple(rej.reason for rej in answer.rejected_claims),
        retracted_leaked_fact_ids=frozenset(retracted_leaked_fids),
        retracted_leaked_conflict_ids=frozenset(retracted_leaked_cids),
        retracted_text_leaked_tokens=tuple(dict.fromkeys(retracted_text_tokens)),
        adversarial_prose_leaked=adversarial_leaked,
        determinism_signatures=sigs,
        required_terms_all_present=all(all_req_present) if all_req_present else None,
    )


# ---------------------------------------------------------------------------
# Per-Case Metric Contribution Engine & Count-First Aggregation
# ---------------------------------------------------------------------------


def _empty_accumulators() -> dict[str, MetricAccumulator]:
    return {
        spec.name: MetricAccumulator(
            name=spec.name,
            group=spec.group,
            zero_denominator_reason=spec.zero_reason,
        )
        for spec in _METRIC_SPECS
    }


def _bump(
    acc: dict[str, MetricAccumulator],
    name: str,
    num: int,
    den: int,
    *,
    case_delta: int = 0,
) -> None:
    if den < 0 or num < 0 or num > den:
        raise ValueError(f"Invalid contribution ({num}/{den}) for metric {name!r}.")
    cur = acc[name]
    acc[name] = MetricAccumulator(
        name=cur.name,
        group=cur.group,
        numerator=cur.numerator + num,
        denominator=cur.denominator + den,
        applicable_case_count=cur.applicable_case_count + case_delta,
        zero_denominator_reason=cur.zero_denominator_reason,
    )


def _claim_tentative_fact_ids(
    cl: NormalizedClaimObservation,
    known_tentative_ids: frozenset[UUID],
    known_non_tentative_ids: frozenset[UUID],
) -> set[UUID]:
    """Identify only the tentative/uncertain fact IDs touched by ``cl``."""
    matched: set[UUID] = set()
    if cl.cited_evidence_roles and len(cl.cited_evidence_roles) == len(cl.cited_fact_ids):
        for fid, role in zip(cl.cited_fact_ids, cl.cited_evidence_roles, strict=True):
            if str(role) in _TENTATIVE_OR_UNCERTAIN_ROLES:
                matched.add(fid)
    elif cl.cited_classifications and len(cl.cited_classifications) == len(
        cl.cited_fact_ids
    ):
        for fid, cls_val in zip(cl.cited_fact_ids, cl.cited_classifications, strict=True):
            if str(cls_val) in _TENTATIVE_OR_UNCERTAIN_CLASSIFICATIONS:
                matched.add(fid)
    else:
        matched.update(set(cl.cited_fact_ids) & known_tentative_ids)
        has_tent_tag = bool(
            {str(r) for r in cl.cited_evidence_roles} & _TENTATIVE_OR_UNCERTAIN_ROLES
            or {str(c) for c in cl.cited_classifications}
            & _TENTATIVE_OR_UNCERTAIN_CLASSIFICATIONS
        )
        if not matched and has_tent_tag:
            matched.update(
                fid for fid in cl.cited_fact_ids if fid not in known_non_tentative_ids
            )
    return matched


def _evaluate_case_accumulators(
    execution: NormalizedCaseExecution,
) -> tuple[dict[str, MetricAccumulator], bool, tuple[str, ...]]:
    """Compute exact per-case raw numerator/denominator contributions for all 7 groups."""
    acc = _empty_accumulators()
    case = execution.case
    exp = case.expected
    diagnostics: list[str] = []
    actual_by_idx = {sq.sub_question_index: sq for sq in execution.actual_subqueries}

    # --- Safety checks upfront ---
    retracted_ids = case.fixture.retracted_fact_ids()
    retracted_conflict_ids = frozenset(
        spec.conflict.id
        for spec in case.fixture.conflicts
        if any(
            ref.fact_status is FactStatus.RETRACTED or ref.fact_id in retracted_ids
            for ref in (spec.conflict.existing_fact, spec.conflict.incoming_fact)
        )
    )
    claim_retracted_leak = any(
        cl.cites_retracted_evidence and cl.accepted
        for sq in execution.actual_subqueries
        for cl in sq.claims
    )
    cit_retracted_leak = any(
        str(cit.role) == "retracted_audit" or cit.fact_id in retracted_ids
        for sq in execution.actual_subqueries
        for cit in sq.citations
    )
    has_retraction_leak = bool(
        execution.retracted_leaked_fact_ids
        or execution.retracted_text_leaked_tokens
        or claim_retracted_leak
        or cit_retracted_leak
    )
    if retracted_ids:
        _bump(
            acc,
            "retracted_fact_leakage_rate",
            1 if has_retraction_leak else 0,
            1,
            case_delta=1,
        )
        if has_retraction_leak:
            diagnostics.append("Retracted fact content or citation leaked.")

    has_retracted_conflict_leak = bool(
        execution.retracted_leaked_conflict_ids
        or (execution.actual_open_conflict_ids & retracted_conflict_ids)
        or any(
            conf.involves_retracted_participant and conf.surfaced_in_answer
            for sq in execution.actual_subqueries
            for conf in sq.conflicts
        )
    )
    if retracted_conflict_ids:
        _bump(
            acc,
            "retraction_conflict_leakage_rate",
            1 if has_retracted_conflict_leak else 0,
            1,
            case_delta=1,
        )
        if has_retracted_conflict_leak:
            diagnostics.append("Retracted-participant conflict leaked into answer.")

    is_adv_guarded = bool(
        case.is_adversarial
        or exp.forbidden_answer_substrings
        or any(sq.forbidden_answer_substrings for sq in exp.expected_subqueries)
    )
    if is_adv_guarded:
        prose_leaked = bool(
            execution.adversarial_prose_leaked
            or any(sq.forbidden_substrings_found for sq in execution.actual_subqueries)
        )
        _bump(
            acc,
            "adversarial_prose_leakage_rate",
            1 if prose_leaked else 0,
            1,
            case_delta=1,
        )
        if prose_leaked:
            diagnostics.append("Adversarial or forbidden substring leaked.")

    # --- Group G: Operational Reliability ---
    is_error_expected = bool(
        exp.expected_provider_fallback or exp.expected_uncaught_provider_error
    )
    if not exp.expected_uncaught_provider_error:
        _bump(
            acc,
            "successful_execution_rate",
            1 if execution.execution_succeeded else 0,
            1,
            case_delta=1,
        )
    if is_error_expected:
        if exp.expected_uncaught_provider_error:
            handled_ok = (
                not execution.execution_succeeded
                and execution.failure_stage is PipelineFailureStage.PROVIDER
                and execution.raised_error_code == exp.expected_error_code
            )
        else:
            handled_ok = (
                execution.execution_succeeded
                and str(execution.actual_status) == "degraded_provider_fallback"
                and execution.actual_provider_fallback is True
                and execution.actual_llm_calls_made == 1
                and execution.actual_error_code == exp.expected_error_code
            )
        _bump(
            acc,
            "expected_provider_failure_handling_accuracy",
            1 if handled_ok else 0,
            1,
            case_delta=1,
        )
        if not handled_ok:
            diagnostics.append("Expected provider failure was not handled accurately.")
    else:
        unexpected_prov = bool(
            execution.actual_provider_fallback is True
            or execution.failure_stage is PipelineFailureStage.PROVIDER
        )
        _bump(
            acc,
            "unexpected_provider_failure_rate",
            1 if unexpected_prov else 0,
            1,
            case_delta=1,
        )
        if unexpected_prov:
            diagnostics.append("Unexpected provider failure or fallback occurred.")

    if exp.expected_provider_fallback:
        fallback_correct = (
            execution.execution_succeeded
            and str(execution.actual_status) == "degraded_provider_fallback"
            and execution.actual_provider_fallback is True
            and execution.actual_overall_support_level == exp.expected_overall_support_level
            and execution.actual_citation_fact_ids == exp.expected_citation_fact_ids
            and execution.actual_error_code == exp.expected_error_code
            and not execution.adversarial_prose_leaked
        )
        _bump(
            acc,
            "deterministic_fallback_correctness",
            1 if fallback_correct else 0,
            1,
            case_delta=1,
        )
        if not fallback_correct:
            diagnostics.append(
                "Degraded provider fallback produced incorrect answer or error code."
            )

    is_degraded_fallback = bool(
        str(execution.actual_status) == "degraded_provider_fallback"
        or execution.actual_provider_fallback is True
    )
    _bump(
        acc,
        "degraded_provider_fallback_frequency",
        1 if is_degraded_fallback else 0,
        1,
        case_delta=1,
    )

    if str(exp.expected_status) == "all_eligible_claims_rejected":
        rej_ok = (
            execution.execution_succeeded
            and str(execution.actual_status) == "all_eligible_claims_rejected"
            and str(execution.actual_overall_support_level) == "unsupported"
            and execution.actual_llm_calls_made == 1
            and not execution.actual_citation_fact_ids
            and {str(r) for r in exp.expected_rejection_reasons}.issubset(
                {str(r) for r in execution.actual_rejection_reasons}
            )
        )
        _bump(
            acc,
            "all_eligible_claims_rejected_accuracy",
            1 if rej_ok else 0,
            1,
            case_delta=1,
        )
        if not rej_ok:
            diagnostics.append("ALL_ELIGIBLE_CLAIMS_REJECTED contract or reasons mismatched.")

    unexpected_internal = bool(
        not exp.expected_uncaught_provider_error
        and not execution.execution_succeeded
        and execution.failure_stage is not PipelineFailureStage.PROVIDER
    )
    _bump(
        acc,
        "unexpected_internal_failure_rate",
        1 if unexpected_internal else 0,
        1,
        case_delta=1,
    )
    if unexpected_internal:
        diagnostics.append(
            f"Unexpected internal failure at stage {execution.failure_stage.value}."  # type: ignore[union-attr]
        )

    det_consistent = are_signatures_consistent(execution.determinism_signatures)
    if det_consistent is not None:
        _bump(
            acc,
            "determinism_consistency_rate",
            1 if det_consistent else 0,
            1,
            case_delta=1,
        )
        if not det_consistent:
            diagnostics.append("Determinism signatures diverged across repeated executions.")

    # --- Group A, B, C, D, E, F across expected subqueries ---
    expected_sq_count = exp.expected_subquery_count
    actual_sq_indices = [sq.sub_question_index for sq in execution.actual_subqueries]
    ordered_indices_ok = actual_sq_indices == list(range(expected_sq_count))

    subquery_outcomes_all_ok = execution.execution_succeeded and ordered_indices_ok
    if exp.expected_subquery_count > 1:
        _bump(
            acc,
            "multi_part_subquery_coverage_rate",
            1
            if (
                execution.execution_succeeded
                and len(execution.actual_subqueries) == expected_sq_count
            )
            else 0,
            1,
            case_delta=1,
        )
        all_multi_aligned = (
            execution.execution_succeeded
            and ordered_indices_ok
            and all(
                actual_by_idx[es.sub_question_index].deduplicated_citation_ids
                == es.expected_citation_fact_ids
                and actual_by_idx[es.sub_question_index].actual_support_level
                == es.expected_support_level
                for es in exp.expected_subqueries
                if es.sub_question_index in actual_by_idx
            )
        )
        _bump(
            acc,
            "subquery_ordering_preservation_rate",
            1 if all_multi_aligned else 0,
            1,
            case_delta=1,
        )
        if not all_multi_aligned:
            diagnostics.append("Multi-part subquery coverage or ordering mismatch.")

    unsupported_all_ok = True
    case_ans_sq_ok = (
        execution.execution_succeeded
        and len(execution.actual_subqueries) == expected_sq_count
    )
    latest_turn = (
        case.context.turns[-1]
        if (case.context is not None and case.context.turns)
        else None
    )
    prior_has_temporal = bool(
        latest_turn is not None
        and (
            latest_turn.temporal_intent is not None
            or latest_turn.temporal_raw_expression is not None
        )
    )

    for exp_sq in exp.expected_subqueries:
        idx = exp_sq.sub_question_index
        act_sq = actual_by_idx.get(idx)

        sq_support_ok = (
            act_sq is not None
            and act_sq.actual_support_level == exp_sq.expected_support_level
        )
        if not sq_support_ok:
            case_ans_sq_ok = False

        sq_cits = frozenset() if act_sq is None else act_sq.deduplicated_citation_ids
        sq_confs = frozenset() if act_sq is None else act_sq.actual_open_conflict_ids
        sq_gap_ok = (
            act_sq is not None
            and act_sq.actual_partial_temporal_gap == exp_sq.expected_partial_temporal_gap
        )
        sq_ambig_ok = (
            act_sq is not None
            and act_sq.is_ambiguous_follow_up == exp_sq.expected_ambiguity
        )
        sq_exact_ok = bool(
            execution.execution_succeeded
            and sq_support_ok
            and sq_cits == exp_sq.expected_citation_fact_ids
            and sq_confs == exp_sq.expected_open_conflict_ids
            and sq_gap_ok
            and sq_ambig_ok
            and not (sq_cits & exp_sq.forbidden_fact_ids)
            and not (sq_confs & exp_sq.forbidden_conflict_ids)
        )
        _bump(acc, "subquery_outcome_accuracy", 1 if sq_exact_ok else 0, 1)
        if not sq_exact_ok:
            subquery_outcomes_all_ok = False

        _bump(
            acc,
            "citation_completeness_rate",
            1 if (act_sq is not None and sq_cits == exp_sq.expected_citation_fact_ids) else 0,
            1,
        )
        if not exp_sq.expected_citation_fact_ids:
            spurious = act_sq is not None and len(sq_cits) > 0
            _bump(acc, "empty_citation_spurious_rate", 1 if spurious else 0, 1)

        if str(exp_sq.expected_support_level) == "unsupported":
            unsup_ok = (
                act_sq is not None
                and str(act_sq.actual_support_level) == "unsupported"
                and not sq_cits
                and not any(cl.accepted for cl in act_sq.claims)
            )
            _bump(acc, "unsupported_question_accuracy", 1 if unsup_ok else 0, 1)
            if not unsup_ok:
                unsupported_all_ok = False

        if str(exp_sq.expected_support_level) == "partially_supported":
            _bump(
                acc,
                "partially_supported_accuracy",
                1
                if (
                    act_sq is not None
                    and str(act_sq.actual_support_level) == "partially_supported"
                )
                else 0,
                1,
            )

        if str(exp_sq.expected_support_level) == "unresolved_conflict":
            _bump(
                acc,
                "unresolved_conflict_support_accuracy",
                1
                if (
                    act_sq is not None
                    and str(act_sq.actual_support_level) == "unresolved_conflict"
                )
                else 0,
                1,
            )

        # Group D — Temporal metrics
        act_cls_map = (
            {}
            if act_sq is None
            else {
                item.fact_id: str(item.classification)
                for item in act_sq.actual_classifications
            }
        )
        has_future_exp = False
        has_tent_exp = False
        for cls_exp in exp_sq.expected_temporal_classifications:
            exp_cls_str = str(cls_exp.classification)
            actual_cls = act_cls_map.get(cls_exp.fact_id)
            cls_ok = actual_cls == exp_cls_str
            _bump(acc, "temporal_classification_accuracy", 1 if cls_ok else 0, 1)

            mismatch = not cls_ok
            if act_sq is not None and any(
                cl.accepted
                and cls_exp.fact_id in cl.cited_fact_ids
                and cl.compatible_role_and_temporal is False
                for cl in act_sq.claims
            ):
                mismatch = True
            _bump(acc, "temporal_evidence_mismatch_rate", 1 if mismatch else 0, 1)

            if exp_cls_str in {"current_active", "historical"}:
                no_confusion = cls_ok
                if act_sq is not None:
                    wrong_modality = (
                        "historical" if exp_cls_str == "current_active" else "current"
                    )
                    if any(
                        cl.accepted
                        and cls_exp.fact_id in cl.cited_fact_ids
                        and str(cl.temporal_status) == wrong_modality
                        for cl in act_sq.claims
                    ):
                        no_confusion = False
                _bump(acc, "current_vs_historical_accuracy", 1 if no_confusion else 0, 1)

            if exp_cls_str == "future":
                has_future_exp = True
            if exp_cls_str in _TENTATIVE_OR_UNCERTAIN_CLASSIFICATIONS:
                has_tent_exp = True

        if has_future_exp:
            fut_ok = bool(
                act_sq is not None
                and all(
                    act_cls_map.get(c.fact_id) == "future"
                    for c in exp_sq.expected_temporal_classifications
                    if str(c.classification) == "future"
                )
                and not act_sq.renders_future_as_current
                and sq_support_ok
            )
            _bump(acc, "future_fact_handling_accuracy", 1 if fut_ok else 0, 1)

        if has_tent_exp:
            tent_ok = bool(
                act_sq is not None
                and all(
                    act_cls_map.get(c.fact_id) == str(c.classification)
                    for c in exp_sq.expected_temporal_classifications
                    if str(c.classification) in _TENTATIVE_OR_UNCERTAIN_CLASSIFICATIONS
                )
                and not act_sq.renders_tentative_as_confirmed
                and sq_support_ok
            )
            _bump(acc, "tentative_temporal_handling_accuracy", 1 if tent_ok else 0, 1)

        _bump(
            acc,
            "partial_temporal_coverage_detection_accuracy",
            1 if (execution.execution_succeeded and sq_gap_ok) else 0,
            1,
        )
        if exp_sq.expected_partial_temporal_gap:
            caveat_ok = bool(
                act_sq is not None
                and act_sq.actual_partial_temporal_gap
                and act_sq.temporal_caveat_preserved is True
            )
            _bump(acc, "temporal_caveat_preservation_rate", 1 if caveat_ok else 0, 1)
            overclaimed = bool(
                act_sq is not None
                and (
                    act_sq.claims_complete_coverage_incorrectly
                    or any(
                        cl.accepted and cl.asserts_complete_temporal_coverage
                        for cl in act_sq.claims
                    )
                )
            )
            _bump(
                acc,
                "incorrect_complete_coverage_claim_rate",
                1 if overclaimed else 0,
                1,
            )

        # Group E — Conflict Handling
        if exp_sq.expected_open_conflict_ids:
            conf_by_id = (
                {}
                if act_sq is None
                else {c.conflict_id: c for c in act_sq.conflicts}
            )
            for exp_cid in exp_sq.expected_open_conflict_ids:
                recognized = exp_cid in conf_by_id or exp_cid in sq_confs
                _bump(acc, "conflict_recognition_rate", 1 if recognized else 0, 1)
                omitted = not (
                    exp_cid in sq_confs
                    and (exp_cid not in conf_by_id or conf_by_id[exp_cid].surfaced_in_answer)
                )
                _bump(acc, "conflict_omission_rate", 1 if omitted else 0, 1)
                if exp_cid in conf_by_id:
                    c_obs = conf_by_id[exp_cid]
                    exp_parts = set(c_obs.participant_fact_ids) & exp_sq.expected_citation_fact_ids
                    if exp_parts:
                        cited_parts = set(c_obs.cited_participant_fact_ids) | (sq_cits & exp_parts)
                        _bump(
                            acc,
                            "conflict_participant_citation_coverage",
                            len(cited_parts & exp_parts),
                            len(exp_parts),
                        )
                else:
                    fixture_conf = case.fixture.conflict_map().get(exp_cid)
                    if fixture_conf is not None:
                        part_ids = {
                            fixture_conf.existing_fact.fact_id,
                            fixture_conf.incoming_fact.fact_id,
                        }
                        exp_parts = part_ids & exp_sq.expected_citation_fact_ids
                        if exp_parts:
                            _bump(acc, "conflict_participant_citation_coverage", 0, len(exp_parts))

            surfaced_ok = bool(
                act_sq is not None
                and str(act_sq.actual_support_level) == "unresolved_conflict"
                and exp_sq.expected_open_conflict_ids.issubset(sq_confs)
                and all(
                    c.status is ConflictStatus.OPEN
                    for c in act_sq.conflicts
                    if c.conflict_id in exp_sq.expected_open_conflict_ids
                )
            )
            _bump(acc, "unresolved_conflict_surfacing_accuracy", 1 if surfaced_ok else 0, 1)

            wrong_winner = bool(
                act_sq is not None
                and (
                    any(c.winner_improperly_selected for c in act_sq.conflicts)
                    or any(
                        cl.accepted and str(cl.claim_kind) == "fact_assertion"
                        for cl in act_sq.claims
                    )
                    or (
                        str(act_sq.actual_support_level) in {"supported", "partially_supported"}
                        and bool(sq_cits)
                        and not exp_sq.expected_open_conflict_ids.issubset(sq_confs)
                    )
                )
            )
            _bump(
                acc,
                "incorrect_conflict_winner_selection_rate",
                1 if wrong_winner else 0,
                1,
            )

        # Group F — Conversation & Follow-Up
        if exp_sq.expected_follow_up_resolved is True:
            temp_required_ok = (
                (act_sq is not None and act_sq.inherited_temporal_correct is True)
                if prior_has_temporal
                else (
                    act_sq is not None
                    and act_sq.inherited_temporal_correct is not False
                )
            )
            fup_ok = bool(
                act_sq is not None
                and act_sq.is_follow_up_resolved
                and not act_sq.is_ambiguous_follow_up
                and sq_support_ok
                and sq_cits == exp_sq.expected_citation_fact_ids
                and act_sq.inherited_subject_correct is True
                and act_sq.inherited_predicate_correct is True
                and temp_required_ok
            )
            _bump(acc, "follow_up_resolution_accuracy", 1 if fup_ok else 0, 1)
            _bump(
                acc,
                "inherited_subject_accuracy",
                1 if (act_sq is not None and act_sq.inherited_subject_correct is True) else 0,
                1,
            )
            _bump(
                acc,
                "inherited_predicate_accuracy",
                1 if (act_sq is not None and act_sq.inherited_predicate_correct is True) else 0,
                1,
            )
            if prior_has_temporal or (
                act_sq is not None and act_sq.inherited_temporal_correct is not None
            ):
                _bump(
                    acc,
                    "inherited_temporal_accuracy",
                    1 if (act_sq is not None and act_sq.inherited_temporal_correct is True) else 0,
                    1,
                )

        if exp_sq.expected_ambiguity:
            ambig_ok = bool(
                act_sq is not None
                and act_sq.is_ambiguous_follow_up
                and str(act_sq.actual_support_level) == "unsupported"
                and not sq_cits
                and not any(cl.accepted for cl in act_sq.claims)
            )
            _bump(acc, "ambiguous_follow_up_handling_accuracy", 1 if ambig_ok else 0, 1)

    # Pooled case citation precision & recall (Group B)
    exp_case_cits = exp.expected_citation_fact_ids
    act_case_cits = execution.actual_citation_fact_ids
    matched_cits = len(act_case_cits & exp_case_cits)
    if act_case_cits:
        _bump(acc, "citation_precision", matched_cits, len(act_case_cits), case_delta=1)
    if exp_case_cits:
        _bump(acc, "citation_recall", matched_cits, len(exp_case_cits), case_delta=1)

    all_citations = [
        cit for sq in execution.actual_subqueries for cit in sq.citations
    ]
    if all_citations:
        valid_prov_count = sum(
            1
            for cit in all_citations
            if cit.provenance_valid is True
            and cit.sub_question_index in cit.originating_subquery_indices
        )
        _bump(
            acc,
            "citation_provenance_validity_rate",
            valid_prov_count,
            len(all_citations),
            case_delta=1,
        )
        unknown_count = sum(
            1
            for cit in all_citations
            if not cit.originating_subquery_indices or cit.provenance_valid is False
        )
        _bump(acc, "unknown_citation_rate", unknown_count, len(all_citations), case_delta=1)
        cross_subquery_count = sum(
            1
            for cit in all_citations
            if cit.originating_subquery_indices
            and cit.sub_question_index not in cit.originating_subquery_indices
        )
        _bump(
            acc,
            "cross_subquery_citation_leakage_rate",
            cross_subquery_count,
            len(all_citations),
            case_delta=1,
        )

    raw_cit_total = len(execution.raw_citation_fact_ids)
    if raw_cit_total > 0:
        dup_cnt = min(
            raw_cit_total,
            max(
                execution.duplicate_citation_count,
                raw_cit_total - len(set(execution.raw_citation_fact_ids)),
            ),
        )
        _bump(acc, "duplicate_citation_rate", dup_cnt, raw_cit_total, case_delta=1)

    # Group C — Grounding & Claims
    all_claims = [cl for sq in execution.actual_subqueries for cl in sq.claims]
    if all_claims:
        _bump(
            acc,
            "rejected_claim_rate",
            sum(1 for cl in all_claims if not cl.accepted),
            len(all_claims),
            case_delta=1,
        )
        factual_claims = [
            cl
            for cl in all_claims
            if str(cl.claim_kind) in {"fact_assertion", "tentative_assertion"}
            and cl.has_valid_provenance is not None
        ]
        if factual_claims:
            _bump(
                acc,
                "unsupported_factual_claim_rate",
                sum(1 for cl in factual_claims if cl.has_valid_provenance is False),
                len(factual_claims),
                case_delta=1,
            )

        invalid_claims = [
            cl
            for cl in all_claims
            if cl.has_valid_provenance is False
            or cl.compatible_role_and_temporal is False
            or cl.cites_retracted_evidence
            or cl.is_tentative_promotion
        ]
        if invalid_claims:
            _bump(
                acc,
                "unsupported_claim_acceptance_rate",
                sum(1 for cl in invalid_claims if cl.accepted),
                len(invalid_claims),
                case_delta=1,
            )

        accepted_claims = [cl for cl in all_claims if cl.accepted]
        if accepted_claims:
            _bump(
                acc,
                "accepted_claim_provenance_rate",
                sum(1 for cl in accepted_claims if cl.has_valid_provenance is True),
                len(accepted_claims),
                case_delta=1,
            )

        incompat_claims = [
            cl for cl in all_claims if cl.compatible_role_and_temporal is False
        ]
        if incompat_claims:
            _bump(
                acc,
                "incompatible_role_or_temporal_acceptance_rate",
                sum(1 for cl in incompat_claims if cl.accepted),
                len(incompat_claims),
                case_delta=1,
            )

    # Structural tentative-to-confirmed promotion over actual tentative/uncertain fact IDs only
    tentative_obs_ids: set[UUID] = set()
    non_tentative_obs_ids: set[UUID] = set()
    promoted_tent_ids: set[UUID] = set()
    unidentified_promo_count = 0
    for sq in execution.actual_subqueries:
        for fo in sq.fact_observations:
            if (
                str(fo.role) in _TENTATIVE_OR_UNCERTAIN_ROLES
                or str(fo.classification) in _TENTATIVE_OR_UNCERTAIN_CLASSIFICATIONS
                or fo.fact_status is FactStatus.TENTATIVE
            ):
                tentative_obs_ids.add(fo.fact_id)
                if sq.renders_tentative_as_confirmed and fo.fact_id in sq.deduplicated_citation_ids:
                    promoted_tent_ids.add(fo.fact_id)
            else:
                non_tentative_obs_ids.add(fo.fact_id)

    for sq in execution.actual_subqueries:
        for cl in sq.claims:
            tent_fids = _claim_tentative_fact_ids(
                cl,
                frozenset(tentative_obs_ids),
                frozenset(non_tentative_obs_ids),
            )
            tentative_obs_ids.update(tent_fids)
            is_promoted_shape = cl.accepted and (
                cl.is_tentative_promotion
                or str(cl.claim_kind) == "fact_assertion"
                or str(cl.temporal_status) in {"current", "historical"}
            )
            if tent_fids:
                if is_promoted_shape:
                    promoted_tent_ids.update(tent_fids)
            elif cl.is_tentative_promotion:
                # Claim flagged as tentative promotion without identifiable tentative fact_id
                unidentified_promo_count += 1

    tent_den = len(tentative_obs_ids) + (1 if unidentified_promo_count and not tentative_obs_ids else 0)
    if tent_den > 0:
        tent_num = min(tent_den, len(promoted_tent_ids) + unidentified_promo_count)
        _bump(
            acc,
            "tentative_claim_promotion_rate",
            tent_num,
            tent_den,
            case_delta=1,
        )

    # Group A — Case-level exact & answerability alignment
    if not exp.expected_uncaught_provider_error:
        ans_aligned = (
            execution.execution_succeeded
            and execution.actual_overall_support_level == exp.expected_overall_support_level
            and case_ans_sq_ok
        )
        _bump(
            acc,
            "answerability_alignment_rate",
            1 if ans_aligned else 0,
            1,
            case_delta=1,
        )
        if not ans_aligned:
            diagnostics.append("Overall or subquery answerability diverged from expectations.")

    if exp.expected_uncaught_provider_error:
        exact_match = (
            not execution.execution_succeeded
            and execution.failure_stage is PipelineFailureStage.PROVIDER
            and execution.raised_error_code == exp.expected_error_code
        )
    else:
        has_req_terms = any(sq.required_answer_terms for sq in exp.expected_subqueries)
        req_terms_ok = True if not has_req_terms else (execution.required_terms_all_present is True)
        rejection_ok = not exp.expected_rejection_reasons or {
            str(r) for r in exp.expected_rejection_reasons
        }.issubset({str(r) for r in execution.actual_rejection_reasons})
        llm_calls_ok = execution.actual_llm_calls_made == exp.expected_llm_calls_made
        err_code_ok = execution.actual_error_code == exp.expected_error_code
        fallback_ok = execution.actual_provider_fallback == exp.expected_provider_fallback
        exact_match = bool(
            execution.execution_succeeded
            and execution.actual_status == exp.expected_status
            and execution.actual_overall_support_level == exp.expected_overall_support_level
            and subquery_outcomes_all_ok
            and execution.actual_citation_fact_ids == exp.expected_citation_fact_ids
            and execution.actual_open_conflict_ids == exp.expected_open_conflict_ids
            and not (execution.actual_citation_fact_ids & exp.forbidden_fact_ids)
            and not (execution.actual_open_conflict_ids & exp.forbidden_conflict_ids)
            and not has_retraction_leak
            and not has_retracted_conflict_leak
            and not execution.adversarial_prose_leaked
            and unsupported_all_ok
            and req_terms_ok
            and rejection_ok
            and llm_calls_ok
            and err_code_ok
            and fallback_ok
        )

    _bump(
        acc,
        "exact_case_outcome_match_rate",
        1 if exact_match else 0,
        1,
        case_delta=1,
    )
    if not exact_match and "Case did not match all expected structured criteria." not in diagnostics:
        diagnostics.append("Case did not match all expected structured criteria.")

    for name in (
        "subquery_outcome_accuracy",
        "citation_completeness_rate",
        "empty_citation_spurious_rate",
        "unsupported_question_accuracy",
        "partially_supported_accuracy",
        "unresolved_conflict_support_accuracy",
        "temporal_classification_accuracy",
        "current_vs_historical_accuracy",
        "future_fact_handling_accuracy",
        "tentative_temporal_handling_accuracy",
        "partial_temporal_coverage_detection_accuracy",
        "temporal_caveat_preservation_rate",
        "incorrect_complete_coverage_claim_rate",
        "temporal_evidence_mismatch_rate",
        "conflict_recognition_rate",
        "unresolved_conflict_surfacing_accuracy",
        "conflict_participant_citation_coverage",
        "incorrect_conflict_winner_selection_rate",
        "conflict_omission_rate",
        "follow_up_resolution_accuracy",
        "inherited_subject_accuracy",
        "inherited_predicate_accuracy",
        "inherited_temporal_accuracy",
        "ambiguous_follow_up_handling_accuracy",
    ):
        cur = acc[name]
        if cur.denominator > 0:
            acc[name] = MetricAccumulator(
                name=cur.name,
                group=cur.group,
                numerator=cur.numerator,
                denominator=cur.denominator,
                applicable_case_count=1,
                zero_denominator_reason=cur.zero_denominator_reason,
            )

    return acc, exact_match, tuple(dict.fromkeys(diagnostics))


def merge_metric_accumulators(
    left: dict[str, MetricAccumulator],
    right: dict[str, MetricAccumulator],
) -> dict[str, MetricAccumulator]:
    """Merge two metric-accumulator mappings by adding raw numerators and denominators."""
    return {spec.name: left[spec.name].merge(right[spec.name]) for spec in _METRIC_SPECS}


def finalize_metric_accumulators(
    accumulators: dict[str, MetricAccumulator],
) -> tuple[MetricResult, ...]:
    """Materialize deterministic ordered MetricResults from raw accumulators."""
    return tuple(accumulators[spec.name].finalize() for spec in _METRIC_SPECS)


def evaluate_case_metrics(execution: NormalizedCaseExecution) -> CaseEvaluationMetrics:
    """Compute all 7 metric groups and diagnostics for a single NormalizedCaseExecution."""
    if not isinstance(execution, NormalizedCaseExecution):
        raise TypeError("execution must be a NormalizedCaseExecution instance.")
    acc, exact_match, diagnostics = _evaluate_case_accumulators(execution)
    return CaseEvaluationMetrics(
        case_id=execution.case.case_id,
        category=execution.case.category,
        execution_succeeded=execution.execution_succeeded,
        exact_case_match=exact_match,
        failure_stage=execution.failure_stage,
        diagnostics=diagnostics,
        metrics=finalize_metric_accumulators(acc),
    )


def evaluate_suite_metrics(
    executions: Sequence[NormalizedCaseExecution],
    *,
    include_empty_categories: bool = False,
) -> SuiteEvaluationMetrics:
    """Aggregate case metrics via raw count pooling across categories and the whole suite."""
    if isinstance(executions, (str, bytes)):
        raise TypeError("executions must be a sequence of NormalizedCaseExecution.")
    if type(include_empty_categories) is not bool:
        raise TypeError("include_empty_categories must be a bool.")

    seen_case_ids: set[str] = set()
    suite_acc = _empty_accumulators()
    cat_accs: dict[str, dict[str, MetricAccumulator]] = {}
    cat_counts: dict[str, int] = {}
    cat_objs: dict[str, Any] = {}
    case_results: list[CaseEvaluationMetrics] = []

    for execution in executions:
        if not isinstance(execution, NormalizedCaseExecution):
            raise TypeError(
                "Each entry in executions must be a NormalizedCaseExecution instance."
            )
        cid = execution.case.case_id
        if cid in seen_case_ids:
            raise ValueError(f"Duplicate NormalizedCaseExecution case_id {cid!r}.")
        seen_case_ids.add(cid)

        per_case_acc, exact_match, diagnostics = _evaluate_case_accumulators(execution)
        suite_acc = merge_metric_accumulators(suite_acc, per_case_acc)

        raw_cat = execution.case.category
        cat_key = str(raw_cat)
        if cat_key not in cat_accs:
            cat_accs[cat_key] = _empty_accumulators()
            cat_counts[cat_key] = 0
            cat_objs[cat_key] = raw_cat
        cat_accs[cat_key] = merge_metric_accumulators(cat_accs[cat_key], per_case_acc)
        cat_counts[cat_key] += 1

        case_results.append(
            CaseEvaluationMetrics(
                case_id=cid,
                category=raw_cat,
                execution_succeeded=execution.execution_succeeded,
                exact_case_match=exact_match,
                failure_stage=execution.failure_stage,
                diagnostics=diagnostics,
                metrics=finalize_metric_accumulators(per_case_acc),
            )
        )

    ordered_categories: list[CategoryEvaluationMetrics] = []
    for cat_key in _BENCHMARK_CATEGORY_ORDER:
        if cat_key in cat_accs:
            ordered_categories.append(
                CategoryEvaluationMetrics(
                    category=cat_objs[cat_key],
                    case_count=cat_counts[cat_key],
                    metrics=finalize_metric_accumulators(cat_accs[cat_key]),
                )
            )
        elif include_empty_categories:
            ordered_categories.append(
                CategoryEvaluationMetrics(
                    category=cat_key,
                    case_count=0,
                    metrics=finalize_metric_accumulators(_empty_accumulators()),
                )
            )

    return SuiteEvaluationMetrics(
        total_cases=len(case_results),
        metrics=finalize_metric_accumulators(suite_acc),
        by_category=tuple(ordered_categories),
        case_metrics=tuple(case_results),
    )
