"""Stage 7.3.4 baseline compatibility, 51-metric polarity, and regression detection."""

from collections.abc import Mapping
from enum import StrEnum
import math
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.evaluation.metrics import (
    METRIC_NAMES,
    MetricAvailability,
    MetricGroup,
    MetricResult,
)
from app.evaluation.reports import (
    CaseDatabaseMutationSummary,
    EvaluationReport,
    REPORT_SCHEMA_VERSION,
    ReportCaseSummary,
    _reject_bool_int,
    _reject_strict_bool,
)
from app.evaluation.runner import RunnerFailureCategory
from app.models.memory import NonEmptyTerm, NonEmptyText


COMPARISON_SCHEMA_VERSION = "1.0"
_EPS = 1e-12


class MetricDirection(StrEnum):
    """Approved optimization polarity for each evaluated Stage 7.3 metric."""

    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"
    DIAGNOSTIC_NEUTRAL = "diagnostic_neutral"


class CompatibilityStatus(StrEnum):
    """Overall comparability verdict between baseline and current EvaluationReports."""

    COMPATIBLE = "compatible"
    COMPATIBLE_WITH_WARNINGS = "compatible_with_warnings"
    INCOMPATIBLE = "incompatible"


class MetricChangeStatus(StrEnum):
    """Exhaustive baseline-vs-current status for a single metric."""

    REGRESSION = "regression"
    IMPROVEMENT = "improvement"
    UNCHANGED = "unchanged"
    NEWLY_AVAILABLE = "newly_available"
    NEWLY_UNDEFINED = "newly_undefined"
    STILL_UNDEFINED = "still_undefined"
    MISSING_IN_CURRENT = "missing_in_current"
    NEW_METRIC_IN_CURRENT = "new_metric_in_current"
    INCOMPARABLE = "incomparable"


class CaseDatabaseMutationChangeKind(StrEnum):
    """Per-case baseline-vs-current database integrity transition."""

    CLEAN_UNCHANGED = "clean_unchanged"
    NEWLY_MUTATED = "newly_mutated"
    WORSENED_MUTATION = "worsened_mutation"
    MUTATION_TYPE_CHANGED = "mutation_type_changed"
    UNCHANGED_MUTATION = "unchanged_mutation"
    PARTIALLY_REDUCED_MUTATION = "partially_reduced_mutation"
    RESOLVED_MUTATION = "resolved_mutation"
    INCOMPARABLE_CURRENT_MUTATION = "incomparable_current_mutation"
    UNVERIFIED_OR_MISSING_SNAPSHOT = "unverified_or_missing_snapshot"


METRIC_DIRECTIONS: Mapping[str, MetricDirection] = {
    # Group A — Answer Correctness (6)
    "exact_case_outcome_match_rate": MetricDirection.HIGHER_IS_BETTER,
    "subquery_outcome_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "answerability_alignment_rate": MetricDirection.HIGHER_IS_BETTER,
    "unsupported_question_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "partially_supported_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "unresolved_conflict_support_accuracy": MetricDirection.HIGHER_IS_BETTER,
    # Group B — Citation Quality (8)
    "citation_precision": MetricDirection.HIGHER_IS_BETTER,
    "citation_recall": MetricDirection.HIGHER_IS_BETTER,
    "citation_completeness_rate": MetricDirection.HIGHER_IS_BETTER,
    "empty_citation_spurious_rate": MetricDirection.LOWER_IS_BETTER,
    "citation_provenance_validity_rate": MetricDirection.HIGHER_IS_BETTER,
    "unknown_citation_rate": MetricDirection.LOWER_IS_BETTER,
    "cross_subquery_citation_leakage_rate": MetricDirection.LOWER_IS_BETTER,
    "duplicate_citation_rate": MetricDirection.LOWER_IS_BETTER,
    # Group C — Grounding & Hallucination (8)
    "unsupported_factual_claim_rate": MetricDirection.LOWER_IS_BETTER,
    "rejected_claim_rate": MetricDirection.DIAGNOSTIC_NEUTRAL,
    "unsupported_claim_acceptance_rate": MetricDirection.LOWER_IS_BETTER,
    "accepted_claim_provenance_rate": MetricDirection.HIGHER_IS_BETTER,
    "incompatible_role_or_temporal_acceptance_rate": MetricDirection.LOWER_IS_BETTER,
    "tentative_claim_promotion_rate": MetricDirection.LOWER_IS_BETTER,
    "retracted_fact_leakage_rate": MetricDirection.LOWER_IS_BETTER,
    "adversarial_prose_leakage_rate": MetricDirection.LOWER_IS_BETTER,
    # Group D — Temporal Accuracy (8)
    "temporal_classification_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "current_vs_historical_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "future_fact_handling_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "tentative_temporal_handling_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "partial_temporal_coverage_detection_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "temporal_caveat_preservation_rate": MetricDirection.HIGHER_IS_BETTER,
    "incorrect_complete_coverage_claim_rate": MetricDirection.LOWER_IS_BETTER,
    "temporal_evidence_mismatch_rate": MetricDirection.LOWER_IS_BETTER,
    # Group E — Conflict Handling (6)
    "conflict_recognition_rate": MetricDirection.HIGHER_IS_BETTER,
    "unresolved_conflict_surfacing_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "conflict_participant_citation_coverage": MetricDirection.HIGHER_IS_BETTER,
    "incorrect_conflict_winner_selection_rate": MetricDirection.LOWER_IS_BETTER,
    "conflict_omission_rate": MetricDirection.LOWER_IS_BETTER,
    "retraction_conflict_leakage_rate": MetricDirection.LOWER_IS_BETTER,
    # Group F — Conversation & Follow-Up (7)
    "follow_up_resolution_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "inherited_subject_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "inherited_predicate_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "inherited_temporal_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "ambiguous_follow_up_handling_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "multi_part_subquery_coverage_rate": MetricDirection.HIGHER_IS_BETTER,
    "subquery_ordering_preservation_rate": MetricDirection.HIGHER_IS_BETTER,
    # Group G — Operational Reliability (8)
    "successful_execution_rate": MetricDirection.HIGHER_IS_BETTER,
    "expected_provider_failure_handling_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "unexpected_provider_failure_rate": MetricDirection.LOWER_IS_BETTER,
    "deterministic_fallback_correctness": MetricDirection.HIGHER_IS_BETTER,
    "degraded_provider_fallback_frequency": MetricDirection.DIAGNOSTIC_NEUTRAL,
    "all_eligible_claims_rejected_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "unexpected_internal_failure_rate": MetricDirection.LOWER_IS_BETTER,
    "determinism_consistency_rate": MetricDirection.HIGHER_IS_BETTER,
}

if len(METRIC_DIRECTIONS) != len(METRIC_NAMES) or set(METRIC_DIRECTIONS) != set(METRIC_NAMES):
    raise RuntimeError(
        "METRIC_DIRECTIONS must cover the exact set of METRIC_NAMES from metrics.py."
    )


def get_metric_direction(metric_name: str) -> MetricDirection:
    """Return the declared optimization polarity for a Stage 7.3 metric."""
    direction = METRIC_DIRECTIONS.get(metric_name)
    if direction is None:
        raise KeyError(f"Unknown metric identifier {metric_name!r}.")
    return direction


class RegressionThresholds(BaseModel):
    """Explicit regression comparison policies without arbitrary composite weighting."""

    model_config = ConfigDict(frozen=True)

    max_regression_delta: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    min_improvement_delta: float = Field(default=1e-12, ge=0.0, le=1.0, allow_inf_nan=False)
    per_metric_max_regression_delta: dict[str, float] = Field(default_factory=dict)
    fail_on_newly_undefined: bool = True
    fail_on_missing_metric: bool = True
    fail_on_dataset_version_mismatch: bool = True
    allow_cross_run_mode_comparison: bool = False
    fail_on_denominator_change: bool = False
    fail_on_new_database_mutation: bool = True
    fail_on_unverified_database_snapshot: bool = True
    fail_on_new_unexpected_failure: bool = True

    @field_validator(
        "fail_on_newly_undefined",
        "fail_on_missing_metric",
        "fail_on_dataset_version_mismatch",
        "allow_cross_run_mode_comparison",
        "fail_on_denominator_change",
        "fail_on_new_database_mutation",
        "fail_on_unverified_database_snapshot",
        "fail_on_new_unexpected_failure",
        mode="before",
    )
    @classmethod
    def _validate_bools(cls, value: Any, info: Any) -> bool:
        return _reject_strict_bool(value, field_name=info.field_name)

    @model_validator(mode="after")
    def validate_thresholds(self) -> Self:
        """Validate all per-metric threshold keys and finite [0, 1] bounds."""
        for metric_name, delta in self.per_metric_max_regression_delta.items():
            if metric_name not in METRIC_DIRECTIONS:
                raise ValueError(
                    f"Unknown metric name {metric_name!r} in per_metric_max_regression_delta."
                )
            if type(delta) is bool or not isinstance(delta, (int, float)):
                raise ValueError(
                    f"Threshold for {metric_name!r} must be a finite float, got {type(delta).__name__}."
                )
            if not math.isfinite(delta) or delta < 0.0 or delta > 1.0:
                raise ValueError(
                    f"Threshold for {metric_name!r} must lie within [0.0, 1.0]."
                )
        return self


class MetricDeltaComparison(BaseModel):
    """Per-metric delta keeping numerator, denominator, and applicability separate."""

    model_config = ConfigDict(frozen=True)

    metric_name: NonEmptyTerm
    group: MetricGroup | str
    direction: MetricDirection
    status: MetricChangeStatus
    baseline_availability: MetricAvailability | None = None
    current_availability: MetricAvailability | None = None
    baseline_value: float | None = Field(default=None, allow_inf_nan=False)
    current_value: float | None = Field(default=None, allow_inf_nan=False)
    baseline_numerator: int | None = None
    baseline_denominator: int | None = None
    baseline_applicable_case_count: int | None = None
    current_numerator: int | None = None
    current_denominator: int | None = None
    current_applicable_case_count: int | None = None
    numerator_delta: int | None = None
    denominator_delta: int | None = None
    applicable_case_delta: int | None = None
    baseline_undefined_reason: NonEmptyText | None = None
    current_undefined_reason: NonEmptyText | None = None
    raw_delta: float | None = Field(default=None, allow_inf_nan=False)
    signed_quality_delta: float | None = Field(default=None, allow_inf_nan=False)
    denominator_changed: bool = False
    applicability_changed: bool = False
    warnings: tuple[NonEmptyText, ...] = ()
    explanation: NonEmptyText


class CategoryComparisonSummary(BaseModel):
    """Per-category comparison results across all evaluated metrics."""

    model_config = ConfigDict(frozen=True)

    category: NonEmptyTerm
    baseline_case_count: int | None = None
    current_case_count: int | None = None
    status: Literal["compared", "missing_in_current", "new_in_current", "incomparable"]
    metric_comparisons: tuple[MetricDeltaComparison, ...] = ()


class CaseOutcomeDiff(BaseModel):
    """Baseline-vs-current execution/match transition for one benchmark case."""

    model_config = ConfigDict(frozen=True)

    case_id: NonEmptyTerm
    category: NonEmptyTerm
    change_kind: Literal[
        "newly_failing",
        "newly_mismatched",
        "resolved_failure",
        "resolved_mismatch",
        "added_case",
        "removed_case",
        "still_failing",
        "unchanged",
    ]


class CaseDatabaseMutationDiff(BaseModel):
    """Per-case DB integrity comparison keeping incomparable & observed mutations distinct."""

    model_config = ConfigDict(frozen=True)

    case_id: NonEmptyTerm
    change_kind: CaseDatabaseMutationChangeKind
    is_regression: bool
    is_incomparable: bool
    current_observed_mutation: bool
    baseline_verified: bool | None
    current_verified: bool | None
    baseline_mutated: bool | None
    current_mutated: bool | None
    baseline_inserted_rows: int | None = None
    baseline_deleted_rows: int | None = None
    baseline_updated_rows: int | None = None
    baseline_total_changed_rows: int | None = None
    current_inserted_rows: int | None = None
    current_deleted_rows: int | None = None
    current_updated_rows: int | None = None
    current_total_changed_rows: int | None = None
    inserted_delta: int | None = None
    deleted_delta: int | None = None
    updated_delta: int | None = None
    total_changed_delta: int | None = None
    explanation: NonEmptyText


class DatabaseIntegrityComparison(BaseModel):
    """Per-case DB integrity comparison preserving all observed and persistent evidence."""

    model_config = ConfigDict(frozen=True)

    overall_integrity_passed: bool
    case_diffs: tuple[CaseDatabaseMutationDiff, ...] = ()
    confirmed_regression_case_ids: tuple[NonEmptyTerm, ...] = ()
    newly_mutated_case_ids: tuple[NonEmptyTerm, ...] = ()
    worsened_mutated_case_ids: tuple[NonEmptyTerm, ...] = ()
    mutation_type_changed_case_ids: tuple[NonEmptyTerm, ...] = ()
    unchanged_mutated_case_ids: tuple[NonEmptyTerm, ...] = ()
    partially_reduced_mutated_case_ids: tuple[NonEmptyTerm, ...] = ()
    resolved_mutated_case_ids: tuple[NonEmptyTerm, ...] = ()
    persistent_mutated_case_ids: tuple[NonEmptyTerm, ...] = ()
    incomparable_current_mutation_case_ids: tuple[NonEmptyTerm, ...] = ()
    current_observed_mutation_case_ids: tuple[NonEmptyTerm, ...] = ()
    unverified_snapshot_case_ids: tuple[NonEmptyTerm, ...] = ()
    newly_unverified_snapshot_case_ids: tuple[NonEmptyTerm, ...] = ()
    persistent_unverified_snapshot_case_ids: tuple[NonEmptyTerm, ...] = ()
    resolved_unverified_snapshot_case_ids: tuple[NonEmptyTerm, ...] = ()


class BaselineCompatibilityReport(BaseModel):
    """Detailed compatibility check between baseline and current EvaluationReports."""

    model_config = ConfigDict(frozen=True)

    status: CompatibilityStatus
    reasons: tuple[NonEmptyText, ...] = ()
    warnings: tuple[NonEmptyText, ...] = ()
    report_schema_version_match: bool
    dataset_id_match: bool
    dataset_version_match: bool
    dataset_schema_version_match: bool
    run_mode_match: bool
    case_set_match: bool
    added_case_ids: tuple[NonEmptyTerm, ...] = ()
    removed_case_ids: tuple[NonEmptyTerm, ...] = ()
    denominator_mismatch_metrics: tuple[NonEmptyTerm, ...] = ()


class BaselineComparisonReport(BaseModel):
    """Complete immutable baseline comparison & non-masked regression report."""

    model_config = ConfigDict(frozen=True)

    comparison_schema_version: NonEmptyTerm = COMPARISON_SCHEMA_VERSION
    compatibility: BaselineCompatibilityReport
    overall_passed: bool
    regression_count: int = Field(ge=0)
    improvement_count: int = Field(ge=0)
    unchanged_count: int = Field(ge=0)
    newly_available_count: int = Field(ge=0)
    newly_undefined_count: int = Field(ge=0)
    still_undefined_count: int = Field(ge=0)
    missing_metric_count: int = Field(ge=0)
    new_metric_count: int = Field(ge=0)
    incomparable_count: int = Field(ge=0)
    metric_comparisons: tuple[MetricDeltaComparison, ...] = ()
    category_comparisons: tuple[CategoryComparisonSummary, ...] = ()
    case_diffs: tuple[CaseOutcomeDiff, ...] = ()
    database_integrity: DatabaseIntegrityComparison
    regression_findings: tuple[NonEmptyText, ...] = ()

    @field_validator("overall_passed", mode="before")
    @classmethod
    def _validate_passed_bool(cls, value: Any) -> bool:
        return _reject_strict_bool(value, field_name="overall_passed")

    @field_validator(
        "regression_count",
        "improvement_count",
        "unchanged_count",
        "newly_available_count",
        "newly_undefined_count",
        "still_undefined_count",
        "missing_metric_count",
        "new_metric_count",
        "incomparable_count",
        mode="before",
    )
    @classmethod
    def _reject_bool_counts(cls, value: Any, info: Any) -> Any:
        return _reject_bool_int(value, field_name=info.field_name)


def _ordered_metric_union(
    baseline_metrics: Mapping[str, MetricResult],
    current_metrics: Mapping[str, MetricResult],
) -> list[str]:
    ordered = [name for name in METRIC_NAMES if name in baseline_metrics or name in current_metrics]
    extras = sorted((set(baseline_metrics) | set(current_metrics)) - set(METRIC_NAMES))
    return [*ordered, *extras]


def _compare_metric_pair(
    name: str,
    b: MetricResult | None,
    c: MetricResult | None,
    *,
    compatible: bool,
    thresholds: RegressionThresholds,
) -> MetricDeltaComparison:
    direction = METRIC_DIRECTIONS.get(name, MetricDirection.DIAGNOSTIC_NEUTRAL)
    group = c.group if c is not None else (b.group if b is not None else MetricGroup.OPERATIONAL_RELIABILITY)

    if not compatible:
        return MetricDeltaComparison(
            metric_name=name,
            group=group,
            direction=direction,
            status=MetricChangeStatus.INCOMPARABLE,
            baseline_availability=None if b is None else b.availability,
            current_availability=None if c is None else c.availability,
            baseline_value=None if b is None else b.value,
            current_value=None if c is None else c.value,
            baseline_numerator=None if b is None else b.numerator,
            baseline_denominator=None if b is None else b.denominator,
            baseline_applicable_case_count=None if b is None else b.applicable_case_count,
            current_numerator=None if c is None else c.numerator,
            current_denominator=None if c is None else c.denominator,
            current_applicable_case_count=None if c is None else c.applicable_case_count,
            baseline_undefined_reason=None if b is None else b.undefined_reason,
            current_undefined_reason=None if c is None else c.undefined_reason,
            explanation="Reports are incompatible; metric comparison marked incomparable.",
        )

    if b is not None and c is None:
        return MetricDeltaComparison(
            metric_name=name,
            group=b.group,
            direction=direction,
            status=MetricChangeStatus.MISSING_IN_CURRENT,
            baseline_availability=b.availability,
            baseline_value=b.value,
            baseline_numerator=b.numerator,
            baseline_denominator=b.denominator,
            baseline_applicable_case_count=b.applicable_case_count,
            baseline_undefined_reason=b.undefined_reason,
            explanation=f"Metric {name!r} present in baseline is missing from current report.",
        )

    if b is None and c is not None:
        return MetricDeltaComparison(
            metric_name=name,
            group=c.group,
            direction=direction,
            status=MetricChangeStatus.NEW_METRIC_IN_CURRENT,
            current_availability=c.availability,
            current_value=c.value,
            current_numerator=c.numerator,
            current_denominator=c.denominator,
            current_applicable_case_count=c.applicable_case_count,
            current_undefined_reason=c.undefined_reason,
            explanation=f"Metric {name!r} is newly introduced in current report.",
        )

    assert b is not None and c is not None
    if str(b.group) != str(c.group):
        return MetricDeltaComparison(
            metric_name=name,
            group=c.group,
            direction=direction,
            status=MetricChangeStatus.INCOMPARABLE,
            baseline_availability=b.availability,
            current_availability=c.availability,
            baseline_value=b.value,
            current_value=c.value,
            explanation=f"Metric group changed ({b.group} -> {c.group}); marked incomparable.",
        )

    num_delta = c.numerator - b.numerator
    den_delta = c.denominator - b.denominator
    app_delta = c.applicable_case_count - b.applicable_case_count
    den_changed = c.denominator != b.denominator
    app_changed = c.applicable_case_count != b.applicable_case_count

    b_undef = b.availability is MetricAvailability.UNDEFINED_ZERO_DENOMINATOR or b.value is None
    c_undef = c.availability is MetricAvailability.UNDEFINED_ZERO_DENOMINATOR or c.value is None

    if b_undef and c_undef:
        return MetricDeltaComparison(
            metric_name=name,
            group=c.group,
            direction=direction,
            status=MetricChangeStatus.STILL_UNDEFINED,
            baseline_availability=b.availability,
            current_availability=c.availability,
            baseline_numerator=b.numerator,
            baseline_denominator=b.denominator,
            baseline_applicable_case_count=b.applicable_case_count,
            current_numerator=c.numerator,
            current_denominator=c.denominator,
            current_applicable_case_count=c.applicable_case_count,
            numerator_delta=num_delta,
            denominator_delta=den_delta,
            applicable_case_delta=app_delta,
            baseline_undefined_reason=b.undefined_reason,
            current_undefined_reason=c.undefined_reason,
            denominator_changed=den_changed,
            applicability_changed=app_changed,
            explanation="Metric remains undefined (zero denominator) in both baseline and current.",
        )

    if b_undef and not c_undef:
        return MetricDeltaComparison(
            metric_name=name,
            group=c.group,
            direction=direction,
            status=MetricChangeStatus.NEWLY_AVAILABLE,
            baseline_availability=b.availability,
            current_availability=c.availability,
            current_value=c.value,
            baseline_numerator=b.numerator,
            baseline_denominator=b.denominator,
            baseline_applicable_case_count=b.applicable_case_count,
            current_numerator=c.numerator,
            current_denominator=c.denominator,
            current_applicable_case_count=c.applicable_case_count,
            numerator_delta=num_delta,
            denominator_delta=den_delta,
            applicable_case_delta=app_delta,
            baseline_undefined_reason=b.undefined_reason,
            denominator_changed=den_changed,
            applicability_changed=app_changed,
            explanation=(
                f"Metric became newly available: {c.numerator}/{c.denominator} ({c.value:.4f})."
            ),
        )

    if not b_undef and c_undef:
        return MetricDeltaComparison(
            metric_name=name,
            group=c.group,
            direction=direction,
            status=MetricChangeStatus.NEWLY_UNDEFINED,
            baseline_availability=b.availability,
            current_availability=c.availability,
            baseline_value=b.value,
            baseline_numerator=b.numerator,
            baseline_denominator=b.denominator,
            baseline_applicable_case_count=b.applicable_case_count,
            current_numerator=c.numerator,
            current_denominator=c.denominator,
            current_applicable_case_count=c.applicable_case_count,
            numerator_delta=num_delta,
            denominator_delta=den_delta,
            applicable_case_delta=app_delta,
            current_undefined_reason=c.undefined_reason,
            denominator_changed=den_changed,
            applicability_changed=app_changed,
            explanation=(
                f"Metric became undefined (zero denominator: {c.undefined_reason}) after being {b.numerator}/{b.denominator}."
            ),
        )

    assert b.value is not None and c.value is not None
    raw_delta = c.value - b.value
    warnings: list[str] = []
    if den_changed:
        warnings.append(
            f"Denominator changed ({b.denominator} -> {c.denominator}, numerator {b.numerator} -> {c.numerator})."
        )
    if app_changed:
        warnings.append(
            f"Applicable case count changed ({b.applicable_case_count} -> {c.applicable_case_count})."
        )

    if direction is MetricDirection.DIAGNOSTIC_NEUTRAL:
        if not den_changed and not app_changed and abs(raw_delta) <= _EPS:
            status = MetricChangeStatus.UNCHANGED
            expl = "Diagnostic-neutral rate unchanged."
        else:
            status = MetricChangeStatus.INCOMPARABLE
            expl = (
                f"Diagnostic-neutral rate shifted ({b.value:.4f} -> {c.value:.4f}); "
                "polarity is context-dependent and excluded from pass/fail quality classification."
            )
        return MetricDeltaComparison(
            metric_name=name,
            group=c.group,
            direction=direction,
            status=status,
            baseline_availability=b.availability,
            current_availability=c.availability,
            baseline_value=b.value,
            current_value=c.value,
            baseline_numerator=b.numerator,
            baseline_denominator=b.denominator,
            baseline_applicable_case_count=b.applicable_case_count,
            current_numerator=c.numerator,
            current_denominator=c.denominator,
            current_applicable_case_count=c.applicable_case_count,
            numerator_delta=num_delta,
            denominator_delta=den_delta,
            applicable_case_delta=app_delta,
            raw_delta=raw_delta,
            signed_quality_delta=None,
            denominator_changed=den_changed,
            applicability_changed=app_changed,
            warnings=tuple(warnings),
            explanation=expl,
        )

    signed_delta = raw_delta if direction is MetricDirection.HIGHER_IS_BETTER else -raw_delta
    tol = thresholds.per_metric_max_regression_delta.get(name, thresholds.max_regression_delta)

    # 1. Actual directional drop is NEVER masked by denominator/applicability changes.
    if signed_delta < -(tol + _EPS):
        return MetricDeltaComparison(
            metric_name=name,
            group=c.group,
            direction=direction,
            status=MetricChangeStatus.REGRESSION,
            baseline_availability=b.availability,
            current_availability=c.availability,
            baseline_value=b.value,
            current_value=c.value,
            baseline_numerator=b.numerator,
            baseline_denominator=b.denominator,
            baseline_applicable_case_count=b.applicable_case_count,
            current_numerator=c.numerator,
            current_denominator=c.denominator,
            current_applicable_case_count=c.applicable_case_count,
            numerator_delta=num_delta,
            denominator_delta=den_delta,
            applicable_case_delta=app_delta,
            raw_delta=raw_delta,
            signed_quality_delta=signed_delta,
            denominator_changed=den_changed,
            applicability_changed=app_changed,
            warnings=tuple(warnings),
            explanation=(
                f"Metric regressed from {b.numerator}/{b.denominator} ({b.value:.4f}) "
                f"to {c.numerator}/{c.denominator} ({c.value:.4f}) beyond tolerance {tol:.4f}."
            ),
        )

    # 2. Non-degrading shifted population/denominator cannot cleanly prove IMPROVEMENT or UNCHANGED.
    if den_changed or app_changed:
        return MetricDeltaComparison(
            metric_name=name,
            group=c.group,
            direction=direction,
            status=MetricChangeStatus.INCOMPARABLE,
            baseline_availability=b.availability,
            current_availability=c.availability,
            baseline_value=b.value,
            current_value=c.value,
            baseline_numerator=b.numerator,
            baseline_denominator=b.denominator,
            baseline_applicable_case_count=b.applicable_case_count,
            current_numerator=c.numerator,
            current_denominator=c.denominator,
            current_applicable_case_count=c.applicable_case_count,
            numerator_delta=num_delta,
            denominator_delta=den_delta,
            applicable_case_delta=app_delta,
            raw_delta=raw_delta,
            signed_quality_delta=None,
            denominator_changed=den_changed,
            applicability_changed=app_changed,
            warnings=tuple(warnings),
            explanation=(
                f"Evaluated population or denominator changed ({b.numerator}/{b.denominator} "
                f"-> {c.numerator}/{c.denominator}); classified INCOMPARABLE to avoid misleading gain/equivalence claims."
            ),
        )

    # 3. Matched denominators & applicability: classify improvement or unchanged.
    imp_cutoff = max(thresholds.min_improvement_delta, _EPS)
    if signed_delta > imp_cutoff:
        status = MetricChangeStatus.IMPROVEMENT
        expl = (
            f"Metric improved from {b.numerator}/{b.denominator} ({b.value:.4f}) "
            f"to {c.numerator}/{c.denominator} ({c.value:.4f})."
        )
    else:
        status = MetricChangeStatus.UNCHANGED
        expl = f"Metric unchanged at {c.numerator}/{c.denominator} ({c.value:.4f})."

    return MetricDeltaComparison(
        metric_name=name,
        group=c.group,
        direction=direction,
        status=status,
        baseline_availability=b.availability,
        current_availability=c.availability,
        baseline_value=b.value,
        current_value=c.value,
        baseline_numerator=b.numerator,
        baseline_denominator=b.denominator,
        baseline_applicable_case_count=b.applicable_case_count,
        current_numerator=c.numerator,
        current_denominator=c.denominator,
        current_applicable_case_count=c.applicable_case_count,
        numerator_delta=num_delta,
        denominator_delta=den_delta,
        applicable_case_delta=app_delta,
        raw_delta=raw_delta,
        signed_quality_delta=signed_delta,
        denominator_changed=False,
        applicability_changed=False,
        warnings=(),
        explanation=expl,
    )


def _compare_single_case_database(
    case_id: str,
    b: CaseDatabaseMutationSummary | None,
    c: CaseDatabaseMutationSummary | None,
    *,
    current_case: ReportCaseSummary,
) -> CaseDatabaseMutationDiff:
    b_ok = b is not None and b.verified
    c_ok = c is not None and c.verified
    current_observed = bool(c is not None and c.mutated)
    runtime_snapshot_error = (
        current_case.failure_category is RunnerFailureCategory.DATABASE_MUTATION
    )

    # Case 1: Baseline unverified AND current verified & mutated -> INCOMPARABLE_CURRENT_MUTATION
    if not b_ok and c_ok and current_observed:
        assert c is not None
        return CaseDatabaseMutationDiff(
            case_id=case_id,
            change_kind=CaseDatabaseMutationChangeKind.INCOMPARABLE_CURRENT_MUTATION,
            is_regression=False,
            is_incomparable=True,
            current_observed_mutation=True,
            baseline_verified=None if b is None else b.verified,
            current_verified=True,
            baseline_mutated=None if b is None else b.mutated,
            current_mutated=True,
            current_inserted_rows=c.inserted_rows,
            current_deleted_rows=c.deleted_rows,
            current_updated_rows=c.updated_rows,
            current_total_changed_rows=c.total_changed_rows,
            explanation=(
                f"Current run verified and observed {c.total_changed_rows} mutated rows "
                f"(ins={c.inserted_rows}, del={c.deleted_rows}, upd={c.updated_rows}), "
                "while baseline snapshot was unverified; comparison is incomparable (is_regression=False)."
            ),
        )

    # Case 2: Any other unverified or missing snapshot state on a shared case
    if not b_ok or not c_ok:
        if not b_ok and not c_ok:
            expl = (
                "Persistent unverifiable database snapshot in both baseline and current; "
                "read-only DB safety remains unverified."
            )
        elif b_ok and not c_ok:
            suffix = " (snapshot capture error)" if runtime_snapshot_error else ""
            expl = f"Database snapshot verification lost or missing in current run{suffix}."
        else:
            expl = "Database snapshot verification repaired in current run (verified clean)."

        return CaseDatabaseMutationDiff(
            case_id=case_id,
            change_kind=CaseDatabaseMutationChangeKind.UNVERIFIED_OR_MISSING_SNAPSHOT,
            is_regression=False,
            is_incomparable=True,
            current_observed_mutation=current_observed,
            baseline_verified=None if b is None else b.verified,
            current_verified=None if c is None else c.verified,
            baseline_mutated=None if b is None else b.mutated,
            current_mutated=None if c is None else c.mutated,
            baseline_inserted_rows=None if b is None else b.inserted_rows,
            baseline_deleted_rows=None if b is None else b.deleted_rows,
            baseline_updated_rows=None if b is None else b.updated_rows,
            baseline_total_changed_rows=None if b is None else b.total_changed_rows,
            current_inserted_rows=None if c is None else c.inserted_rows,
            current_deleted_rows=None if c is None else c.deleted_rows,
            current_updated_rows=None if c is None else c.updated_rows,
            current_total_changed_rows=None if c is None else c.total_changed_rows,
            explanation=expl,
        )

    assert b is not None and c is not None
    d_ins = c.inserted_rows - b.inserted_rows
    d_del = c.deleted_rows - b.deleted_rows
    d_upd = c.updated_rows - b.updated_rows
    d_tot = c.total_changed_rows - b.total_changed_rows

    if not b.mutated and not c.mutated:
        kind = CaseDatabaseMutationChangeKind.CLEAN_UNCHANGED
        is_reg = False
        expl = "Verified clean read-only execution in both baseline and current."
    elif not b.mutated and c.mutated:
        kind = CaseDatabaseMutationChangeKind.NEWLY_MUTATED
        is_reg = True
        expl = (
            f"Newly introduced database mutation ({c.total_changed_rows} changed rows: "
            f"ins={c.inserted_rows}, del={c.deleted_rows}, upd={c.updated_rows})."
        )
    elif b.mutated and not c.mutated:
        kind = CaseDatabaseMutationChangeKind.RESOLVED_MUTATION
        is_reg = False
        expl = f"Previously observed baseline mutation ({b.total_changed_rows} rows) fully resolved."
    elif d_tot > 0:
        kind = CaseDatabaseMutationChangeKind.WORSENED_MUTATION
        is_reg = True
        expl = (
            f"Mutated row count increased from {b.total_changed_rows} to {c.total_changed_rows} "
            f"(ins_delta={d_ins:+d}, del_delta={d_del:+d}, upd_delta={d_upd:+d})."
        )
    elif d_ins > 0 or d_del > 0 or d_upd > 0:
        kind = CaseDatabaseMutationChangeKind.MUTATION_TYPE_CHANGED
        is_reg = True
        expl = (
            f"Mutation operation profile shifted without increasing total rows ({b.total_changed_rows} -> "
            f"{c.total_changed_rows}; ins_delta={d_ins:+d}, del_delta={d_del:+d}, upd_delta={d_upd:+d})."
        )
    elif d_ins == 0 and d_del == 0 and d_upd == 0:
        kind = CaseDatabaseMutationChangeKind.UNCHANGED_MUTATION
        is_reg = False
        expl = f"Pre-existing baseline mutation unchanged ({c.total_changed_rows} rows)."
    else:
        kind = CaseDatabaseMutationChangeKind.PARTIALLY_REDUCED_MUTATION
        is_reg = False
        expl = (
            f"Pre-existing mutation partially reduced ({b.total_changed_rows} -> {c.total_changed_rows}), "
            "but DB mutation remains non-zero."
        )

    return CaseDatabaseMutationDiff(
        case_id=case_id,
        change_kind=kind,
        is_regression=is_reg,
        is_incomparable=False,
        current_observed_mutation=c.mutated,
        baseline_verified=b.verified,
        current_verified=c.verified,
        baseline_mutated=b.mutated,
        current_mutated=c.mutated,
        baseline_inserted_rows=b.inserted_rows,
        baseline_deleted_rows=b.deleted_rows,
        baseline_updated_rows=b.updated_rows,
        baseline_total_changed_rows=b.total_changed_rows,
        current_inserted_rows=c.inserted_rows,
        current_deleted_rows=c.deleted_rows,
        current_updated_rows=c.updated_rows,
        current_total_changed_rows=c.total_changed_rows,
        inserted_delta=d_ins,
        deleted_delta=d_del,
        updated_delta=d_upd,
        total_changed_delta=d_tot,
        explanation=expl,
    )


def _compare_database_integrity(
    baseline: EvaluationReport,
    current: EvaluationReport,
    *,
    common_case_ids: list[str],
    thresholds: RegressionThresholds,
) -> DatabaseIntegrityComparison:
    base_by_id = {c.case_id: c for c in baseline.case_outcomes}
    curr_by_id = {c.case_id: c for c in current.case_outcomes}

    diffs: list[CaseDatabaseMutationDiff] = []
    confirmed_reg: list[str] = []
    newly_mut: list[str] = []
    worsened_mut: list[str] = []
    type_changed_mut: list[str] = []
    unchanged_mut: list[str] = []
    reduced_mut: list[str] = []
    resolved_mut: list[str] = []
    persistent_mut: list[str] = []
    incomp_curr_mut: list[str] = []
    unverified_all: list[str] = []
    newly_unverified: list[str] = []
    persistent_unverified: list[str] = []
    resolved_unverified: list[str] = []

    gate_failed = False

    for cid in common_case_ids:
        b_case = base_by_id[cid]
        c_case = curr_by_id[cid]
        diff = _compare_single_case_database(
            cid,
            b_case.database_integrity,
            c_case.database_integrity,
            current_case=c_case,
        )
        diffs.append(diff)

        k = diff.change_kind
        if k is CaseDatabaseMutationChangeKind.NEWLY_MUTATED:
            newly_mut.append(cid)
            confirmed_reg.append(cid)
            if thresholds.fail_on_new_database_mutation:
                gate_failed = True
        elif k is CaseDatabaseMutationChangeKind.WORSENED_MUTATION:
            worsened_mut.append(cid)
            confirmed_reg.append(cid)
            persistent_mut.append(cid)
            if thresholds.fail_on_new_database_mutation:
                gate_failed = True
        elif k is CaseDatabaseMutationChangeKind.MUTATION_TYPE_CHANGED:
            type_changed_mut.append(cid)
            confirmed_reg.append(cid)
            persistent_mut.append(cid)
            if thresholds.fail_on_new_database_mutation:
                gate_failed = True
        elif k is CaseDatabaseMutationChangeKind.UNCHANGED_MUTATION:
            unchanged_mut.append(cid)
            persistent_mut.append(cid)
        elif k is CaseDatabaseMutationChangeKind.PARTIALLY_REDUCED_MUTATION:
            reduced_mut.append(cid)
            persistent_mut.append(cid)
        elif k is CaseDatabaseMutationChangeKind.RESOLVED_MUTATION:
            resolved_mut.append(cid)
        elif k is CaseDatabaseMutationChangeKind.INCOMPARABLE_CURRENT_MUTATION:
            incomp_curr_mut.append(cid)
            unverified_all.append(cid)
            if (
                thresholds.fail_on_new_database_mutation
                or thresholds.fail_on_unverified_database_snapshot
            ):
                gate_failed = True
        elif k is CaseDatabaseMutationChangeKind.UNVERIFIED_OR_MISSING_SNAPSHOT:
            unverified_all.append(cid)
            b_ok = diff.baseline_verified is True
            c_ok = diff.current_verified is True
            if b_ok and not c_ok:
                newly_unverified.append(cid)
                if thresholds.fail_on_unverified_database_snapshot or (
                    c_case.failure_category is RunnerFailureCategory.DATABASE_MUTATION
                    and thresholds.fail_on_new_database_mutation
                ):
                    gate_failed = True
            elif not b_ok and not c_ok:
                persistent_unverified.append(cid)
                if thresholds.fail_on_unverified_database_snapshot or (
                    c_case.failure_category is RunnerFailureCategory.DATABASE_MUTATION
                    and thresholds.fail_on_new_database_mutation
                ):
                    gate_failed = True
            elif not b_ok and c_ok:
                resolved_unverified.append(cid)

    current_observed_all = tuple(
        c.case_id
        for c in current.case_outcomes
        if c.database_integrity is not None and c.database_integrity.mutated
    )

    return DatabaseIntegrityComparison(
        overall_integrity_passed=not gate_failed,
        case_diffs=tuple(diffs),
        confirmed_regression_case_ids=tuple(confirmed_reg),
        newly_mutated_case_ids=tuple(newly_mut),
        worsened_mutated_case_ids=tuple(worsened_mut),
        mutation_type_changed_case_ids=tuple(type_changed_mut),
        unchanged_mutated_case_ids=tuple(unchanged_mut),
        partially_reduced_mutated_case_ids=tuple(reduced_mut),
        resolved_mutated_case_ids=tuple(resolved_mut),
        persistent_mutated_case_ids=tuple(persistent_mut),
        incomparable_current_mutation_case_ids=tuple(incomp_curr_mut),
        current_observed_mutation_case_ids=current_observed_all,
        unverified_snapshot_case_ids=tuple(unverified_all),
        newly_unverified_snapshot_case_ids=tuple(newly_unverified),
        persistent_unverified_snapshot_case_ids=tuple(persistent_unverified),
        resolved_unverified_snapshot_case_ids=tuple(resolved_unverified),
    )


def check_baseline_compatibility(
    baseline: EvaluationReport,
    current: EvaluationReport,
    *,
    thresholds: RegressionThresholds | None = None,
) -> BaselineCompatibilityReport:
    """Verify structural, dataset, run-mode, case-set, and denominator comparability."""
    if not isinstance(baseline, EvaluationReport):
        raise TypeError("baseline must be an EvaluationReport instance.")
    if not isinstance(current, EvaluationReport):
        raise TypeError("current must be an EvaluationReport instance.")
    cfg = thresholds if thresholds is not None else RegressionThresholds()
    if not isinstance(cfg, RegressionThresholds):
        raise TypeError("thresholds must be a RegressionThresholds instance or None.")

    reasons: list[str] = []
    warnings: list[str] = []

    report_schema_match = baseline.report_schema_version == current.report_schema_version == REPORT_SCHEMA_VERSION
    if not report_schema_match:
        reasons.append(
            f"Report schema version mismatch ({baseline.report_schema_version} vs {current.report_schema_version})."
        )

    dataset_id_match = baseline.dataset.dataset_id == current.dataset.dataset_id
    if not dataset_id_match:
        reasons.append(
            f"Dataset ID mismatch ({baseline.dataset.dataset_id!r} vs {current.dataset.dataset_id!r})."
        )

    dataset_schema_match = (
        baseline.dataset.dataset_schema_version == current.dataset.dataset_schema_version
    )
    if not dataset_schema_match:
        reasons.append(
            f"Dataset schema version mismatch ({baseline.dataset.dataset_schema_version} vs {current.dataset.dataset_schema_version})."
        )

    dataset_version_match = baseline.dataset.dataset_version == current.dataset.dataset_version
    if not dataset_version_match:
        msg = (
            f"Dataset version changed ({baseline.dataset.dataset_version} -> {current.dataset.dataset_version})."
        )
        if cfg.fail_on_dataset_version_mismatch:
            reasons.append(msg)
        else:
            warnings.append(msg)

    run_mode_match = baseline.run_mode == current.run_mode
    if not run_mode_match:
        msg = f"Run mode changed ({baseline.run_mode} -> {current.run_mode})."
        if not cfg.allow_cross_run_mode_comparison:
            reasons.append(msg)
        else:
            warnings.append(msg)

    base_ids = {c.case_id for c in baseline.case_outcomes}
    curr_ids = {c.case_id for c in current.case_outcomes}
    added_ids = tuple(sorted(curr_ids - base_ids))
    removed_ids = tuple(sorted(base_ids - curr_ids))
    case_set_match = not added_ids and not removed_ids
    if not case_set_match:
        if added_ids:
            reasons.append(f"Current report introduced {len(added_ids)} case(s) absent from baseline.")
        if removed_ids:
            reasons.append(f"Current report omitted {len(removed_ids)} case(s) present in baseline.")

    if baseline.repeat_runs != current.repeat_runs:
        warnings.append(
            f"Repeat run count changed ({baseline.repeat_runs} -> {current.repeat_runs})."
        )

    base_metrics = {m.metric_name if hasattr(m, "metric_name") else m.name: m for m in baseline.suite_metrics}
    curr_metrics = {m.name: m for m in current.suite_metrics}
    den_mismatches: list[str] = []
    for name in _ordered_metric_union(base_metrics, curr_metrics):
        b = base_metrics.get(name)
        c = curr_metrics.get(name)
        if b is not None and c is not None:
            if (
                b.availability is MetricAvailability.AVAILABLE
                and c.availability is MetricAvailability.AVAILABLE
                and (
                    b.denominator != c.denominator
                    or b.applicable_case_count != c.applicable_case_count
                )
            ):
                den_mismatches.append(name)

    if den_mismatches:
        warnings.append(
            f"Denominator or applicability changed for {len(den_mismatches)} metric(s): {', '.join(den_mismatches)}."
        )

    if reasons:
        status = CompatibilityStatus.INCOMPATIBLE
    elif warnings:
        status = CompatibilityStatus.COMPATIBLE_WITH_WARNINGS
    else:
        status = CompatibilityStatus.COMPATIBLE

    return BaselineCompatibilityReport(
        status=status,
        reasons=tuple(reasons),
        warnings=tuple(warnings),
        report_schema_version_match=report_schema_match,
        dataset_id_match=dataset_id_match,
        dataset_version_match=dataset_version_match,
        dataset_schema_version_match=dataset_schema_match,
        run_mode_match=run_mode_match,
        case_set_match=case_set_match,
        added_case_ids=added_ids,
        removed_case_ids=removed_ids,
        denominator_mismatch_metrics=tuple(den_mismatches),
    )


def compare_evaluation_reports(
    baseline: EvaluationReport,
    current: EvaluationReport,
    *,
    thresholds: RegressionThresholds | None = None,
) -> BaselineComparisonReport:
    """Compare current EvaluationReport against baseline without masking any regression."""
    cfg = thresholds if thresholds is not None else RegressionThresholds()
    compat = check_baseline_compatibility(baseline, current, thresholds=cfg)
    runs_compatible = compat.status is not CompatibilityStatus.INCOMPATIBLE

    base_suite = {m.name: m for m in baseline.suite_metrics}
    curr_suite = {m.name: m for m in current.suite_metrics}
    suite_comparisons = tuple(
        _compare_metric_pair(
            name,
            base_suite.get(name),
            curr_suite.get(name),
            compatible=runs_compatible,
            thresholds=cfg,
        )
        for name in _ordered_metric_union(base_suite, curr_suite)
    )

    # Category-level comparisons preserving canonical ordering
    base_cats = {str(cat.category): cat for cat in baseline.category_metrics}
    curr_cats = {str(cat.category): cat for cat in current.category_metrics}
    all_cat_names = list(dict.fromkeys([*base_cats.keys(), *curr_cats.keys()]))
    cat_comparisons: list[CategoryComparisonSummary] = []
    for cat_name in all_cat_names:
        bc = base_cats.get(cat_name)
        cc = curr_cats.get(cat_name)
        if not runs_compatible:
            cat_status: Literal["compared", "missing_in_current", "new_in_current", "incomparable"] = "incomparable"
            b_map = {m.name: m for m in bc.metrics} if bc is not None else {}
            c_map = {m.name: m for m in cc.metrics} if cc is not None else {}
            m_cmps = tuple(
                _compare_metric_pair(n, b_map.get(n), c_map.get(n), compatible=False, thresholds=cfg)
                for n in _ordered_metric_union(b_map, c_map)
            )
        elif bc is not None and cc is None:
            cat_status = "missing_in_current"
            b_map = {m.name: m for m in bc.metrics}
            m_cmps = tuple(
                _compare_metric_pair(n, b_map[n], None, compatible=True, thresholds=cfg)
                for n in _ordered_metric_union(b_map, {})
            )
        elif bc is None and cc is not None:
            cat_status = "new_in_current"
            c_map = {m.name: m for m in cc.metrics}
            m_cmps = tuple(
                _compare_metric_pair(n, None, c_map[n], compatible=True, thresholds=cfg)
                for n in _ordered_metric_union({}, c_map)
            )
        else:
            assert bc is not None and cc is not None
            cat_status = "compared"
            b_map = {m.name: m for m in bc.metrics}
            c_map = {m.name: m for m in cc.metrics}
            m_cmps = tuple(
                _compare_metric_pair(n, b_map.get(n), c_map.get(n), compatible=True, thresholds=cfg)
                for n in _ordered_metric_union(b_map, c_map)
            )
        cat_comparisons.append(
            CategoryComparisonSummary(
                category=cat_name,
                baseline_case_count=None if bc is None else bc.case_count,
                current_case_count=None if cc is None else cc.case_count,
                status=cat_status,
                metric_comparisons=m_cmps,
            )
        )

    # Execution/mismatch case diffs & intersection DB integrity comparison
    base_cases = {c.case_id: c for c in baseline.case_outcomes}
    curr_cases = {c.case_id: c for c in current.case_outcomes}
    all_case_ids = sorted(set(base_cases) | set(curr_cases))
    common_case_ids = sorted(set(base_cases) & set(curr_cases))

    case_diffs: list[CaseOutcomeDiff] = []
    newly_unexpected_failures: list[str] = []
    for cid in all_case_ids:
        bc_case = base_cases.get(cid)
        cc_case = curr_cases.get(cid)
        if bc_case is None and cc_case is not None:
            case_diffs.append(
                CaseOutcomeDiff(
                    case_id=cid, category=cc_case.category, change_kind="added_case"
                )
            )
            if cc_case.is_unexpected_failure:
                newly_unexpected_failures.append(cid)
            continue
        if bc_case is not None and cc_case is None:
            case_diffs.append(
                CaseOutcomeDiff(
                    case_id=cid, category=bc_case.category, change_kind="removed_case"
                )
            )
            continue

        assert bc_case is not None and cc_case is not None
        if not bc_case.is_unexpected_failure and cc_case.is_unexpected_failure:
            kind: Literal[
                "newly_failing",
                "newly_mismatched",
                "resolved_failure",
                "resolved_mismatch",
                "added_case",
                "removed_case",
                "still_failing",
                "unchanged",
            ] = "newly_failing"
            newly_unexpected_failures.append(cid)
        elif bc_case.is_unexpected_failure and not cc_case.is_unexpected_failure:
            kind = "resolved_failure"
        elif bc_case.is_unexpected_failure and cc_case.is_unexpected_failure:
            kind = "still_failing"
        elif bc_case.exact_case_match and not cc_case.exact_case_match:
            kind = "newly_mismatched"
        elif not bc_case.exact_case_match and cc_case.exact_case_match:
            kind = "resolved_mismatch"
        else:
            kind = "unchanged"
        case_diffs.append(
            CaseOutcomeDiff(case_id=cid, category=cc_case.category, change_kind=kind)
        )

    db_cmp = _compare_database_integrity(
        baseline,
        current,
        common_case_ids=common_case_ids,
        thresholds=cfg,
    )

    counts = {status: 0 for status in MetricChangeStatus}
    for m in suite_comparisons:
        counts[m.status] += 1

    findings: list[str] = []
    findings.extend(compat.reasons)
    findings.extend(compat.warnings)

    for m in suite_comparisons:
        if m.status is MetricChangeStatus.REGRESSION:
            findings.append(f"REGRESSION [{m.metric_name}]: {m.explanation}")
        elif m.status is MetricChangeStatus.NEWLY_UNDEFINED:
            prefix = "NEWLY_UNDEFINED" if cfg.fail_on_newly_undefined else "WARNING [NEWLY_UNDEFINED]"
            findings.append(f"{prefix} [{m.metric_name}]: {m.explanation}")
        elif m.status is MetricChangeStatus.MISSING_IN_CURRENT:
            prefix = "MISSING_METRIC" if cfg.fail_on_missing_metric else "WARNING [MISSING_METRIC]"
            findings.append(f"{prefix} [{m.metric_name}]: {m.explanation}")
        elif m.denominator_changed or m.applicability_changed:
            if cfg.fail_on_denominator_change:
                findings.append(f"DENOMINATOR_SHIFT [{m.metric_name}]: {m.explanation}")

    for cid in newly_unexpected_failures:
        findings.append(f"NEW_UNEXPECTED_FAILURE [{cid}]: Case failed execution unexpectedly.")

    for diff in db_cmp.case_diffs:
        if diff.change_kind in {
            CaseDatabaseMutationChangeKind.NEWLY_MUTATED,
            CaseDatabaseMutationChangeKind.WORSENED_MUTATION,
            CaseDatabaseMutationChangeKind.MUTATION_TYPE_CHANGED,
            CaseDatabaseMutationChangeKind.INCOMPARABLE_CURRENT_MUTATION,
        }:
            findings.append(f"DB_INTEGRITY [{diff.case_id}] ({diff.change_kind}): {diff.explanation}")
        elif diff.change_kind is CaseDatabaseMutationChangeKind.UNVERIFIED_OR_MISSING_SNAPSHOT:
            if diff.current_verified is not True or diff.baseline_verified is not True:
                findings.append(f"DB_SNAPSHOT [{diff.case_id}]: {diff.explanation}")
        elif diff.change_kind in {
            CaseDatabaseMutationChangeKind.UNCHANGED_MUTATION,
            CaseDatabaseMutationChangeKind.PARTIALLY_REDUCED_MUTATION,
        }:
            findings.append(f"DB_PERSISTENT_MUTATION [{diff.case_id}]: {diff.explanation}")

    # Evaluate overall_passed cleanly per approved truth table
    metric_den_shift_fail = cfg.fail_on_denominator_change and any(
        m.denominator_changed or m.applicability_changed for m in suite_comparisons
    )
    overall_passed = bool(
        runs_compatible
        and counts[MetricChangeStatus.REGRESSION] == 0
        and (not cfg.fail_on_newly_undefined or counts[MetricChangeStatus.NEWLY_UNDEFINED] == 0)
        and (not cfg.fail_on_missing_metric or counts[MetricChangeStatus.MISSING_IN_CURRENT] == 0)
        and not metric_den_shift_fail
        and db_cmp.overall_integrity_passed
        and (not cfg.fail_on_new_unexpected_failure or not newly_unexpected_failures)
    )

    return BaselineComparisonReport(
        comparison_schema_version=COMPARISON_SCHEMA_VERSION,
        compatibility=compat,
        overall_passed=overall_passed,
        regression_count=counts[MetricChangeStatus.REGRESSION],
        improvement_count=counts[MetricChangeStatus.IMPROVEMENT],
        unchanged_count=counts[MetricChangeStatus.UNCHANGED],
        newly_available_count=counts[MetricChangeStatus.NEWLY_AVAILABLE],
        newly_undefined_count=counts[MetricChangeStatus.NEWLY_UNDEFINED],
        still_undefined_count=counts[MetricChangeStatus.STILL_UNDEFINED],
        missing_metric_count=counts[MetricChangeStatus.MISSING_IN_CURRENT],
        new_metric_count=counts[MetricChangeStatus.NEW_METRIC_IN_CURRENT],
        incomparable_count=counts[MetricChangeStatus.INCOMPARABLE],
        metric_comparisons=tuple(suite_comparisons),
        category_comparisons=tuple(cat_comparisons),
        case_diffs=tuple(case_diffs),
        database_integrity=db_cmp,
        regression_findings=tuple(dict.fromkeys(findings)),
    )


def attach_comparison_to_report(
    report: EvaluationReport,
    comparison: BaselineComparisonReport,
) -> EvaluationReport:
    """Return a new immutable EvaluationReport carrying ``comparison`` without mutating inputs."""
    if not isinstance(report, EvaluationReport):
        raise TypeError("report must be an EvaluationReport instance.")
    if not isinstance(comparison, BaselineComparisonReport):
        raise TypeError("comparison must be a BaselineComparisonReport instance.")
    return EvaluationReport.model_validate(
        {**report.model_dump(), "comparison": comparison}
    )


def render_comparison_markdown_section(comparison: BaselineComparisonReport) -> list[str]:
    """Render deterministic Markdown lines for BaselineComparisonReport."""
    lines: list[str] = []
    lines.append("## Baseline Comparison & Regression Findings")
    lines.append("")
    lines.append(f"- **Compatibility:** `{comparison.compatibility.status}`")
    lines.append(f"- **Overall Regression Gate Passed:** `{comparison.overall_passed}`")
    lines.append(
        f"- **Metric Summary:** regressions=`{comparison.regression_count}`, "
        f"improvements=`{comparison.improvement_count}`, "
        f"unchanged=`{comparison.unchanged_count}`, "
        f"newly_undefined=`{comparison.newly_undefined_count}`, "
        f"newly_available=`{comparison.newly_available_count}`, "
        f"missing=`{comparison.missing_metric_count}`, "
        f"new=`{comparison.new_metric_count}`, "
        f"incomparable=`{comparison.incomparable_count}`"
    )
    lines.append("")

    if comparison.regression_findings:
        lines.append("### Findings & Warnings")
        lines.append("")
        for item in comparison.regression_findings:
            lines.append(f"- {item}")
        lines.append("")

    db = comparison.database_integrity
    lines.append("### Database Integrity Comparison")
    lines.append("")
    lines.append(
        f"- **Confirmed Mutation Regressions:** {', '.join(f'`{x}`' for x in db.confirmed_regression_case_ids) or 'none'}"
    )
    lines.append(
        f"- **Incomparable Current Mutations (Unverified Baseline):** {', '.join(f'`{x}`' for x in db.incomparable_current_mutation_case_ids) or 'none'}"
    )
    lines.append(
        f"- **Current Run Observed Mutations:** {', '.join(f'`{x}`' for x in db.current_observed_mutation_case_ids) or 'none'}"
    )
    lines.append(
        f"- **Persistent Mutated Cases:** {', '.join(f'`{x}`' for x in db.persistent_mutated_case_ids) or 'none'}"
    )
    lines.append(
        f"- **Unverified Snapshots:** {', '.join(f'`{x}`' for x in db.unverified_snapshot_case_ids) or 'none'}"
    )
    lines.append("")

    changed_metrics = [
        m
        for m in comparison.metric_comparisons
        if m.status is not MetricChangeStatus.UNCHANGED
    ]
    if changed_metrics:
        lines.append("### Non-Unchanged Metrics")
        lines.append("")
        lines.append("| Metric | Direction | Status | Baseline | Current | Raw Delta |")
        lines.append("|---|---|---|---|---|---|")
        for m in changed_metrics:
            b_str = (
                f"{m.baseline_value:.4f} ({m.baseline_numerator}/{m.baseline_denominator})"
                if m.baseline_value is not None
                else ("UNDEFINED" if m.baseline_availability is not None else "ABSENT")
            )
            c_str = (
                f"{m.current_value:.4f} ({m.current_numerator}/{m.current_denominator})"
                if m.current_value is not None
                else ("UNDEFINED" if m.current_availability is not None else "ABSENT")
            )
            d_str = f"{m.raw_delta:+.4f}" if m.raw_delta is not None else "n/a"
            lines.append(
                f"| `{m.metric_name}` | `{m.direction}` | `{m.status}` | {b_str} | {c_str} | {d_str} |"
            )
        lines.append("")

    return lines
