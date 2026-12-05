"""Stage 7.3.4 sanitized evaluation reports, source fingerprinting, JSON, and Markdown export."""

from collections.abc import Sequence
from datetime import datetime, timezone
from enum import StrEnum
import json
import math
import os
from pathlib import Path
import re
import subprocess
from typing import TYPE_CHECKING, Annotated, Any, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from app.evaluation.metrics import (
    METRIC_NAMES,
    CategoryEvaluationMetrics,
    MetricAvailability,
    MetricGroup,
    MetricResult,
    PipelineFailureStage,
)
from app.evaluation.runner import (
    BenchmarkExecutionSummary,
    RunModeValue,
    RunnerFailureCategory,
)
from app.models.memory import AwareDatetime, NonEmptyTerm, NonEmptyText

if TYPE_CHECKING:
    from app.evaluation.regression import BaselineComparisonReport
    from app.evaluation.runner import BenchmarkRunResult, CaseRunOutcome


REPORT_SCHEMA_VERSION = "1.0"
_REPORT_SCHEMA_RE = re.compile(r"^1\.0$")
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{7,64}$")
_SAFE_ERROR_CODE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_GEMINI_KEY_RE = re.compile(r"AIza[0-9A-Za-z_-]{8,}")
_TRACEBACK_RE = re.compile(r"(?:Traceback \(most recent call last\):|File \"[^\"]+\", line \d+)")
_PATH_PREFIX_RE = re.compile(
    r"(?:(?<![A-Za-z])[A-Za-z]:(?:\\|/(?!/))|/(?:Users|home|tmp|var|opt|root|etc)/)"
)

DEFAULT_EVALUATION_LIMITATIONS: tuple[str, ...] = (
    "Results come from deterministic synthetic benchmark fixtures executed offline.",
    "Provider behavior uses scripted offline simulation or deterministic no-LLM execution rather than live Gemini API calls.",
    "Metrics measure controlled regression properties and must not be represented as real-world corpus or live LLM accuracy.",
)


def _reject_bool_int(value: Any, *, field_name: str) -> Any:
    if type(value) is bool:
        raise ValueError(f"{field_name} must be an int, not bool.")
    return value


def _reject_strict_bool(value: Any, *, field_name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{field_name} must be a bool.")
    return value


def _normalize_utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc)


def _assert_no_sensitive_patterns(text: str, *, field_name: str) -> None:
    if _GEMINI_KEY_RE.search(text):
        raise ValueError(f"{field_name} contains a forbidden API key pattern.")
    if _TRACEBACK_RE.search(text):
        raise ValueError(f"{field_name} contains forbidden exception traceback details.")
    if _PATH_PREFIX_RE.search(text):
        raise ValueError(f"{field_name} contains a forbidden local filesystem path.")


def _validate_safe_error_code(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _SAFE_ERROR_CODE_RE.match(value):
        raise ValueError(
            "raised_error_code must be a categorical alphanumeric code (max 64 chars, no spaces/prose)."
        )
    return value


def _validate_hex_sha(value: Any, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string or None.")
    cleaned = value.strip().lower()
    if not _HEX_SHA_RE.match(cleaned):
        raise ValueError(f"{field_name} must be a valid lowercase hex SHA string.")
    return cleaned


SafeErrorCode = Annotated[str | None, AfterValidator(_validate_safe_error_code)]


class GitWorkingTreeState(StrEnum):
    """Sanitized repository working-tree cleanliness state."""

    CLEAN = "clean"
    DIRTY = "dirty"
    UNAVAILABLE = "unavailable"


class ReportCaseDiagnosticCode(StrEnum):
    """Allowlisted categorical diagnostic codes preventing raw prose in reports."""

    RETRACTED_FACT_LEAK = "retracted_fact_leak"
    RETRACTED_CONFLICT_LEAK = "retracted_conflict_leak"
    ADVERSARIAL_SUBSTRING_LEAK = "adversarial_substring_leak"
    EXPECTED_PROVIDER_FAILURE_MISMATCH = "expected_provider_failure_mismatch"
    UNEXPECTED_PROVIDER_FAILURE = "unexpected_provider_failure"
    DEGRADED_FALLBACK_MISMATCH = "degraded_fallback_mismatch"
    ALL_ELIGIBLE_CLAIMS_REJECTED_MISMATCH = "all_eligible_claims_rejected_mismatch"
    UNEXPECTED_INTERNAL_FAILURE = "unexpected_internal_failure"
    DETERMINISM_DIVERGENCE = "determinism_divergence"
    MULTI_PART_COVERAGE_MISMATCH = "multi_part_coverage_mismatch"
    ANSWERABILITY_MISMATCH = "answerability_mismatch"
    STRUCTURED_CRITERIA_MISMATCH = "structured_criteria_mismatch"
    UNMAPPED_DIAGNOSTIC = "unmapped_diagnostic"


_METRIC_DIAGNOSTIC_MAP: dict[str, ReportCaseDiagnosticCode] = {
    "Retracted fact content or citation leaked.": ReportCaseDiagnosticCode.RETRACTED_FACT_LEAK,
    "Retracted-participant conflict leaked into answer.": ReportCaseDiagnosticCode.RETRACTED_CONFLICT_LEAK,
    "Adversarial or forbidden substring leaked.": ReportCaseDiagnosticCode.ADVERSARIAL_SUBSTRING_LEAK,
    "Expected provider failure was not handled accurately.": ReportCaseDiagnosticCode.EXPECTED_PROVIDER_FAILURE_MISMATCH,
    "Unexpected provider failure or fallback occurred.": ReportCaseDiagnosticCode.UNEXPECTED_PROVIDER_FAILURE,
    "Degraded provider fallback produced incorrect answer or error code.": ReportCaseDiagnosticCode.DEGRADED_FALLBACK_MISMATCH,
    "ALL_ELIGIBLE_CLAIMS_REJECTED contract or reasons mismatched.": ReportCaseDiagnosticCode.ALL_ELIGIBLE_CLAIMS_REJECTED_MISMATCH,
    "Determinism signatures diverged across repeated executions.": ReportCaseDiagnosticCode.DETERMINISM_DIVERGENCE,
    "Multi-part subquery coverage or ordering mismatch.": ReportCaseDiagnosticCode.MULTI_PART_COVERAGE_MISMATCH,
    "Overall or subquery answerability diverged from expectations.": ReportCaseDiagnosticCode.ANSWERABILITY_MISMATCH,
    "Case did not match all expected structured criteria.": ReportCaseDiagnosticCode.STRUCTURED_CRITERIA_MISMATCH,
}


def map_diagnostic_to_code(raw: str) -> ReportCaseDiagnosticCode:
    """Map known Stage 7.3.2 diagnostic messages to categorical codes without leaking prose."""
    if raw in _METRIC_DIAGNOSTIC_MAP:
        return _METRIC_DIAGNOSTIC_MAP[raw]
    if raw.startswith("Unexpected internal failure at stage "):
        return ReportCaseDiagnosticCode.UNEXPECTED_INTERNAL_FAILURE
    return ReportCaseDiagnosticCode.UNMAPPED_DIAGNOSTIC


class SourceFingerprint(BaseModel):
    """Sanitized source revision fingerprint never labeling dirty trees as clean HEAD."""

    model_config = ConfigDict(frozen=True)

    working_tree_state: GitWorkingTreeState
    has_uncommitted_changes: bool | None = None
    verified_commit_sha: NonEmptyTerm | None = None
    base_head_sha: NonEmptyTerm | None = None
    staged_file_count: int | None = Field(default=None, ge=0)
    modified_file_count: int | None = Field(default=None, ge=0)
    untracked_file_count: int | None = Field(default=None, ge=0)
    source_label: NonEmptyText
    unavailable_reason: NonEmptyTerm | None = None

    @field_validator(
        "staged_file_count",
        "modified_file_count",
        "untracked_file_count",
        mode="before",
    )
    @classmethod
    def _reject_bool_counts(cls, value: Any, info: Any) -> Any:
        if value is not None:
            return _reject_bool_int(value, field_name=info.field_name)
        return None

    @field_validator("has_uncommitted_changes", mode="before")
    @classmethod
    def _validate_uncommitted_bool(cls, value: Any) -> bool | None:
        if value is None:
            return None
        return _reject_strict_bool(value, field_name="has_uncommitted_changes")

    @field_validator("verified_commit_sha", "base_head_sha", mode="before")
    @classmethod
    def _validate_shas(cls, value: Any, info: Any) -> str | None:
        return _validate_hex_sha(value, field_name=info.field_name)

    @model_validator(mode="after")
    def validate_source_state_invariants(self) -> Self:
        """Guarantee dirty/unavailable trees never carry verified_commit_sha or local paths."""
        _assert_no_sensitive_patterns(self.source_label, field_name="source_label")
        if self.unavailable_reason is not None:
            _assert_no_sensitive_patterns(
                self.unavailable_reason, field_name="unavailable_reason"
            )

        if self.working_tree_state is GitWorkingTreeState.CLEAN:
            if self.has_uncommitted_changes is not False:
                raise ValueError("CLEAN working tree must set has_uncommitted_changes=False.")
            if self.verified_commit_sha is None:
                raise ValueError("CLEAN working tree requires verified_commit_sha.")
            if self.unavailable_reason is not None:
                raise ValueError("CLEAN working tree cannot set unavailable_reason.")
        elif self.working_tree_state is GitWorkingTreeState.DIRTY:
            if self.has_uncommitted_changes is not True:
                raise ValueError("DIRTY working tree must set has_uncommitted_changes=True.")
            if self.verified_commit_sha is not None:
                raise ValueError(
                    "DIRTY working tree cannot set verified_commit_sha to HEAD SHA."
                )
        else:
            if self.has_uncommitted_changes is not None:
                raise ValueError(
                    "UNAVAILABLE source state must set has_uncommitted_changes=None."
                )
            if self.verified_commit_sha is not None or self.base_head_sha is not None:
                raise ValueError("UNAVAILABLE source state cannot carry commit SHAs.")
            if self.unavailable_reason is None:
                raise ValueError("UNAVAILABLE source state requires unavailable_reason.")
        return self


class ReportDatasetMetadata(BaseModel):
    """Dataset identity metadata included in serialized reports."""

    model_config = ConfigDict(frozen=True)

    dataset_id: NonEmptyTerm
    dataset_version: NonEmptyTerm
    dataset_schema_version: NonEmptyTerm


class CaseDatabaseMutationSummary(BaseModel):
    """Sanitized per-case SQLite read-only verification and row-change counts."""

    model_config = ConfigDict(frozen=True)

    verified: bool
    mutated: bool
    inserted_rows: int = Field(default=0, ge=0)
    deleted_rows: int = Field(default=0, ge=0)
    updated_rows: int = Field(default=0, ge=0)
    total_changed_rows: int = Field(default=0, ge=0)

    @field_validator("verified", "mutated", mode="before")
    @classmethod
    def _validate_strict_bools(cls, value: Any, info: Any) -> bool:
        return _reject_strict_bool(value, field_name=info.field_name)

    @field_validator(
        "inserted_rows",
        "deleted_rows",
        "updated_rows",
        "total_changed_rows",
        mode="before",
    )
    @classmethod
    def _validate_strict_counts(cls, value: Any, info: Any) -> Any:
        return _reject_bool_int(value, field_name=info.field_name)

    @model_validator(mode="after")
    def validate_mutation_counts(self) -> Self:
        """Enforce exact row sum and strict mutated == (total_changed_rows > 0)."""
        expected_total = self.inserted_rows + self.deleted_rows + self.updated_rows
        if self.total_changed_rows != expected_total:
            raise ValueError(
                f"total_changed_rows ({self.total_changed_rows}) must equal "
                f"inserted + deleted + updated ({expected_total})."
            )
        expected_mutated = self.total_changed_rows > 0
        if self.mutated != expected_mutated:
            raise ValueError(
                f"mutated ({self.mutated}) must equal (total_changed_rows > 0) ({expected_mutated})."
            )
        return self


class ReportDatabaseIntegritySummary(BaseModel):
    """Sanitized suite-wide SQLite read-only verification and mutation summary."""

    model_config = ConfigDict(frozen=True)

    all_cases_verified: bool
    unverified_case_count: int = Field(default=0, ge=0)
    unverified_case_ids: tuple[NonEmptyTerm, ...] = ()
    mutated_case_count: int = Field(default=0, ge=0)
    mutated_case_ids: tuple[NonEmptyTerm, ...] = ()
    total_inserted: int = Field(default=0, ge=0)
    total_deleted: int = Field(default=0, ge=0)
    total_updated: int = Field(default=0, ge=0)
    total_changed_rows: int = Field(default=0, ge=0)

    @field_validator("all_cases_verified", mode="before")
    @classmethod
    def _validate_verified_bool(cls, value: Any) -> bool:
        return _reject_strict_bool(value, field_name="all_cases_verified")

    @field_validator(
        "unverified_case_count",
        "mutated_case_count",
        "total_inserted",
        "total_deleted",
        "total_updated",
        "total_changed_rows",
        mode="before",
    )
    @classmethod
    def _validate_counts(cls, value: Any, info: Any) -> Any:
        return _reject_bool_int(value, field_name=info.field_name)

    @model_validator(mode="after")
    def validate_integrity_totals(self) -> Self:
        """Ensure suite totals agree strictly with ID tuples and total_changed_rows."""
        if self.unverified_case_count != len(self.unverified_case_ids):
            raise ValueError("unverified_case_count must match len(unverified_case_ids).")
        if self.mutated_case_count != len(self.mutated_case_ids):
            raise ValueError("mutated_case_count must match len(mutated_case_ids).")
        if self.all_cases_verified and self.unverified_case_count > 0:
            raise ValueError("all_cases_verified cannot be True when unverified cases exist.")
        if self.total_changed_rows != (
            self.total_inserted + self.total_deleted + self.total_updated
        ):
            raise ValueError("total_changed_rows must equal inserted + deleted + updated.")
        return self


class ReportDeterminismSummary(BaseModel):
    """Sanitized suite-wide repeat-run determinism summary."""

    model_config = ConfigDict(frozen=True)

    repeat_runs: int = Field(ge=1)
    checked_case_count: int = Field(ge=0)
    consistent_case_count: int = Field(ge=0)
    inconsistent_case_ids: tuple[NonEmptyTerm, ...] = ()
    consistency_metric: MetricResult

    @field_validator("repeat_runs", "checked_case_count", "consistent_case_count", mode="before")
    @classmethod
    def _reject_bools(cls, value: Any, info: Any) -> Any:
        return _reject_bool_int(value, field_name=info.field_name)


class ReportCaseSummary(BaseModel):
    """Sanitized per-case report projection excluding all raw memory and provider prose."""

    model_config = ConfigDict(frozen=True)

    case_id: NonEmptyTerm
    category: NonEmptyTerm
    run_mode: RunModeValue
    execution_succeeded: bool
    exact_case_match: bool
    is_expected_uncaught_error: bool = False
    is_unexpected_failure: bool = False
    failure_category: RunnerFailureCategory = RunnerFailureCategory.NONE
    failure_stage: PipelineFailureStage | None = None
    raised_error_code: SafeErrorCode = None
    actual_status: NonEmptyTerm | None = None
    actual_overall_support_level: NonEmptyTerm | None = None
    actual_llm_calls_made: int | None = Field(default=None, ge=0, le=1)
    provider_error_raised: bool = False
    provider_error_code: SafeErrorCode = None
    provider_returned_fallback: bool = False
    database_integrity: CaseDatabaseMutationSummary | None = None
    determinism_consistent: bool | None = None
    determinism_signature_hashes: tuple[NonEmptyTerm, ...] = ()
    diagnostic_codes: tuple[ReportCaseDiagnosticCode, ...] = ()

    @field_validator(
        "execution_succeeded",
        "exact_case_match",
        "is_expected_uncaught_error",
        "is_unexpected_failure",
        "provider_error_raised",
        "provider_returned_fallback",
        mode="before",
    )
    @classmethod
    def _validate_bools(cls, value: Any, info: Any) -> bool:
        return _reject_strict_bool(value, field_name=info.field_name)

    @field_validator("determinism_consistent", mode="before")
    @classmethod
    def _validate_det_bool(cls, value: Any) -> bool | None:
        if value is None:
            return None
        return _reject_strict_bool(value, field_name="determinism_consistent")

    @model_validator(mode="after")
    def validate_case_consistency(self) -> Self:
        """Ensure failure flags and unexpected-failure flags cannot contradict."""
        if self.execution_succeeded and (
            self.is_unexpected_failure or self.is_expected_uncaught_error
        ):
            raise ValueError("Succeeded case cannot set unexpected/expected uncaught failure.")
        if not self.execution_succeeded and not (
            self.is_unexpected_failure ^ self.is_expected_uncaught_error
        ):
            raise ValueError(
                "Failed case must be either is_expected_uncaught_error or is_unexpected_failure."
            )
        return self


def _validate_comparison_attachment(value: Any) -> Any:
    if value is None:
        return None
    from app.evaluation.regression import BaselineComparisonReport

    if isinstance(value, BaselineComparisonReport):
        return value
    return BaselineComparisonReport.model_validate(value)


_VALID_DIAGNOSTIC_CODE_VALUES: frozenset[str] = frozenset(
    code.value for code in ReportCaseDiagnosticCode
)


def _validate_sanitized_metric_entry(metric: MetricResult, *, scope: str) -> None:
    if metric.undefined_reason is not None:
        _assert_no_sensitive_patterns(
            metric.undefined_reason, field_name=f"{scope}.undefined_reason"
        )
    if metric.diagnostic is not None:
        _assert_no_sensitive_patterns(
            metric.diagnostic, field_name=f"{scope}.diagnostic"
        )
        if metric.diagnostic not in _VALID_DIAGNOSTIC_CODE_VALUES:
            raise ValueError(
                f"{scope}.diagnostic {metric.diagnostic!r} must be an allowlisted ReportCaseDiagnosticCode."
            )


def _sanitize_metric_result(metric: MetricResult) -> MetricResult:
    diag = None
    if metric.diagnostic is not None:
        diag = map_diagnostic_to_code(metric.diagnostic).value
    if metric.undefined_reason is not None:
        _assert_no_sensitive_patterns(metric.undefined_reason, field_name="undefined_reason")
    return MetricResult(
        name=metric.name,
        group=metric.group,
        numerator=metric.numerator,
        denominator=metric.denominator,
        value=metric.value,
        applicable_case_count=metric.applicable_case_count,
        availability=metric.availability,
        undefined_reason=metric.undefined_reason,
        diagnostic=diag,
    )


class EvaluationReport(BaseModel):
    """Immutable, sanitized Stage 7.3.4 evaluation report model."""

    model_config = ConfigDict(frozen=True)

    report_schema_version: NonEmptyTerm = REPORT_SCHEMA_VERSION
    run_timestamp: AwareDatetime
    dataset: ReportDatasetMetadata
    run_mode: RunModeValue
    repeat_runs: int = Field(ge=1)
    source_fingerprint: SourceFingerprint
    execution_summary: BenchmarkExecutionSummary
    exact_match_passed_count: int = Field(ge=0)
    exact_match_total_count: int = Field(ge=0)
    mismatched_case_ids: tuple[NonEmptyTerm, ...] = ()
    failed_case_ids: tuple[NonEmptyTerm, ...] = ()
    database_integrity: ReportDatabaseIntegritySummary
    determinism: ReportDeterminismSummary
    suite_metrics: tuple[MetricResult, ...]
    category_metrics: tuple[CategoryEvaluationMetrics, ...]
    case_outcomes: tuple[ReportCaseSummary, ...]
    limitations: tuple[NonEmptyText, ...] = DEFAULT_EVALUATION_LIMITATIONS
    comparison: Annotated[Any, AfterValidator(_validate_comparison_attachment)] = None

    @field_validator("report_schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if not _REPORT_SCHEMA_RE.match(value):
            raise ValueError(
                f"Unsupported report_schema_version {value!r}; expected {REPORT_SCHEMA_VERSION!r}."
            )
        return value

    @field_validator("run_timestamp", mode="after")
    @classmethod
    def _normalize_timestamp_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    @field_validator("repeat_runs", "exact_match_passed_count", "exact_match_total_count", mode="before")
    @classmethod
    def _reject_bool_ints(cls, value: Any, info: Any) -> Any:
        return _reject_bool_int(value, field_name=info.field_name)

    @model_validator(mode="after")
    def validate_report_integrity(self) -> Self:
        """Enforce unique case/metric IDs, sanitized metric fields, and consistent totals."""
        for text in self.limitations:
            _assert_no_sensitive_patterns(text, field_name="limitations")

        seen_suite_metrics: set[str] = set()
        for metric in self.suite_metrics:
            if metric.name in seen_suite_metrics:
                raise ValueError(f"Duplicate metric {metric.name!r} in suite_metrics.")
            seen_suite_metrics.add(metric.name)
            _validate_sanitized_metric_entry(metric, scope=f"suite_metrics[{metric.name}]")

        seen_categories: set[str] = set()
        for cat in self.category_metrics:
            cat_key = str(cat.category)
            if cat_key in seen_categories:
                raise ValueError(f"Duplicate category {cat_key!r} in category_metrics.")
            seen_categories.add(cat_key)
            seen_cat_metrics: set[str] = set()
            for metric in cat.metrics:
                if metric.name in seen_cat_metrics:
                    raise ValueError(
                        f"Duplicate metric {metric.name!r} in category_metrics[{cat_key!r}]."
                    )
                seen_cat_metrics.add(metric.name)
                _validate_sanitized_metric_entry(
                    metric, scope=f"category_metrics[{cat_key}][{metric.name}]"
                )

        _validate_sanitized_metric_entry(
            self.determinism.consistency_metric,
            scope="determinism.consistency_metric",
        )

        seen_case_ids: set[str] = set()
        expected_inserted = 0
        expected_deleted = 0
        expected_updated = 0
        expected_mutated_ids: list[str] = []
        expected_unverified_ids: list[str] = []
        expected_mismatched_ids: list[str] = []
        expected_failed_ids: list[str] = []
        expected_succeeded = 0
        expected_failed_total = 0
        expected_uncaught = 0
        expected_unexpected = 0
        expected_db_mutation_cases = 0

        for case in self.case_outcomes:
            if case.case_id in seen_case_ids:
                raise ValueError(f"Duplicate case_id {case.case_id!r} in EvaluationReport.")
            seen_case_ids.add(case.case_id)

            if case.execution_succeeded:
                expected_succeeded += 1
            else:
                expected_failed_total += 1
            if case.is_expected_uncaught_error:
                expected_uncaught += 1
            if case.is_unexpected_failure:
                expected_unexpected += 1
                expected_failed_ids.append(case.case_id)
            if not case.exact_case_match:
                expected_mismatched_ids.append(case.case_id)

            case_has_mutation = case.failure_category is RunnerFailureCategory.DATABASE_MUTATION
            if case.database_integrity is None:
                expected_unverified_ids.append(case.case_id)
            else:
                dbi = case.database_integrity
                if not dbi.verified:
                    expected_unverified_ids.append(case.case_id)
                if dbi.mutated:
                    expected_mutated_ids.append(case.case_id)
                    case_has_mutation = True
                expected_inserted += dbi.inserted_rows
                expected_deleted += dbi.deleted_rows
                expected_updated += dbi.updated_rows
            if case_has_mutation:
                expected_db_mutation_cases += 1

        db_sum = self.database_integrity
        if (
            list(db_sum.unverified_case_ids) != expected_unverified_ids
            or list(db_sum.mutated_case_ids) != expected_mutated_ids
            or db_sum.total_inserted != expected_inserted
            or db_sum.total_deleted != expected_deleted
            or db_sum.total_updated != expected_updated
        ):
            raise ValueError(
                "ReportDatabaseIntegritySummary must exactly match per-case database_integrity summaries."
            )

        if list(self.mismatched_case_ids) != expected_mismatched_ids:
            raise ValueError(
                "mismatched_case_ids must exactly match case_outcomes where exact_case_match is False."
            )
        if list(self.failed_case_ids) != expected_failed_ids:
            raise ValueError(
                "failed_case_ids must exactly match case_outcomes where is_unexpected_failure is True."
            )

        es = self.execution_summary
        if (
            es.total_cases != len(self.case_outcomes)
            or es.succeeded_cases != expected_succeeded
            or es.failed_cases != expected_failed_total
            or es.expected_uncaught_error_cases != expected_uncaught
            or es.unexpected_failure_cases != expected_unexpected
            or es.database_mutation_cases != expected_db_mutation_cases
        ):
            raise ValueError(
                "execution_summary counts must exactly match case_outcomes."
            )

        if self.exact_match_total_count != len(self.case_outcomes):
            raise ValueError("exact_match_total_count must equal len(case_outcomes).")
        actual_passed = sum(1 for c in self.case_outcomes if c.exact_case_match)
        if self.exact_match_passed_count != actual_passed:
            raise ValueError(
                "exact_match_passed_count must equal count of exact_case_match cases."
            )

        expected_det_checked = sum(1 for c in self.case_outcomes if c.determinism_consistent is not None)
        expected_det_consistent = sum(1 for c in self.case_outcomes if c.determinism_consistent is True)
        expected_det_inconsistent = [
            c.case_id for c in self.case_outcomes if c.determinism_consistent is False
        ]
        if (
            self.determinism.repeat_runs != self.repeat_runs
            or self.determinism.checked_case_count != expected_det_checked
            or self.determinism.consistent_case_count != expected_det_consistent
            or list(self.determinism.inconsistent_case_ids) != expected_det_inconsistent
        ):
            raise ValueError(
                "ReportDeterminismSummary must exactly match repeat_runs and case_outcomes."
            )
        return self


_GIT_OVERRIDE_ENV_VARS: tuple[str, ...] = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CEILING_DIRECTORIES",
)


def _run_git(
    args: Sequence[str],
    *,
    cwd: Path,
    ceiling_dirs: Sequence[Path] = (),
) -> subprocess.CompletedProcess[str] | None:
    env = dict(os.environ)
    for var in _GIT_OVERRIDE_ENV_VARS:
        env.pop(var, None)
    if ceiling_dirs:
        deduped = tuple(dict.fromkeys(str(p) for p in ceiling_dirs))
        env["GIT_CEILING_DIRECTORIES"] = os.pathsep.join(deduped)
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None


def capture_source_fingerprint(
    *,
    repo_root: Path | None = None,
    include_git: bool = True,
) -> SourceFingerprint:
    """Capture git cleanliness/SHA safely without exposing paths, remotes, or secrets."""
    if type(include_git) is not bool:
        raise TypeError("include_git must be a bool.")
    if not include_git:
        return SourceFingerprint(
            working_tree_state=GitWorkingTreeState.UNAVAILABLE,
            has_uncommitted_changes=None,
            source_label="git-unavailable (disabled)",
            unavailable_reason="git_disabled",
        )

    explicit_root = repo_root is not None
    raw_cwd = Path(repo_root) if repo_root is not None else Path.cwd()
    if not raw_cwd.exists() or not raw_cwd.is_dir():
        return SourceFingerprint(
            working_tree_state=GitWorkingTreeState.UNAVAILABLE,
            has_uncommitted_changes=None,
            source_label="git-unavailable (not_a_git_repository)",
            unavailable_reason="not_a_git_repository",
        )

    ceiling_dirs: tuple[Path, ...] = ()
    if explicit_root:
        try:
            cwd = raw_cwd.resolve(strict=True)
        except (OSError, RuntimeError):
            return SourceFingerprint(
                working_tree_state=GitWorkingTreeState.UNAVAILABLE,
                has_uncommitted_changes=None,
                source_label="git-unavailable (not_a_git_repository)",
                unavailable_reason="not_a_git_repository",
            )
        norm_cwd = os.path.normcase(str(cwd))
        ceiling_dirs = tuple(
            p
            for p in dict.fromkeys((raw_cwd.parent, cwd.parent))
            if os.path.normcase(str(p)) != norm_cwd
        )
    else:
        cwd = raw_cwd

    inside = _run_git(
        ["rev-parse", "--is-inside-work-tree"],
        cwd=cwd,
        ceiling_dirs=ceiling_dirs,
    )
    if inside is None:
        return SourceFingerprint(
            working_tree_state=GitWorkingTreeState.UNAVAILABLE,
            has_uncommitted_changes=None,
            source_label="git-unavailable (git_not_found_or_timeout)",
            unavailable_reason="git_not_found_or_timeout",
        )
    if inside.returncode != 0 or inside.stdout.strip().lower() != "true":
        return SourceFingerprint(
            working_tree_state=GitWorkingTreeState.UNAVAILABLE,
            has_uncommitted_changes=None,
            source_label="git-unavailable (not_a_git_repository)",
            unavailable_reason="not_a_git_repository",
        )

    if explicit_root:
        toplevel_proc = _run_git(
            ["rev-parse", "--show-toplevel"],
            cwd=cwd,
            ceiling_dirs=ceiling_dirs,
        )
        if toplevel_proc is None or toplevel_proc.returncode != 0:
            return SourceFingerprint(
                working_tree_state=GitWorkingTreeState.UNAVAILABLE,
                has_uncommitted_changes=None,
                source_label="git-unavailable (not_a_git_repository)",
                unavailable_reason="not_a_git_repository",
            )
        raw_toplevel = toplevel_proc.stdout.strip()
        if not raw_toplevel:
            return SourceFingerprint(
                working_tree_state=GitWorkingTreeState.UNAVAILABLE,
                has_uncommitted_changes=None,
                source_label="git-unavailable (not_a_git_repository)",
                unavailable_reason="not_a_git_repository",
            )
        try:
            resolved_toplevel = Path(raw_toplevel).resolve(strict=True)
        except (OSError, RuntimeError):
            resolved_toplevel = Path(raw_toplevel).resolve(strict=False)
        if os.path.normcase(str(resolved_toplevel)) != os.path.normcase(str(cwd)):
            return SourceFingerprint(
                working_tree_state=GitWorkingTreeState.UNAVAILABLE,
                has_uncommitted_changes=None,
                source_label="git-unavailable (not_a_git_repository)",
                unavailable_reason="not_a_git_repository",
            )

    status_proc = _run_git(
        ["status", "--porcelain=v1"],
        cwd=cwd,
        ceiling_dirs=ceiling_dirs,
    )
    if status_proc is None or status_proc.returncode != 0:
        return SourceFingerprint(
            working_tree_state=GitWorkingTreeState.UNAVAILABLE,
            has_uncommitted_changes=None,
            source_label="git-unavailable (git_status_failed)",
            unavailable_reason="git_status_failed",
        )

    head_proc = _run_git(
        ["rev-parse", "HEAD"],
        cwd=cwd,
        ceiling_dirs=ceiling_dirs,
    )
    raw_head = head_proc.stdout.strip().lower() if head_proc and head_proc.returncode == 0 else None
    valid_head = raw_head if raw_head and _HEX_SHA_RE.match(raw_head) else None

    lines = [ln for ln in status_proc.stdout.splitlines() if ln.strip()]
    if not lines:
        if valid_head is None:
            return SourceFingerprint(
                working_tree_state=GitWorkingTreeState.UNAVAILABLE,
                has_uncommitted_changes=None,
                source_label="git-unavailable (no_head_commit)",
                unavailable_reason="no_head_commit",
            )
        return SourceFingerprint(
            working_tree_state=GitWorkingTreeState.CLEAN,
            has_uncommitted_changes=False,
            verified_commit_sha=valid_head,
            base_head_sha=None,
            staged_file_count=0,
            modified_file_count=0,
            untracked_file_count=0,
            source_label=f"git:{valid_head[:12]} (clean)",
        )

    staged = 0
    modified = 0
    untracked = 0
    for ln in lines:
        if ln.startswith("??"):
            untracked += 1
        else:
            if len(ln) >= 1 and ln[0] not in {" ", "?"}:
                staged += 1
            if len(ln) >= 2 and ln[1] not in {" ", "?"}:
                modified += 1

    base_label = f"base:{valid_head[:12]}" if valid_head else "unborn-head"
    return SourceFingerprint(
        working_tree_state=GitWorkingTreeState.DIRTY,
        has_uncommitted_changes=True,
        verified_commit_sha=None,
        base_head_sha=valid_head,
        staged_file_count=staged,
        modified_file_count=modified,
        untracked_file_count=untracked,
        source_label=f"dirty-working-tree ({base_label} + uncommitted changes)",
    )


def _project_case_database_summary(outcome: "CaseRunOutcome") -> CaseDatabaseMutationSummary:
    diff = outcome.db_diff
    total = diff.total_inserted + diff.total_deleted + diff.total_updated
    if diff.verified:
        return CaseDatabaseMutationSummary(
            verified=True,
            mutated=total > 0,
            inserted_rows=diff.total_inserted,
            deleted_rows=diff.total_deleted,
            updated_rows=diff.total_updated,
            total_changed_rows=total,
        )
    # When snapshot capture failed (runner sets verified=False, mutated=True, 0/0/0),
    # keep total_changed_rows == 0 and mutated == False while preserving verified=False
    # and RunnerFailureCategory.DATABASE_MUTATION on ReportCaseSummary.
    return CaseDatabaseMutationSummary(
        verified=False,
        mutated=total > 0,
        inserted_rows=diff.total_inserted,
        deleted_rows=diff.total_deleted,
        updated_rows=diff.total_updated,
        total_changed_rows=total,
    )


def build_evaluation_report(
    run_result: "BenchmarkRunResult",
    *,
    run_timestamp: datetime | None = None,
    source_fingerprint: SourceFingerprint | None = None,
    include_git: bool = True,
    repo_root: Path | None = None,
    additional_limitations: Sequence[str] = (),
) -> EvaluationReport:
    """Construct a sanitized, immutable EvaluationReport from a Stage 7.3.3 BenchmarkRunResult."""
    from app.evaluation.runner import BenchmarkRunResult

    if not isinstance(run_result, BenchmarkRunResult):
        raise TypeError("run_result must be a BenchmarkRunResult instance.")
    if source_fingerprint is not None and not isinstance(source_fingerprint, SourceFingerprint):
        raise TypeError("source_fingerprint must be a SourceFingerprint instance or None.")

    ts = (
        run_timestamp.astimezone(timezone.utc)
        if run_timestamp is not None
        else datetime.now(timezone.utc)
    )
    fingerprint = (
        source_fingerprint
        if source_fingerprint is not None
        else capture_source_fingerprint(repo_root=repo_root, include_git=include_git)
    )

    case_summaries: list[ReportCaseSummary] = []
    mismatched_ids: list[str] = []
    failed_ids: list[str] = []
    mutated_ids: list[str] = []
    unverified_ids: list[str] = []
    inconsistent_det_ids: list[str] = []
    checked_det_count = 0
    consistent_det_count = 0
    total_ins = 0
    total_del = 0
    total_upd = 0

    for outcome in run_result.case_outcomes:
        expected_uncaught_flag = False
        try:
            expected_uncaught_flag = bool(
                outcome.normalized_execution.case.expected.expected_uncaught_provider_error
            )
            expected_err_code = outcome.normalized_execution.case.expected.expected_error_code
        except AttributeError:
            expected_err_code = None

        is_expected_uncaught = bool(
            not outcome.execution_succeeded
            and expected_uncaught_flag
            and outcome.failure_category is RunnerFailureCategory.PROVIDER
            and outcome.raised_error_code == expected_err_code
        )
        is_unexpected_failure = bool(not outcome.execution_succeeded and not is_expected_uncaught)

        db_summary = _project_case_database_summary(outcome)
        if not db_summary.verified:
            unverified_ids.append(outcome.case_id)
        if db_summary.mutated:
            mutated_ids.append(outcome.case_id)
        total_ins += db_summary.inserted_rows
        total_del += db_summary.deleted_rows
        total_upd += db_summary.updated_rows

        if not outcome.case_metrics.exact_case_match:
            mismatched_ids.append(outcome.case_id)
        if is_unexpected_failure:
            failed_ids.append(outcome.case_id)

        det_consistent = outcome.determinism.consistent
        if det_consistent is not None:
            checked_det_count += 1
            if det_consistent:
                consistent_det_count += 1
            else:
                inconsistent_det_ids.append(outcome.case_id)

        diag_codes = tuple(
            dict.fromkeys(map_diagnostic_to_code(d) for d in outcome.case_metrics.diagnostics)
        )
        case_summaries.append(
            ReportCaseSummary(
                case_id=outcome.case_id,
                category=outcome.category,
                run_mode=outcome.run_mode,
                execution_succeeded=outcome.execution_succeeded,
                exact_case_match=outcome.case_metrics.exact_case_match,
                is_expected_uncaught_error=is_expected_uncaught,
                is_unexpected_failure=is_unexpected_failure,
                failure_category=outcome.failure_category,
                failure_stage=outcome.failure_stage,
                raised_error_code=_validate_safe_error_code(outcome.raised_error_code),
                actual_status=outcome.actual_status,
                actual_overall_support_level=outcome.actual_overall_support_level,
                actual_llm_calls_made=outcome.actual_llm_calls_made,
                provider_error_raised=outcome.provider_telemetry.error_raised,
                provider_error_code=_validate_safe_error_code(
                    outcome.provider_telemetry.error_code
                ),
                provider_returned_fallback=outcome.provider_telemetry.returned_fallback,
                database_integrity=db_summary,
                determinism_consistent=det_consistent,
                determinism_signature_hashes=outcome.determinism.signature_hashes,
                diagnostic_codes=diag_codes,
            )
        )

    sanitized_suite_metrics = tuple(
        _sanitize_metric_result(m) for m in run_result.suite_metrics.metrics
    )
    sanitized_categories = tuple(
        CategoryEvaluationMetrics(
            category=cat.category,
            case_count=cat.case_count,
            metrics=tuple(_sanitize_metric_result(m) for m in cat.metrics),
        )
        for cat in run_result.suite_metrics.by_category
    )
    det_metric = next(
        (m for m in sanitized_suite_metrics if m.name == "determinism_consistency_rate"),
        MetricResult(
            name="determinism_consistency_rate",
            group=MetricGroup.OPERATIONAL_RELIABILITY,
            numerator=0,
            denominator=0,
            value=None,
            applicable_case_count=0,
            availability=MetricAvailability.UNDEFINED_ZERO_DENOMINATOR,
            undefined_reason="Fewer than 2 determinism signatures supplied for any case.",
        ),
    )

    limitations = (*DEFAULT_EVALUATION_LIMITATIONS, *(item for item in additional_limitations if item.strip()))
    exact_passed = sum(1 for c in case_summaries if c.exact_case_match)

    return EvaluationReport(
        report_schema_version=REPORT_SCHEMA_VERSION,
        run_timestamp=ts,
        dataset=ReportDatasetMetadata(
            dataset_id=run_result.dataset_id,
            dataset_version=run_result.dataset_version,
            dataset_schema_version=run_result.schema_version,
        ),
        run_mode=run_result.run_mode,
        repeat_runs=run_result.repeat_runs,
        source_fingerprint=fingerprint,
        execution_summary=run_result.summary,
        exact_match_passed_count=exact_passed,
        exact_match_total_count=len(case_summaries),
        mismatched_case_ids=tuple(mismatched_ids),
        failed_case_ids=tuple(failed_ids),
        database_integrity=ReportDatabaseIntegritySummary(
            all_cases_verified=(len(unverified_ids) == 0),
            unverified_case_count=len(unverified_ids),
            unverified_case_ids=tuple(unverified_ids),
            mutated_case_count=len(mutated_ids),
            mutated_case_ids=tuple(mutated_ids),
            total_inserted=total_ins,
            total_deleted=total_del,
            total_updated=total_upd,
            total_changed_rows=total_ins + total_del + total_upd,
        ),
        determinism=ReportDeterminismSummary(
            repeat_runs=run_result.repeat_runs,
            checked_case_count=checked_det_count,
            consistent_case_count=consistent_det_count,
            inconsistent_case_ids=tuple(inconsistent_det_ids),
            consistency_metric=det_metric,
        ),
        suite_metrics=sanitized_suite_metrics,
        category_metrics=sanitized_categories,
        case_outcomes=tuple(case_summaries),
        limitations=limitations,
    )


def _check_no_nonfinite_json(obj: Any) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("JSON cannot contain NaN or Infinity values.")
    elif isinstance(obj, dict):
        for v in obj.values():
            _check_no_nonfinite_json(v)
    elif isinstance(obj, list):
        for item in obj:
            _check_no_nonfinite_json(item)


def export_evaluation_report_json(report: EvaluationReport, *, indent: int = 2) -> str:
    """Serialize a validated EvaluationReport deterministically with sorted keys and no NaN/Inf."""
    if not isinstance(report, EvaluationReport):
        raise TypeError("report must be an EvaluationReport instance.")
    validated = EvaluationReport.model_validate(report.model_dump())
    payload = validated.model_dump(mode="json")
    _check_no_nonfinite_json(payload)
    return json.dumps(
        payload,
        indent=indent,
        sort_keys=True,
        allow_nan=False,
        ensure_ascii=False,
    )


def save_evaluation_report_json(
    report: EvaluationReport,
    path: Path | str,
    *,
    indent: int = 2,
) -> Path:
    """Write a deterministic JSON evaluation report to UTF-8 disk file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(export_evaluation_report_json(report, indent=indent), encoding="utf-8")
    return target


def load_evaluation_report_json(raw_json: str) -> EvaluationReport:
    """Strictly parse and validate an EvaluationReport from JSON rejecting NaN/Infinity."""
    if not isinstance(raw_json, str):
        raise TypeError("raw_json must be a str.")

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant {token!r} is forbidden.")

    parsed = json.loads(raw_json, parse_constant=_reject_constant)
    return EvaluationReport.model_validate(parsed)


def load_evaluation_report_file(path: Path | str) -> EvaluationReport:
    """Load and strictly validate an EvaluationReport from a UTF-8 JSON file."""
    raw = Path(path).read_text(encoding="utf-8")
    return load_evaluation_report_json(raw)


def _fmt_metric_value(metric: MetricResult) -> str:
    if metric.availability is MetricAvailability.UNDEFINED_ZERO_DENOMINATOR or metric.value is None:
        return f"UNDEFINED (zero denominator: {metric.undefined_reason})"
    return f"{metric.value:.4f} ({metric.numerator}/{metric.denominator})"


def render_evaluation_report_markdown(
    report: EvaluationReport,
    *,
    max_mismatched_cases: int = 50,
) -> str:
    """Render an EvaluationReport deterministically to Markdown from sanitized fields only."""
    if not isinstance(report, EvaluationReport):
        raise TypeError("report must be an EvaluationReport instance.")
    if type(max_mismatched_cases) is bool or max_mismatched_cases < 1:
        raise ValueError("max_mismatched_cases must be a positive int.")

    lines: list[str] = []
    lines.append(f"# MemoryMesh Evaluation Report — `{report.dataset.dataset_id}`")
    lines.append("")

    # 1. Executive Summary
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(f"- **Dataset:** `{report.dataset.dataset_id}` v`{report.dataset.dataset_version}` (dataset schema `{report.dataset.dataset_schema_version}`)")
    lines.append(f"- **Run Mode:** `{report.run_mode}` (repeat runs: `{report.repeat_runs}`)")
    lines.append(f"- **Execution Outcomes:** `{report.execution_summary.succeeded_cases}/{report.execution_summary.total_cases}` succeeded (`{report.execution_summary.unexpected_failure_cases}` unexpected failures, `{report.execution_summary.expected_uncaught_error_cases}` expected uncaught provider errors)")
    lines.append(f"- **Exact-Match Rate:** `{report.exact_match_passed_count}/{report.exact_match_total_count}` cases matched all structured expectations")
    lines.append(f"- **Database Integrity:** `all_cases_verified={report.database_integrity.all_cases_verified}`, mutated cases=`{report.database_integrity.mutated_case_count}`, unverified cases=`{report.database_integrity.unverified_case_count}`, total changed rows=`{report.database_integrity.total_changed_rows}`")
    lines.append(f"- **Determinism:** `{_fmt_metric_value(report.determinism.consistency_metric)}`")
    if report.comparison is not None:
        cmp = report.comparison
        lines.append(
            f"- **Baseline Regression Check:** `overall_passed={cmp.overall_passed}`, "
            f"compatibility=`{cmp.compatibility.status}`, "
            f"confirmed_regressions=`{cmp.regression_count}`, "
            f"improvements=`{cmp.improvement_count}`, "
            f"incomparable=`{cmp.incomparable_count}`"
        )
    lines.append("")

    # 2. Benchmark Configuration & Reproducibility
    lines.append("## Benchmark Configuration & Reproducibility")
    lines.append("")
    lines.append("| Property | Value |")
    lines.append("|---|---|")
    lines.append(f"| Report Schema Version | `{report.report_schema_version}` |")
    lines.append(f"| Run Timestamp (UTC) | `{report.run_timestamp.isoformat()}` |")
    lines.append(f"| Dataset ID / Version | `{report.dataset.dataset_id}` / `{report.dataset.dataset_version}` |")
    lines.append(f"| Run Mode | `{report.run_mode}` |")
    lines.append(f"| Source State | `{report.source_fingerprint.working_tree_state}` |")
    lines.append(f"| Source Label | `{report.source_fingerprint.source_label}` |")
    lines.append(
        f"| Verified Clean Commit SHA | `{report.source_fingerprint.verified_commit_sha or 'None (dirty or unavailable)'}` |"
    )
    lines.append(
        f"| Uncommitted Changes | `{report.source_fingerprint.has_uncommitted_changes}` |"
    )
    lines.append(f"| LLM Calls / Provider Invocations | `{report.execution_summary.total_llm_calls_made}` / `{report.execution_summary.total_provider_invocations}` |")
    lines.append("")

    # 3. Known Limitations
    lines.append("## Known Limitations & Scope")
    lines.append("")
    for item in report.limitations:
        lines.append(f"- {item}")
    lines.append("")

    # 4. Key Metrics by Group
    lines.append("## Key Metrics")
    lines.append("")
    by_group: dict[str, list[MetricResult]] = {}
    for metric in report.suite_metrics:
        by_group.setdefault(str(metric.group), []).append(metric)

    group_order = [g.value for g in MetricGroup]
    for group_name in group_order:
        metrics_in_group = by_group.get(group_name, [])
        if not metrics_in_group:
            continue
        lines.append(f"### {group_name}")
        lines.append("")
        lines.append("| Metric | Value | Applicable Cases |")
        lines.append("|---|---|---|")
        for m in metrics_in_group:
            lines.append(f"| `{m.name}` | {_fmt_metric_value(m)} | {m.applicable_case_count} |")
        lines.append("")

    # 5. Category-Level Results
    lines.append("## Category-Level Results")
    lines.append("")
    lines.append("| Category | Cases | exact_case_outcome_match_rate | subquery_outcome_accuracy | answerability_alignment_rate |")
    lines.append("|---|---|---|---|---|")
    for cat in report.category_metrics:
        m_map = {m.name: m for m in cat.metrics}

        def _fmt_cat(metric_name: str) -> str:
            m = m_map.get(metric_name)
            if m is None or m.availability is MetricAvailability.UNDEFINED_ZERO_DENOMINATOR or m.value is None:
                return "n/a"
            return _fmt_metric_value(m)

        lines.append(
            f"| `{cat.category}` | {cat.case_count} | "
            f"{_fmt_cat('exact_case_outcome_match_rate')} | "
            f"{_fmt_cat('subquery_outcome_accuracy')} | "
            f"{_fmt_cat('answerability_alignment_rate')} |"
        )
    lines.append("")

    # 6. Failed or Mismatched Cases
    lines.append("## Failed or Mismatched Cases")
    lines.append("")
    flagged = [
        c
        for c in report.case_outcomes
        if (not c.exact_case_match)
        or c.is_unexpected_failure
        or c.database_integrity is None
        or c.database_integrity.mutated
        or (not c.database_integrity.verified)
        or c.determinism_consistent is False
    ]
    if not flagged:
        lines.append(
            "All executed benchmark cases passed without mismatches, failures, unverified DB snapshots, or determinism divergence."
        )
    else:
        lines.append("| Case ID | Category | Succeeded | Exact Match | Failure Category | Diagnostic Codes |")
        lines.append("|---|---|---|---|---|---|")
        for c in flagged[:max_mismatched_cases]:
            code_items = [code.value for code in c.diagnostic_codes]
            if c.database_integrity is None:
                code_items.append("db_snapshot_missing")
            elif not c.database_integrity.verified:
                code_items.append("db_snapshot_unverified")
            if c.database_integrity is not None and c.database_integrity.mutated:
                code_items.append("db_mutated")
            if c.determinism_consistent is False and "determinism_divergence" not in code_items:
                code_items.append("determinism_divergence")
            codes = ", ".join(code_items) or "none"
            lines.append(
                f"| `{c.case_id}` | `{c.category}` | `{c.execution_succeeded}` | "
                f"`{c.exact_case_match}` | `{c.failure_category}` | {codes} |"
            )
        if len(flagged) > max_mismatched_cases:
            lines.append(f"\n_({len(flagged) - max_mismatched_cases} additional flagged cases truncated)_")
    lines.append("")

    # 7. Regression Findings (when BaselineComparisonReport attached)
    if report.comparison is not None:
        from app.evaluation.regression import render_comparison_markdown_section

        lines.extend(render_comparison_markdown_section(report.comparison))

    return "\n".join(lines).rstrip() + "\n"


def save_evaluation_report_markdown(
    report: EvaluationReport,
    path: Path | str,
    *,
    max_mismatched_cases: int = 50,
) -> Path:
    """Write a deterministic Markdown evaluation report to a UTF-8 file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        render_evaluation_report_markdown(report, max_mismatched_cases=max_mismatched_cases),
        encoding="utf-8",
    )
    return target
