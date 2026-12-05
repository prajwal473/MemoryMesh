"""Offline tests for Stage 7.3.4 evaluation reports, baseline comparison, and regression detection."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from pydantic import ValidationError
import pytest

from app.evaluation import (
    COMPARISON_SCHEMA_VERSION,
    DEFAULT_BENCHMARK_AS_OF,
    METRIC_DIRECTIONS,
    METRIC_NAMES,
    REPORT_SCHEMA_VERSION,
    BaselineCompatibilityReport,
    BaselineComparisonReport,
    BenchmarkExecutionSummary,
    BenchmarkRunner,
    BenchmarkRunnerConfig,
    CaseDatabaseMutationChangeKind,
    CaseDatabaseMutationSummary,
    CategoryEvaluationMetrics,
    CompatibilityStatus,
    EvaluationReport,
    EvaluationRunMode,
    GitWorkingTreeState,
    MetricAvailability,
    MetricChangeStatus,
    MetricDirection,
    MetricGroup,
    MetricResult,
    PipelineFailureStage,
    RegressionThresholds,
    ReportCaseDiagnosticCode,
    ReportCaseSummary,
    ReportDatabaseIntegritySummary,
    ReportDatasetMetadata,
    ReportDeterminismSummary,
    RunnerFailureCategory,
    SourceFingerprint,
    attach_comparison_to_report,
    build_evaluation_report,
    build_stage7_core_suite,
    capture_source_fingerprint,
    check_baseline_compatibility,
    compare_evaluation_reports,
    export_evaluation_report_json,
    load_evaluation_report_file,
    load_evaluation_report_json,
    render_evaluation_report_markdown,
    save_evaluation_report_json,
    save_evaluation_report_markdown,
)
from app.evaluation.metrics import CaseEvaluationMetrics

FIXED_TS = datetime(2026, 12, 4, 18, 0, tzinfo=timezone.utc)
CLEAN_SHA = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"


def _make_clean_source() -> SourceFingerprint:
    return SourceFingerprint(
        working_tree_state=GitWorkingTreeState.CLEAN,
        has_uncommitted_changes=False,
        verified_commit_sha=CLEAN_SHA,
        base_head_sha=None,
        staged_file_count=0,
        modified_file_count=0,
        untracked_file_count=0,
        source_label=f"git:{CLEAN_SHA[:12]} (clean)",
    )


def _make_metric(
    name: str,
    group: MetricGroup,
    numerator: int,
    denominator: int,
    *,
    applicable_case_count: int = 1,
    zero_reason: str = "No applicable cases.",
) -> MetricResult:
    if denominator == 0:
        return MetricResult(
            name=name,
            group=group,
            numerator=0,
            denominator=0,
            value=None,
            applicable_case_count=applicable_case_count,
            availability=MetricAvailability.UNDEFINED_ZERO_DENOMINATOR,
            undefined_reason=zero_reason,
        )
    return MetricResult(
        name=name,
        group=group,
        numerator=numerator,
        denominator=denominator,
        value=numerator / denominator,
        applicable_case_count=applicable_case_count,
        availability=MetricAvailability.AVAILABLE,
    )


def _make_synthetic_case_summary(
    case_id: str,
    *,
    category: str = "current_factual",
    execution_succeeded: bool = True,
    exact_case_match: bool = True,
    is_expected_uncaught_error: bool = False,
    is_unexpected_failure: bool = False,
    failure_category: RunnerFailureCategory = RunnerFailureCategory.NONE,
    db_summary: CaseDatabaseMutationSummary | None = None,
    has_db_summary: bool = True,
) -> ReportCaseSummary:
    effective_db = (
        db_summary
        if not has_db_summary or db_summary is not None
        else CaseDatabaseMutationSummary(
            verified=True,
            mutated=False,
            inserted_rows=0,
            deleted_rows=0,
            updated_rows=0,
            total_changed_rows=0,
        )
    )
    return ReportCaseSummary(
        case_id=case_id,
        category=category,
        run_mode="offline_fake",
        execution_succeeded=execution_succeeded,
        exact_case_match=exact_case_match,
        is_expected_uncaught_error=is_expected_uncaught_error,
        is_unexpected_failure=is_unexpected_failure,
        failure_category=failure_category,
        actual_status="completed" if execution_succeeded else None,
        actual_overall_support_level="supported" if execution_succeeded else None,
        actual_llm_calls_made=1 if execution_succeeded else None,
        database_integrity=effective_db,
    )


def _make_synthetic_report(
    cases: tuple[ReportCaseSummary, ...],
    *,
    metrics: tuple[MetricResult, ...] | None = None,
    dataset_id: str = "synthetic-suite",
    dataset_version: str = "1.0.0",
    dataset_schema_version: str = "1.0",
    run_mode: str = "offline_fake",
    repeat_runs: int = 1,
    source_fingerprint: SourceFingerprint | None = None,
) -> EvaluationReport:
    if metrics is None:
        metrics = (
            _make_metric(
                "exact_case_outcome_match_rate",
                MetricGroup.ANSWER_CORRECTNESS,
                sum(1 for c in cases if c.exact_case_match),
                len(cases),
                applicable_case_count=len(cases),
            ),
            _make_metric(
                "citation_precision",
                MetricGroup.CITATION_QUALITY,
                len(cases),
                len(cases),
                applicable_case_count=len(cases),
            ),
            _make_metric(
                "retracted_fact_leakage_rate",
                MetricGroup.GROUNDING_AND_HALLUCINATION,
                0,
                len(cases),
                applicable_case_count=len(cases),
            ),
            _make_metric(
                "rejected_claim_rate",
                MetricGroup.GROUNDING_AND_HALLUCINATION,
                0,
                len(cases),
                applicable_case_count=len(cases),
            ),
            _make_metric(
                "determinism_consistency_rate",
                MetricGroup.OPERATIONAL_RELIABILITY,
                0,
                0,
                applicable_case_count=0,
                zero_reason="Fewer than 2 determinism signatures supplied for any case.",
            ),
        )

    unverified_ids = tuple(
        c.case_id
        for c in cases
        if c.database_integrity is None or not c.database_integrity.verified
    )
    mutated_ids = tuple(
        c.case_id
        for c in cases
        if c.database_integrity is not None and c.database_integrity.mutated
    )
    ins = sum(c.database_integrity.inserted_rows for c in cases if c.database_integrity)
    dele = sum(c.database_integrity.deleted_rows for c in cases if c.database_integrity)
    upd = sum(c.database_integrity.updated_rows for c in cases if c.database_integrity)
    succeeded = sum(1 for c in cases if c.execution_succeeded)
    failed = len(cases) - succeeded
    unexpected_fail = sum(1 for c in cases if c.is_unexpected_failure)
    exp_uncaught = sum(1 for c in cases if c.is_expected_uncaught_error)

    return EvaluationReport(
        report_schema_version=REPORT_SCHEMA_VERSION,
        run_timestamp=FIXED_TS,
        dataset=ReportDatasetMetadata(
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            dataset_schema_version=dataset_schema_version,
        ),
        run_mode=run_mode,
        repeat_runs=repeat_runs,
        source_fingerprint=source_fingerprint or _make_clean_source(),
        execution_summary=BenchmarkExecutionSummary(
            total_cases=len(cases),
            succeeded_cases=succeeded,
            failed_cases=failed,
            expected_uncaught_error_cases=exp_uncaught,
            unexpected_failure_cases=unexpected_fail,
            database_mutation_cases=len(mutated_ids),
        ),
        exact_match_passed_count=sum(1 for c in cases if c.exact_case_match),
        exact_match_total_count=len(cases),
        mismatched_case_ids=tuple(c.case_id for c in cases if not c.exact_case_match),
        failed_case_ids=tuple(c.case_id for c in cases if c.is_unexpected_failure),
        database_integrity=ReportDatabaseIntegritySummary(
            all_cases_verified=(len(unverified_ids) == 0),
            unverified_case_count=len(unverified_ids),
            unverified_case_ids=unverified_ids,
            mutated_case_count=len(mutated_ids),
            mutated_case_ids=mutated_ids,
            total_inserted=ins,
            total_deleted=dele,
            total_updated=upd,
            total_changed_rows=ins + dele + upd,
        ),
        determinism=ReportDeterminismSummary(
            repeat_runs=repeat_runs,
            checked_case_count=0,
            consistent_case_count=0,
            consistency_metric=metrics[-1]
            if metrics and metrics[-1].name == "determinism_consistency_rate"
            else _make_metric(
                "determinism_consistency_rate",
                MetricGroup.OPERATIONAL_RELIABILITY,
                0,
                0,
                applicable_case_count=0,
            ),
        ),
        suite_metrics=metrics,
        category_metrics=(
            CategoryEvaluationMetrics(
                category="current_factual",
                case_count=len(cases),
                metrics=(
                    _make_metric(
                        "exact_case_outcome_match_rate",
                        MetricGroup.ANSWER_CORRECTNESS,
                        sum(1 for c in cases if c.exact_case_match),
                        len(cases),
                        applicable_case_count=len(cases),
                    ),
                    _make_metric(
                        "subquery_outcome_accuracy",
                        MetricGroup.ANSWER_CORRECTNESS,
                        sum(1 for c in cases if c.exact_case_match),
                        len(cases),
                        applicable_case_count=len(cases),
                    ),
                    _make_metric(
                        "answerability_alignment_rate",
                        MetricGroup.ANSWER_CORRECTNESS,
                        len(cases),
                        len(cases),
                        applicable_case_count=len(cases),
                    ),
                ),
            ),
        ),
        case_outcomes=cases,
    )


def test_end_to_end_core_suite_report_json_and_markdown_roundtrip(tmp_path: Path) -> None:
    """Real BenchmarkRunResult converts to a deterministic JSON/Markdown EvaluationReport."""
    suite = build_stage7_core_suite()
    run_result = BenchmarkRunner().run(suite)
    report = build_evaluation_report(
        run_result,
        run_timestamp=FIXED_TS,
        source_fingerprint=_make_clean_source(),
    )

    assert report.report_schema_version == REPORT_SCHEMA_VERSION
    assert report.dataset.dataset_id == suite.dataset_id
    assert report.dataset.dataset_version == suite.dataset_version
    assert report.exact_match_passed_count == 20
    assert report.exact_match_total_count == 21
    assert report.mismatched_case_ids == ("adv_02_cross_subquery_and_prose",)
    assert report.database_integrity.all_cases_verified is True
    assert report.database_integrity.mutated_case_count == 0
    assert len(report.suite_metrics) == 51

    json_a = export_evaluation_report_json(report)
    json_b = export_evaluation_report_json(report)
    assert json_a == json_b

    parsed_dict = json.loads(json_a)
    assert parsed_dict["report_schema_version"] == "1.0"
    # Zero-denominator metrics stay null rather than silently 0.0
    det_json = next(
        m for m in parsed_dict["suite_metrics"] if m["name"] == "determinism_consistency_rate"
    )
    assert det_json["value"] is None
    assert det_json["availability"] == "undefined_zero_denominator"
    assert det_json["undefined_reason"]

    loaded = load_evaluation_report_json(json_a)
    assert loaded == report

    json_path = save_evaluation_report_json(report, tmp_path / "report.json")
    assert load_evaluation_report_file(json_path) == report

    comparison = compare_evaluation_reports(report, report)
    assert comparison.overall_passed is True
    assert comparison.compatibility.status is CompatibilityStatus.COMPATIBLE
    attached = attach_comparison_to_report(report, comparison)
    assert load_evaluation_report_json(export_evaluation_report_json(attached)) == attached

    md = render_evaluation_report_markdown(attached)
    md_path = save_evaluation_report_markdown(attached, tmp_path / "report.md")
    assert md_path.read_text(encoding="utf-8") == md
    assert "## Executive Summary" in md
    assert "## Benchmark Configuration & Reproducibility" in md
    assert "## Known Limitations & Scope" in md
    assert "synthetic" in md.lower()
    assert "## Key Metrics" in md
    assert "## Category-Level Results" in md
    assert "## Failed or Mismatched Cases" in md
    assert "adv_02_cross_subquery_and_prose" in md
    assert "## Baseline Comparison & Regression Findings" in md
    assert "UNDEFINED (zero denominator:" in md


def test_json_rejects_nan_infinity_and_bad_schema_version() -> None:
    """Non-finite JSON tokens and unsupported schema versions are strictly rejected."""
    report = _make_synthetic_report((_make_synthetic_case_summary("case_a"),))
    raw = export_evaluation_report_json(report)
    bad_nan = raw.replace('"value": 1.0', '"value": NaN', 1)
    with pytest.raises(ValueError):
        load_evaluation_report_json(bad_nan)

    bad_inf = raw.replace('"value": 1.0', '"value": Infinity', 1)
    with pytest.raises(ValueError):
        load_evaluation_report_json(bad_inf)

    bad_ver = raw.replace('"report_schema_version": "1.0"', '"report_schema_version": "2.0"', 1)
    with pytest.raises(ValidationError):
        load_evaluation_report_json(bad_ver)


def test_case_database_mutation_summary_and_runner_projection_invariants() -> None:
    """Enforce mutated == (total_changed_rows > 0), exact sum, strict ints/bools, and runner line 787."""
    # 1. mutated=True with zero changed rows -> rejected
    with pytest.raises(ValidationError):
        CaseDatabaseMutationSummary(
            verified=True,
            mutated=True,
            inserted_rows=0,
            deleted_rows=0,
            updated_rows=0,
            total_changed_rows=0,
        )

    # 2. mutated=False with positive changed rows -> rejected
    with pytest.raises(ValidationError):
        CaseDatabaseMutationSummary(
            verified=True,
            mutated=False,
            inserted_rows=1,
            deleted_rows=0,
            updated_rows=0,
            total_changed_rows=1,
        )

    # 3. total_changed_rows mismatch -> rejected
    with pytest.raises(ValidationError):
        CaseDatabaseMutationSummary(
            verified=True,
            mutated=True,
            inserted_rows=1,
            deleted_rows=1,
            updated_rows=0,
            total_changed_rows=3,
        )

    # 4. bool rejected in int counts
    with pytest.raises(ValidationError):
        CaseDatabaseMutationSummary(
            verified=True,
            mutated=True,
            inserted_rows=True,  # type: ignore[arg-type]
            deleted_rows=0,
            updated_rows=0,
            total_changed_rows=1,
        )

    # 5. Projection of runner.py line 787 (DatabaseDiffSummary(verified=False, mutated=True, 0/0/0))
    from app.evaluation import BenchmarkCase, BenchmarkSuite
    from app.evaluation.runner import DatabaseDiffSummary, BenchmarkRunResult, CaseDeterminismRecord, CaseRunOutcome, ProviderInvocationTelemetry

    suite = build_stage7_core_suite()
    c0 = suite.cases[0]
    subset = BenchmarkSuite(
        dataset_id="proj_suite",
        dataset_version="1.0.0",
        description="Snapshot failure projection check.",
        default_as_of=DEFAULT_BENCHMARK_AS_OF,
        cases=(c0,),
    )
    normal_res = BenchmarkRunner().run(subset)
    orig_out = normal_res.case_outcomes[0]
    err_out = CaseRunOutcome(
        case_id=orig_out.case_id,
        category=orig_out.category,
        run_mode=orig_out.run_mode,
        execution_succeeded=False,
        failure_category=RunnerFailureCategory.DATABASE_MUTATION,
        failure_stage=PipelineFailureStage.UNKNOWN,
        raised_error_code="SNAPSHOT_ERROR",
        provider_telemetry=ProviderInvocationTelemetry(),
        db_diff=DatabaseDiffSummary(verified=False, mutated=True),
        determinism=CaseDeterminismRecord(repeat_runs=1, consistent=None),
        case_metrics=orig_out.case_metrics,
        normalized_execution=orig_out.normalized_execution,
    )
    synth_res = BenchmarkRunResult(
        dataset_id="proj_suite",
        dataset_version="1.0.0",
        schema_version="1.0",
        run_mode="offline_fake",
        repeat_runs=1,
        summary=BenchmarkExecutionSummary(
            total_cases=1,
            succeeded_cases=0,
            failed_cases=1,
            unexpected_failure_cases=1,
            database_mutation_cases=1,
        ),
        case_outcomes=(err_out,),
        suite_metrics=normal_res.suite_metrics,
    )
    projected = build_evaluation_report(
        synth_res, run_timestamp=FIXED_TS, source_fingerprint=_make_clean_source()
    )
    proj_db = projected.case_outcomes[0].database_integrity
    assert proj_db is not None
    assert proj_db.verified is False
    assert proj_db.mutated is False
    assert proj_db.total_changed_rows == 0
    assert projected.database_integrity.all_cases_verified is False
    assert projected.case_outcomes[0].failure_category is RunnerFailureCategory.DATABASE_MUTATION


def test_source_fingerprinting_clean_dirty_and_unavailable(tmp_path: Path) -> None:
    """Dirty working trees never expose verified_commit_sha; non-git/disabled degrade cleanly."""
    with pytest.raises(ValidationError):
        SourceFingerprint(
            working_tree_state=GitWorkingTreeState.DIRTY,
            has_uncommitted_changes=True,
            verified_commit_sha=CLEAN_SHA,
            source_label="invalid-dirty-with-verified-sha",
        )

    non_git = tmp_path / "non_git"
    non_git.mkdir()
    fp_non_git = capture_source_fingerprint(repo_root=non_git)
    assert fp_non_git.working_tree_state is GitWorkingTreeState.UNAVAILABLE
    assert fp_non_git.verified_commit_sha is None
    assert fp_non_git.has_uncommitted_changes is None

    fp_disabled = capture_source_fingerprint(include_git=False)
    assert fp_disabled.working_tree_state is GitWorkingTreeState.UNAVAILABLE

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(repo), check=True)
    (repo / "README.md").write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)

    fp_clean = capture_source_fingerprint(repo_root=repo)
    assert fp_clean.working_tree_state is GitWorkingTreeState.CLEAN
    assert fp_clean.has_uncommitted_changes is False
    assert fp_clean.verified_commit_sha is not None
    assert len(fp_clean.verified_commit_sha) == 40
    assert str(repo) not in fp_clean.source_label

    (repo / "README.md").write_text("dirty\n", encoding="utf-8")
    fp_dirty = capture_source_fingerprint(repo_root=repo)
    assert fp_dirty.working_tree_state is GitWorkingTreeState.DIRTY
    assert fp_dirty.has_uncommitted_changes is True
    assert fp_dirty.verified_commit_sha is None
    assert fp_dirty.base_head_sha == fp_clean.verified_commit_sha
    assert fp_dirty.modified_file_count == 1
    assert "README.md" not in fp_dirty.model_dump_json()


def test_all_51_metric_directions_covered_and_diagnostic_neutral_semantics() -> None:
    """Verify exact 1:1 coverage of all 51 metrics and diagnostic-neutral behavior."""
    assert len(METRIC_NAMES) == 51
    assert len(METRIC_DIRECTIONS) == 51
    assert set(METRIC_DIRECTIONS) == set(METRIC_NAMES)
    assert METRIC_DIRECTIONS["rejected_claim_rate"] is MetricDirection.DIAGNOSTIC_NEUTRAL
    assert METRIC_DIRECTIONS["degraded_provider_fallback_frequency"] is MetricDirection.DIAGNOSTIC_NEUTRAL

    c = (_make_synthetic_case_summary("case_1"),)
    base_metrics = (
        _make_metric("rejected_claim_rate", MetricGroup.GROUNDING_AND_HALLUCINATION, 1, 4),
        _make_metric("degraded_provider_fallback_frequency", MetricGroup.OPERATIONAL_RELIABILITY, 0, 4),
    )
    curr_metrics = (
        _make_metric("rejected_claim_rate", MetricGroup.GROUNDING_AND_HALLUCINATION, 3, 4),
        _make_metric("degraded_provider_fallback_frequency", MetricGroup.OPERATIONAL_RELIABILITY, 2, 4),
    )
    base = _make_synthetic_report(c, metrics=base_metrics)
    curr = _make_synthetic_report(c, metrics=curr_metrics)
    cmp = compare_evaluation_reports(base, curr)
    assert cmp.overall_passed is True
    assert cmp.regression_count == 0
    assert cmp.improvement_count == 0
    assert cmp.incomparable_count == 2
    for m in cmp.metric_comparisons:
        assert m.status is MetricChangeStatus.INCOMPARABLE
        assert m.signed_quality_delta is None
        assert m.raw_delta is not None and m.raw_delta > 0


def test_denominator_applicability_compatibility_and_regression_masking_rules() -> None:
    """Verify denominator shifts, compatibility gates, and that improvements never hide regressions."""
    cases = (_make_synthetic_case_summary("case_a"), _make_synthetic_case_summary("case_b"))

    # 1. Spurious extra citations (2/2 -> 2/4): denominator grew AND precision dropped -> REGRESSION
    # Even when recall improved cleanly (1/2 -> 2/2).
    b_m = (
        _make_metric("citation_precision", MetricGroup.CITATION_QUALITY, 2, 2, applicable_case_count=2),
        _make_metric("citation_recall", MetricGroup.CITATION_QUALITY, 1, 2, applicable_case_count=2),
    )
    c_m = (
        _make_metric("citation_precision", MetricGroup.CITATION_QUALITY, 2, 4, applicable_case_count=2),
        _make_metric("citation_recall", MetricGroup.CITATION_QUALITY, 2, 2, applicable_case_count=2),
    )
    cmp_drop = compare_evaluation_reports(
        _make_synthetic_report(cases, metrics=b_m),
        _make_synthetic_report(cases, metrics=c_m),
    )
    by_name = {m.metric_name: m for m in cmp_drop.metric_comparisons}
    assert by_name["citation_precision"].status is MetricChangeStatus.REGRESSION
    assert by_name["citation_recall"].status is MetricChangeStatus.IMPROVEMENT
    assert cmp_drop.overall_passed is False

    # 2. Shrinking applicability/denominator raising rate (19/20 -> 19/19) -> INCOMPARABLE (not false IMPROVEMENT)
    b_shrink = (_make_metric("citation_precision", MetricGroup.CITATION_QUALITY, 19, 20, applicable_case_count=20),)
    c_shrink = (_make_metric("citation_precision", MetricGroup.CITATION_QUALITY, 19, 19, applicable_case_count=19),)
    cmp_warn = compare_evaluation_reports(
        _make_synthetic_report(cases, metrics=b_shrink),
        _make_synthetic_report(cases, metrics=c_shrink),
        thresholds=RegressionThresholds(fail_on_denominator_change=False),
    )
    assert cmp_warn.compatibility.status is CompatibilityStatus.COMPATIBLE_WITH_WARNINGS
    assert cmp_warn.metric_comparisons[0].status is MetricChangeStatus.INCOMPARABLE
    assert cmp_warn.metric_comparisons[0].signed_quality_delta is None
    assert cmp_warn.overall_passed is True

    cmp_strict = compare_evaluation_reports(
        _make_synthetic_report(cases, metrics=b_shrink),
        _make_synthetic_report(cases, metrics=c_shrink),
        thresholds=RegressionThresholds(fail_on_denominator_change=True),
    )
    assert cmp_strict.overall_passed is False

    # 3. 2/2 -> 4/4 -> INCOMPARABLE with separate numerator/denominator deltas
    b_same = (_make_metric("citation_precision", MetricGroup.CITATION_QUALITY, 2, 2, applicable_case_count=2),)
    c_same = (_make_metric("citation_precision", MetricGroup.CITATION_QUALITY, 4, 4, applicable_case_count=2),)
    cmp_same = compare_evaluation_reports(
        _make_synthetic_report(cases, metrics=b_same),
        _make_synthetic_report(cases, metrics=c_same),
    )
    assert cmp_same.metric_comparisons[0].status is MetricChangeStatus.INCOMPARABLE
    assert cmp_same.metric_comparisons[0].numerator_delta == 2
    assert cmp_same.metric_comparisons[0].denominator_delta == 2

    # 4. Undefined / missing / new metric transitions & compatibility flags
    b_trans = (
        _make_metric("exact_case_outcome_match_rate", MetricGroup.ANSWER_CORRECTNESS, 2, 2, applicable_case_count=2),
        _make_metric("determinism_consistency_rate", MetricGroup.OPERATIONAL_RELIABILITY, 0, 0, applicable_case_count=0),
        _make_metric("citation_recall", MetricGroup.CITATION_QUALITY, 2, 2, applicable_case_count=2),
    )
    c_trans = (
        _make_metric("exact_case_outcome_match_rate", MetricGroup.ANSWER_CORRECTNESS, 0, 0, applicable_case_count=0),
        _make_metric("determinism_consistency_rate", MetricGroup.OPERATIONAL_RELIABILITY, 2, 2, applicable_case_count=2),
        _make_metric("citation_precision", MetricGroup.CITATION_QUALITY, 2, 2, applicable_case_count=2),
    )
    cmp_trans = compare_evaluation_reports(
        _make_synthetic_report(cases, metrics=b_trans),
        _make_synthetic_report(cases, metrics=c_trans),
    )
    tm = {m.metric_name: m for m in cmp_trans.metric_comparisons}
    assert tm["exact_case_outcome_match_rate"].status is MetricChangeStatus.NEWLY_UNDEFINED
    assert tm["determinism_consistency_rate"].status is MetricChangeStatus.NEWLY_AVAILABLE
    assert tm["citation_recall"].status is MetricChangeStatus.MISSING_IN_CURRENT
    assert tm["citation_precision"].status is MetricChangeStatus.NEW_METRIC_IN_CURRENT
    assert cmp_trans.overall_passed is False

    # Dataset ID / version / run_mode incompatibility
    r_base = _make_synthetic_report(cases)
    assert compare_evaluation_reports(r_base, _make_synthetic_report(cases, dataset_id="other")).compatibility.status is CompatibilityStatus.INCOMPATIBLE
    assert compare_evaluation_reports(r_base, _make_synthetic_report(cases, dataset_version="1.1.0")).compatibility.status is CompatibilityStatus.INCOMPATIBLE
    assert compare_evaluation_reports(
        r_base,
        _make_synthetic_report(cases, dataset_version="1.1.0"),
        thresholds=RegressionThresholds(fail_on_dataset_version_mismatch=False),
    ).compatibility.status is CompatibilityStatus.COMPATIBLE_WITH_WARNINGS
    assert compare_evaluation_reports(r_base, _make_synthetic_report(cases, run_mode="deterministic_no_llm")).compatibility.status is CompatibilityStatus.INCOMPATIBLE


def test_case_set_differences_separated_from_database_snapshots() -> None:
    """Added/removed cases fail case-set compatibility without triggering UNVERIFIED_OR_MISSING_SNAPSHOT."""
    ca = _make_synthetic_case_summary("case_a")
    cb = _make_synthetic_case_summary("case_b")
    cc = _make_synthetic_case_summary("case_c")

    # 1. Case introduced only in current report
    cmp_add = compare_evaluation_reports(
        _make_synthetic_report((ca, cb)),
        _make_synthetic_report((ca, cb, cc)),
    )
    assert cmp_add.compatibility.status is CompatibilityStatus.INCOMPATIBLE
    assert cmp_add.compatibility.added_case_ids == ("case_c",)
    assert cmp_add.overall_passed is False
    assert "case_c" not in cmp_add.database_integrity.unverified_snapshot_case_ids
    assert {d.case_id: d.change_kind for d in cmp_add.case_diffs}["case_c"] == "added_case"

    # 2. Case removed only from current report
    cmp_rem = compare_evaluation_reports(
        _make_synthetic_report((ca, cb)),
        _make_synthetic_report((ca,)),
    )
    assert cmp_rem.compatibility.status is CompatibilityStatus.INCOMPATIBLE
    assert cmp_rem.compatibility.removed_case_ids == ("case_b",)
    assert cmp_rem.overall_passed is False
    assert "case_b" not in cmp_rem.database_integrity.unverified_snapshot_case_ids
    assert {d.case_id: d.change_kind for d in cmp_rem.case_diffs}["case_b"] == "removed_case"


def test_per_case_database_mutation_scenarios_and_non_masking() -> None:
    """Cover every approved per-case DB mutation, non-masking, and unverified-snapshot scenario."""
    def _db(v: bool, ins: int = 0, dele: int = 0, upd: int = 0) -> CaseDatabaseMutationSummary:
        tot = ins + dele + upd
        return CaseDatabaseMutationSummary(
            verified=v,
            mutated=tot > 0,
            inserted_rows=ins,
            deleted_rows=dele,
            updated_rows=upd,
            total_changed_rows=tot,
        )

    # 1. Aggregate total decreases (15 -> 12) while Case A worsens (5 -> 8) & Case B reduces (10 -> 4)
    base_agg = _make_synthetic_report(
        (
            _make_synthetic_case_summary("case_a", db_summary=_db(True, upd=5)),
            _make_synthetic_case_summary("case_b", db_summary=_db(True, upd=10)),
        )
    )
    curr_agg = _make_synthetic_report(
        (
            _make_synthetic_case_summary("case_a", db_summary=_db(True, upd=8)),
            _make_synthetic_case_summary("case_b", db_summary=_db(True, upd=4)),
        )
    )
    cmp_agg = compare_evaluation_reports(base_agg, curr_agg)
    assert cmp_agg.database_integrity.worsened_mutated_case_ids == ("case_a",)
    assert cmp_agg.database_integrity.partially_reduced_mutated_case_ids == ("case_b",)
    assert cmp_agg.database_integrity.confirmed_regression_case_ids == ("case_a",)
    assert cmp_agg.overall_passed is False

    # 2. Existing case gaining additional updated rows (upd 1 -> 3)
    cmp_upd = compare_evaluation_reports(
        _make_synthetic_report((_make_synthetic_case_summary("c", db_summary=_db(True, ins=1, upd=1)),)),
        _make_synthetic_report((_make_synthetic_case_summary("c", db_summary=_db(True, ins=1, upd=3)),)),
    )
    assert cmp_upd.database_integrity.case_diffs[0].change_kind is CaseDatabaseMutationChangeKind.WORSENED_MUTATION
    assert cmp_upd.database_integrity.case_diffs[0].updated_delta == 2
    assert cmp_upd.overall_passed is False

    # 3. Existing case changing from inserted to deleted rows with identical total (2 -> 2)
    cmp_type = compare_evaluation_reports(
        _make_synthetic_report((_make_synthetic_case_summary("c", db_summary=_db(True, ins=2)),)),
        _make_synthetic_report((_make_synthetic_case_summary("c", db_summary=_db(True, dele=2)),)),
    )
    d_type = cmp_type.database_integrity.case_diffs[0]
    assert d_type.change_kind is CaseDatabaseMutationChangeKind.MUTATION_TYPE_CHANGED
    assert d_type.is_regression is True
    assert d_type.total_changed_delta == 0
    assert d_type.deleted_delta == 2
    assert cmp_type.overall_passed is False

    # 4. Case A fully resolving while Case B newly regresses -> still fails
    cmp_mix = compare_evaluation_reports(
        _make_synthetic_report(
            (
                _make_synthetic_case_summary("case_a", db_summary=_db(True, upd=3)),
                _make_synthetic_case_summary("case_b", db_summary=_db(True)),
            )
        ),
        _make_synthetic_report(
            (
                _make_synthetic_case_summary("case_a", db_summary=_db(True)),
                _make_synthetic_case_summary("case_b", db_summary=_db(True, ins=1)),
            )
        ),
    )
    assert cmp_mix.database_integrity.resolved_mutated_case_ids == ("case_a",)
    assert cmp_mix.database_integrity.newly_mutated_case_ids == ("case_b",)
    assert cmp_mix.overall_passed is False

    # 5. Fully resolved baseline mutation
    cmp_res = compare_evaluation_reports(
        _make_synthetic_report((_make_synthetic_case_summary("c", db_summary=_db(True, upd=2)),)),
        _make_synthetic_report((_make_synthetic_case_summary("c", db_summary=_db(True)),)),
    )
    assert cmp_res.database_integrity.resolved_mutated_case_ids == ("c",)
    assert cmp_res.database_integrity.persistent_mutated_case_ids == ()
    assert cmp_res.overall_passed is True

    # 6. Shared case present in both reports with missing database_integrity summary
    cmp_missing_db = compare_evaluation_reports(
        _make_synthetic_report((_make_synthetic_case_summary("c", db_summary=_db(True)),)),
        _make_synthetic_report((_make_synthetic_case_summary("c", has_db_summary=False),)),
    )
    assert cmp_missing_db.database_integrity.case_diffs[0].change_kind is CaseDatabaseMutationChangeKind.UNVERIFIED_OR_MISSING_SNAPSHOT
    assert cmp_missing_db.database_integrity.unverified_snapshot_case_ids == ("c",)
    assert cmp_missing_db.overall_passed is False

    # 7. Persistent unverified snapshot (verified=False in both reports)
    rep_unv = _make_synthetic_report((_make_synthetic_case_summary("c", db_summary=_db(False)),))
    cmp_unv_strict = compare_evaluation_reports(
        rep_unv, rep_unv, thresholds=RegressionThresholds(fail_on_unverified_database_snapshot=True)
    )
    assert cmp_unv_strict.database_integrity.case_diffs[0].change_kind is CaseDatabaseMutationChangeKind.UNVERIFIED_OR_MISSING_SNAPSHOT
    assert cmp_unv_strict.database_integrity.persistent_unverified_snapshot_case_ids == ("c",)
    assert cmp_unv_strict.overall_passed is False

    cmp_unv_warn = compare_evaluation_reports(
        rep_unv, rep_unv, thresholds=RegressionThresholds(fail_on_unverified_database_snapshot=False)
    )
    assert cmp_unv_warn.database_integrity.case_diffs[0].change_kind is CaseDatabaseMutationChangeKind.UNVERIFIED_OR_MISSING_SNAPSHOT
    assert cmp_unv_warn.database_integrity.case_diffs[0].is_incomparable is True
    assert cmp_unv_warn.database_integrity.persistent_unverified_snapshot_case_ids == ("c",)
    assert cmp_unv_warn.overall_passed is True


@pytest.mark.parametrize(
    ("fail_on_new_mut", "fail_on_unv", "expected_passed"),
    [
        (True, True, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
    ],
)
def test_incomparable_current_mutation_with_unverified_baseline(
    fail_on_new_mut: bool,
    fail_on_unv: bool,
    expected_passed: bool,
) -> None:
    """baseline verified=False + current verified=True, mutated=True across all 4 threshold combos."""
    base = _make_synthetic_report(
        (
            _make_synthetic_case_summary(
                "case_a",
                db_summary=CaseDatabaseMutationSummary(verified=False, mutated=False),
            ),
        )
    )
    curr = _make_synthetic_report(
        (
            _make_synthetic_case_summary(
                "case_a",
                db_summary=CaseDatabaseMutationSummary(
                    verified=True,
                    mutated=True,
                    inserted_rows=1,
                    deleted_rows=0,
                    updated_rows=2,
                    total_changed_rows=3,
                ),
            ),
        )
    )
    cmp = compare_evaluation_reports(
        base,
        curr,
        thresholds=RegressionThresholds(
            fail_on_new_database_mutation=fail_on_new_mut,
            fail_on_unverified_database_snapshot=fail_on_unv,
        ),
    )

    diff = cmp.database_integrity.case_diffs[0]
    assert diff.change_kind is CaseDatabaseMutationChangeKind.INCOMPARABLE_CURRENT_MUTATION
    assert diff.is_regression is False
    assert diff.is_incomparable is True
    assert diff.current_observed_mutation is True
    assert cmp.database_integrity.confirmed_regression_case_ids == ()
    assert cmp.database_integrity.incomparable_current_mutation_case_ids == ("case_a",)
    assert cmp.database_integrity.current_observed_mutation_case_ids == ("case_a",)
    assert cmp.overall_passed is expected_passed

    attached = attach_comparison_to_report(curr, cmp)
    md = render_evaluation_report_markdown(attached)
    assert "Incomparable Current Mutations (Unverified Baseline)" in md
    assert "Current Run Observed Mutations" in md


def test_execution_failure_vs_exact_match_mismatch_and_adversarial_sanitization() -> None:
    """Ensure failures != mismatches and raw memory/secrets/tracebacks are scrubbed everywhere."""
    suite = build_stage7_core_suite()
    from app.evaluation.runner import BenchmarkRunResult, CaseDeterminismRecord, CaseRunOutcome, DatabaseDiffSummary, ProviderInvocationTelemetry

    # Inject arbitrary unmapped diagnostic text, secret sentinel, traceback, and memory prose into a fake RunResult
    run_res = BenchmarkRunner().run(suite)
    case0 = run_res.case_outcomes[0]
    secret_tok = "AIzaSyntheticSecretToken99999"
    trace_tok = 'Traceback (most recent call last):\n  File "E:\\secret\\file.py", line 10\nPRIVATE_PROSE_LEAK_XYZ'
    polluted_metrics = CaseEvaluationMetrics(
        case_id=case0.case_id,
        category=case0.category,
        execution_succeeded=True,
        exact_case_match=False,
        diagnostics=(f"Raw memory leak {secret_tok} {trace_tok}",),
        metrics=case0.case_metrics.metrics,
    )
    polluted_out = CaseRunOutcome(
        case_id=case0.case_id,
        category=case0.category,
        run_mode=case0.run_mode,
        execution_succeeded=True,
        failure_category=RunnerFailureCategory.NONE,
        raised_error_code=None,
        error_summary=f"Sensitive internal detail {secret_tok}",
        actual_status=case0.actual_status,
        actual_overall_support_level=case0.actual_overall_support_level,
        actual_llm_calls_made=case0.actual_llm_calls_made,
        provider_telemetry=ProviderInvocationTelemetry(),
        db_diff=DatabaseDiffSummary(verified=True, mutated=False),
        determinism=CaseDeterminismRecord(repeat_runs=1, consistent=None),
        case_metrics=polluted_metrics,
        normalized_execution=case0.normalized_execution,
    )
    polluted_res = BenchmarkRunResult(
        dataset_id=run_res.dataset_id,
        dataset_version=run_res.dataset_version,
        schema_version=run_res.schema_version,
        run_mode=run_res.run_mode,
        repeat_runs=run_res.repeat_runs,
        summary=run_res.summary,
        case_outcomes=(polluted_out, *run_res.case_outcomes[1:]),
        suite_metrics=run_res.suite_metrics,
    )
    sanitized_report = build_evaluation_report(
        polluted_res, run_timestamp=FIXED_TS, source_fingerprint=_make_clean_source()
    )
    assert sanitized_report.case_outcomes[0].diagnostic_codes == (
        ReportCaseDiagnosticCode.UNMAPPED_DIAGNOSTIC,
    )
    serialized = export_evaluation_report_json(sanitized_report)
    md = render_evaluation_report_markdown(sanitized_report)
    for forbidden in (secret_tok, "PRIVATE_PROSE_LEAK_XYZ", "Traceback ("):
        assert forbidden not in serialized
        assert forbidden not in md

    # Reject unsafe strings on explicit report validators
    with pytest.raises(ValidationError):
        ReportCaseSummary(
            case_id="c_bad",
            category="current_factual",
            run_mode="offline_fake",
            execution_succeeded=False,
            exact_case_match=False,
            is_unexpected_failure=True,
            failure_category=RunnerFailureCategory.RETRIEVAL,
            raised_error_code="Bad error with spaces Traceback",
        )

    # New unexpected execution failure fails overall_passed; exact-match mismatch without failure goes through metric regression
    b_rep = _make_synthetic_report((_make_synthetic_case_summary("c1"),))
    c_fail = _make_synthetic_report(
        (
            _make_synthetic_case_summary(
                "c1",
                execution_succeeded=False,
                exact_case_match=False,
                is_unexpected_failure=True,
                failure_category=RunnerFailureCategory.RETRIEVAL,
            ),
        ),
        metrics=b_rep.suite_metrics,
    )
    assert compare_evaluation_reports(b_rep, c_fail).overall_passed is False

    c_mis = _make_synthetic_report(
        (_make_synthetic_case_summary("c1", execution_succeeded=True, exact_case_match=False),),
        metrics=b_rep.suite_metrics,
    )
    cmp_mis = compare_evaluation_reports(
        b_rep, c_mis, thresholds=RegressionThresholds(fail_on_new_unexpected_failure=True)
    )
    assert cmp_mis.case_diffs[0].change_kind == "newly_mismatched"
    assert cmp_mis.overall_passed is True


@pytest.mark.parametrize(
    "import_stmt",
    [
        "import app.evaluation.reports",
        "import app.evaluation.regression",
        "from app.evaluation import build_evaluation_report, compare_evaluation_reports",
    ],
)
def test_stage7_3_4_import_isolation_in_subprocess(import_stmt: str) -> None:
    """Importing reporting/regression modules never eagerly loads intelligence, storage, sqlite3, or Gemini."""
    backend_dir = Path(__file__).resolve().parents[1]
    script = (
        f"{import_stmt}; "
        "import sys; "
        "forbidden = ['google.genai', 'dotenv', 'app.intelligence.llm', 'app.intelligence.service', 'app.storage', 'sqlite3']; "
        "loaded = [m for m in forbidden if any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
        "assert not loaded, f'Loaded forbidden modules: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(backend_dir),
        env={**os.environ, "PYTHONPATH": str(backend_dir)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_audit_remediation_deserialization_sanitization_and_forward_paths() -> None:
    """Reject secrets, tracebacks, arbitrary diagnostics, and Windows drive paths across all metric slots."""
    clean_rep = _make_synthetic_report((_make_synthetic_case_summary("c1"),))
    raw_valid = export_evaluation_report_json(clean_rep)

    # 1a. Secret inside category_metrics undefined_reason rejected on direct construct & JSON load
    bad_cat_secret = CategoryEvaluationMetrics(
        category="current_factual",
        case_count=1,
        metrics=(
            _make_metric(
                "exact_case_outcome_match_rate",
                MetricGroup.ANSWER_CORRECTNESS,
                0,
                0,
                applicable_case_count=0,
                zero_reason="Leaked AIzaSecretKey123456 in category",
            ),
        ),
    )
    with pytest.raises(ValidationError):
        EvaluationReport.model_validate(
            {**json.loads(raw_valid), "category_metrics": [bad_cat_secret.model_dump(mode="json")]}
        )

    # 1b. Arbitrary un-allowlisted diagnostic prose inside category_metrics or determinism metric rejected
    bad_cat_diag = {
        "category": "current_factual",
        "case_count": 1,
        "metrics": [
            {
                "name": "exact_case_outcome_match_rate",
                "group": "answer_correctness",
                "numerator": 1,
                "denominator": 1,
                "value": 1.0,
                "applicable_case_count": 1,
                "availability": "available",
                "undefined_reason": None,
                "diagnostic": "Unmapped arbitrary provider text leak",
            }
        ],
    }
    with pytest.raises(ValidationError):
        load_evaluation_report_json(
            json.dumps({**json.loads(raw_valid), "category_metrics": [bad_cat_diag]})
        )

    # 1c. Secret/traceback/forward-slash Windows path in determinism.consistency_metric or limitations rejected
    payload_det = json.loads(raw_valid)
    payload_det["determinism"]["consistency_metric"]["undefined_reason"] = (
        'Traceback (most recent call last):\n  File "E:/Projects/MemoryMesh/leak.py", line 1'
    )
    with pytest.raises(ValidationError):
        load_evaluation_report_json(json.dumps(payload_det))

    for bad_path in (r"E:\Projects\MemoryMesh\secret.db", "E:/Projects/MemoryMesh/secret.db"):
        payload_lim = json.loads(raw_valid)
        payload_lim["limitations"] = [f"Loaded from {bad_path}"]
        with pytest.raises(ValidationError):
            load_evaluation_report_json(json.dumps(payload_lim))

    # export_evaluation_report_json re-validates and rejects even pre-constructed unsafe instances
    rep_with_url = _make_synthetic_report((_make_synthetic_case_summary("c1"),))
    unsafe_constructed = rep_with_url.model_copy(
        update={
            "category_metrics": (bad_cat_secret,),
        }
    )
    with pytest.raises(ValidationError):
        export_evaluation_report_json(unsafe_constructed)

    # Legitimate URL schemes remain valid (do not false-trigger Windows drive regex)
    payload_url = json.loads(export_evaluation_report_json(rep_with_url))
    payload_url["limitations"] = ["Reference documentation: https://example.com/benchmark"]
    loaded_url = load_evaluation_report_json(json.dumps(payload_url))
    assert "https://example.com/benchmark" in loaded_url.limitations[0]


def test_audit_remediation_cross_field_consistency_invariants() -> None:
    """Enforce metric uniqueness and exact alignment across summary, case outcomes, and determinism."""
    base_case = _make_synthetic_case_summary("c1", exact_case_match=False)
    rep = _make_synthetic_report((base_case,))
    payload = json.loads(export_evaluation_report_json(rep))

    # Duplicate metric in suite_metrics
    dup_suite = json.loads(export_evaluation_report_json(rep))
    dup_suite["suite_metrics"].append(dup_suite["suite_metrics"][0])
    with pytest.raises(ValidationError):
        load_evaluation_report_json(json.dumps(dup_suite))

    # Duplicate metric in category_metrics
    dup_cat = json.loads(export_evaluation_report_json(rep))
    dup_cat["category_metrics"][0]["metrics"].append(dup_cat["category_metrics"][0]["metrics"][0])
    with pytest.raises(ValidationError):
        load_evaluation_report_json(json.dumps(dup_cat))

    # Mismatched mismatched_case_ids
    bad_mis = dict(payload)
    bad_mis["mismatched_case_ids"] = []
    with pytest.raises(ValidationError):
        load_evaluation_report_json(json.dumps(bad_mis))

    # Mismatched failed_case_ids
    bad_fail = dict(payload)
    bad_fail["failed_case_ids"] = ["c1"]
    with pytest.raises(ValidationError):
        load_evaluation_report_json(json.dumps(bad_fail))

    # Mismatched execution_summary.total_cases & succeeded_cases
    bad_exec = json.loads(export_evaluation_report_json(rep))
    bad_exec["execution_summary"]["total_cases"] = 99
    bad_exec["execution_summary"]["succeeded_cases"] = 99
    with pytest.raises(ValidationError):
        load_evaluation_report_json(json.dumps(bad_exec))


def test_audit_remediation_markdown_partial_category_and_flagged_edge_cases() -> None:
    """Partial category metrics render 'n/a' safely; missing DB / failed determinism cases appear in Markdown."""
    c_missing_db = _make_synthetic_case_summary(
        "c_missing_db",
        execution_succeeded=True,
        exact_case_match=True,
        has_db_summary=False,
    )
    c_det_fail = ReportCaseSummary(
        case_id="c_det_fail",
        category="current_factual",
        run_mode="offline_fake",
        execution_succeeded=True,
        exact_case_match=True,
        database_integrity=CaseDatabaseMutationSummary(verified=True, mutated=False),
        determinism_consistent=False,
        determinism_signature_hashes=("hash1", "hash2"),
    )
    partial_cat = CategoryEvaluationMetrics(
        category="current_factual",
        case_count=2,
        metrics=(
            _make_metric(
                "exact_case_outcome_match_rate",
                MetricGroup.ANSWER_CORRECTNESS,
                2,
                2,
                applicable_case_count=2,
            ),
        ),
    )
    fp = _make_clean_source()
    det_metric = _make_metric(
        "determinism_consistency_rate",
        MetricGroup.OPERATIONAL_RELIABILITY,
        0,
        1,
        applicable_case_count=1,
    )
    rep = EvaluationReport(
        report_schema_version=REPORT_SCHEMA_VERSION,
        run_timestamp=FIXED_TS,
        dataset=ReportDatasetMetadata(
            dataset_id="partial-cat-suite",
            dataset_version="1.0.0",
            dataset_schema_version="1.0",
        ),
        run_mode="offline_fake",
        repeat_runs=2,
        source_fingerprint=fp,
        execution_summary=BenchmarkExecutionSummary(total_cases=2, succeeded_cases=2, failed_cases=0),
        exact_match_passed_count=2,
        exact_match_total_count=2,
        mismatched_case_ids=(),
        failed_case_ids=(),
        database_integrity=ReportDatabaseIntegritySummary(
            all_cases_verified=False,
            unverified_case_count=1,
            unverified_case_ids=("c_missing_db",),
            mutated_case_count=0,
            mutated_case_ids=(),
            total_inserted=0,
            total_deleted=0,
            total_updated=0,
            total_changed_rows=0,
        ),
        determinism=ReportDeterminismSummary(
            repeat_runs=2,
            checked_case_count=1,
            consistent_case_count=0,
            inconsistent_case_ids=("c_det_fail",),
            consistency_metric=det_metric,
        ),
        suite_metrics=(det_metric,),
        category_metrics=(partial_cat,),
        case_outcomes=(c_missing_db, c_det_fail),
    )

    md = render_evaluation_report_markdown(rep)
    assert "| `current_factual` | 2 | 1.0000 (2/2) | n/a | n/a |" in md
    failed_section = md.split("## Failed or Mismatched Cases")[1]
    assert "c_missing_db" in failed_section
    assert "db_snapshot_missing" in failed_section
    assert "c_det_fail" in failed_section
    assert "determinism_divergence" in failed_section
    assert "All executed benchmark cases passed cleanly" not in failed_section


def test_audit_remediation_warning_only_newly_undefined_and_missing_metric_findings() -> None:
    """When fail_on_newly_undefined/missing are False, WARNING bullets still surface in regression_findings."""
    cases = (_make_synthetic_case_summary("c1"),)
    b = _make_synthetic_report(
        cases,
        metrics=(
            _make_metric("exact_case_outcome_match_rate", MetricGroup.ANSWER_CORRECTNESS, 1, 1),
            _make_metric("citation_recall", MetricGroup.CITATION_QUALITY, 1, 1),
        ),
    )
    c = _make_synthetic_report(
        cases,
        metrics=(
            _make_metric("exact_case_outcome_match_rate", MetricGroup.ANSWER_CORRECTNESS, 0, 0),
        ),
    )
    cmp = compare_evaluation_reports(
        b,
        c,
        thresholds=RegressionThresholds(
            fail_on_newly_undefined=False,
            fail_on_missing_metric=False,
        ),
    )
    assert cmp.overall_passed is True
    assert cmp.newly_undefined_count == 1
    assert cmp.missing_metric_count == 1
    assert any("WARNING [NEWLY_UNDEFINED] [exact_case_outcome_match_rate]" in f for f in cmp.regression_findings)
    assert any("WARNING [MISSING_METRIC] [citation_recall]" in f for f in cmp.regression_findings)


def test_source_fingerprint_ignores_unborn_ancestor_repo_for_explicit_repo_root(
    tmp_path: Path,
) -> None:
    """Explicit repo_root must not climb into an unrelated unborn ancestor Git repository."""
    parent_repo = tmp_path / "ancestor_unborn_repo"
    parent_repo.mkdir()
    subprocess.run(["git", "init"], cwd=str(parent_repo), check=True, capture_output=True)
    (parent_repo / "stray_home_file.txt").write_text("untracked\n", encoding="utf-8")

    nested_non_git = parent_repo / "sub" / "non_git"
    nested_non_git.mkdir(parents=True)

    fp = capture_source_fingerprint(repo_root=nested_non_git)
    assert fp.working_tree_state is GitWorkingTreeState.UNAVAILABLE
    assert fp.has_uncommitted_changes is None
    assert fp.verified_commit_sha is None
    assert fp.unavailable_reason == "not_a_git_repository"


def test_source_fingerprint_ignores_inherited_git_override_env_vars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inherited GIT_DIR/GIT_WORK_TREE env vars must not hijack fingerprinting."""
    external_repo = tmp_path / "external_repo"
    external_repo.mkdir()
    subprocess.run(["git", "init"], cwd=str(external_repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(external_repo), check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(external_repo), check=True)
    (external_repo / "file.txt").write_text("committed\n", encoding="utf-8")
    subprocess.run(["git", "add", "file.txt"], cwd=str(external_repo), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(external_repo), check=True, capture_output=True)

    non_git = tmp_path / "isolated_non_git"
    non_git.mkdir()

    monkeypatch.setenv("GIT_DIR", str(external_repo / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(external_repo))

    fp = capture_source_fingerprint(repo_root=non_git)
    assert fp.working_tree_state is GitWorkingTreeState.UNAVAILABLE
    assert fp.unavailable_reason == "not_a_git_repository"


def test_source_fingerprint_discovers_clean_repo_from_subdirectory_when_repo_root_is_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calling capture_source_fingerprint(repo_root=None) from a subdirectory discovers parent clean repo."""
    clean_repo = tmp_path / "clean_repo"
    clean_repo.mkdir()
    subprocess.run(["git", "init"], cwd=str(clean_repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(clean_repo), check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(clean_repo), check=True)
    sub = clean_repo / "backend"
    sub.mkdir()
    (sub / "module.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "backend/module.py"], cwd=str(clean_repo), check=True)
    subprocess.run(["git", "commit", "-m", "clean init"], cwd=str(clean_repo), check=True, capture_output=True)
    head_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(clean_repo),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip().lower()

    # Explicit repo_root on a linked git worktree (.git file directly inside root) also succeeds
    wt_dir = tmp_path / "linked_worktree"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(wt_dir), head_sha],
        cwd=str(clean_repo),
        check=True,
        capture_output=True,
    )
    assert (wt_dir / ".git").is_file()
    fp_wt = capture_source_fingerprint(repo_root=wt_dir)
    assert fp_wt.working_tree_state is GitWorkingTreeState.CLEAN
    assert fp_wt.verified_commit_sha == head_sha

    # Also prove inherited GIT_DIR/GIT_WORK_TREE pointing elsewhere do not redirect repo_root=None
    other_non_git = tmp_path / "other"
    other_non_git.mkdir()
    monkeypatch.setenv("GIT_DIR", str(other_non_git / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other_non_git))
    monkeypatch.chdir(sub)

    fp = capture_source_fingerprint()
    assert fp.working_tree_state is GitWorkingTreeState.CLEAN
    assert fp.has_uncommitted_changes is False
    assert fp.verified_commit_sha == head_sha

