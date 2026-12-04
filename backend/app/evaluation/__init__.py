"""Stage 7.3 evaluation contracts, benchmark dataset, and metrics engine exports."""

from importlib import import_module
from typing import Any

_EXPORT_SOURCES: dict[str, str] = {
    # Datasets (Stage 7.3.1)
    "DEFAULT_BENCHMARK_AS_OF": "app.evaluation.datasets",
    "STAGE7_CORE_DATASET_ID": "app.evaluation.datasets",
    "STAGE7_CORE_DATASET_VERSION": "app.evaluation.datasets",
    "STAGE7_CORE_SCHEMA_VERSION": "app.evaluation.datasets",
    "build_stage7_core_suite": "app.evaluation.datasets",
    "export_benchmark_suite_json": "app.evaluation.datasets",
    "load_benchmark_suite_file": "app.evaluation.datasets",
    "load_benchmark_suite_json": "app.evaluation.datasets",
    # Dataset & Expected-Outcome Contracts (Stage 7.3.1)
    "SUPPORTED_SCHEMA_VERSION": "app.evaluation.models",
    "BenchmarkCase": "app.evaluation.models",
    "BenchmarkCategory": "app.evaluation.models",
    "BenchmarkSuite": "app.evaluation.models",
    "EvaluationRunMode": "app.evaluation.models",
    "ExpectedCaseOutcome": "app.evaluation.models",
    "ExpectedSubQueryOutcome": "app.evaluation.models",
    "FactClassificationExpectation": "app.evaluation.models",
    "ProviderScenario": "app.evaluation.models",
    "ProviderScenarioKind": "app.evaluation.models",
    "SeedConflictSpec": "app.evaluation.models",
    "SeedFixture": "app.evaluation.models",
    "SeedMemorySpec": "app.evaluation.models",
    "validate_benchmark_suite": "app.evaluation.models",
    # Metrics Engine (Stage 7.3.2)
    "METRIC_NAMES": "app.evaluation.metrics",
    "CaseEvaluationMetrics": "app.evaluation.metrics",
    "CategoryEvaluationMetrics": "app.evaluation.metrics",
    "DeterminismSignature": "app.evaluation.metrics",
    "MetricAccumulator": "app.evaluation.metrics",
    "MetricAvailability": "app.evaluation.metrics",
    "MetricGroup": "app.evaluation.metrics",
    "MetricResult": "app.evaluation.metrics",
    "NormalizedCaseExecution": "app.evaluation.metrics",
    "NormalizedCitationObservation": "app.evaluation.metrics",
    "NormalizedClaimObservation": "app.evaluation.metrics",
    "NormalizedConflictObservation": "app.evaluation.metrics",
    "NormalizedFactObservation": "app.evaluation.metrics",
    "NormalizedSubQueryObservation": "app.evaluation.metrics",
    "PipelineFailureStage": "app.evaluation.metrics",
    "SubQueryDeterminismSignature": "app.evaluation.metrics",
    "SuiteEvaluationMetrics": "app.evaluation.metrics",
    "ValidatedClaimSignature": "app.evaluation.metrics",
    "are_signatures_consistent": "app.evaluation.metrics",
    "build_determinism_signature": "app.evaluation.metrics",
    "compute_determinism_signature_hash": "app.evaluation.metrics",
    "evaluate_case_metrics": "app.evaluation.metrics",
    "evaluate_suite_metrics": "app.evaluation.metrics",
    "finalize_metric_accumulators": "app.evaluation.metrics",
    "merge_metric_accumulators": "app.evaluation.metrics",
    "normalize_case_execution": "app.evaluation.metrics",
    # Benchmark Runner (Stage 7.3.3)
    "BenchmarkExecutionSummary": "app.evaluation.runner",
    "BenchmarkRunResult": "app.evaluation.runner",
    "BenchmarkRunner": "app.evaluation.runner",
    "BenchmarkRunnerConfig": "app.evaluation.runner",
    "CaseDeterminismRecord": "app.evaluation.runner",
    "CaseRunOutcome": "app.evaluation.runner",
    "DatabaseDiffSummary": "app.evaluation.runner",
    "DatabaseSnapshot": "app.evaluation.runner",
    "DatabaseTableSnapshot": "app.evaluation.runner",
    "ProviderInvocationTelemetry": "app.evaluation.runner",
    "RunnerFailureCategory": "app.evaluation.runner",
    "UnsupportedRunModeError": "app.evaluation.runner",
    "capture_database_snapshot": "app.evaluation.runner",
    "diff_database_snapshots": "app.evaluation.runner",
    # Evaluation Reports & JSON/Markdown Export (Stage 7.3.4)
    "DEFAULT_EVALUATION_LIMITATIONS": "app.evaluation.reports",
    "REPORT_SCHEMA_VERSION": "app.evaluation.reports",
    "CaseDatabaseMutationSummary": "app.evaluation.reports",
    "EvaluationReport": "app.evaluation.reports",
    "GitWorkingTreeState": "app.evaluation.reports",
    "ReportCaseDiagnosticCode": "app.evaluation.reports",
    "ReportCaseSummary": "app.evaluation.reports",
    "ReportDatabaseIntegritySummary": "app.evaluation.reports",
    "ReportDatasetMetadata": "app.evaluation.reports",
    "ReportDeterminismSummary": "app.evaluation.reports",
    "SourceFingerprint": "app.evaluation.reports",
    "build_evaluation_report": "app.evaluation.reports",
    "capture_source_fingerprint": "app.evaluation.reports",
    "export_evaluation_report_json": "app.evaluation.reports",
    "load_evaluation_report_file": "app.evaluation.reports",
    "load_evaluation_report_json": "app.evaluation.reports",
    "map_diagnostic_to_code": "app.evaluation.reports",
    "render_evaluation_report_markdown": "app.evaluation.reports",
    "save_evaluation_report_json": "app.evaluation.reports",
    "save_evaluation_report_markdown": "app.evaluation.reports",
    # Baseline Comparison & Regression Detection (Stage 7.3.4)
    "COMPARISON_SCHEMA_VERSION": "app.evaluation.regression",
    "METRIC_DIRECTIONS": "app.evaluation.regression",
    "BaselineCompatibilityReport": "app.evaluation.regression",
    "BaselineComparisonReport": "app.evaluation.regression",
    "CaseDatabaseMutationChangeKind": "app.evaluation.regression",
    "CaseDatabaseMutationDiff": "app.evaluation.regression",
    "CaseOutcomeDiff": "app.evaluation.regression",
    "CategoryComparisonSummary": "app.evaluation.regression",
    "CompatibilityStatus": "app.evaluation.regression",
    "DatabaseIntegrityComparison": "app.evaluation.regression",
    "MetricChangeStatus": "app.evaluation.regression",
    "MetricDeltaComparison": "app.evaluation.regression",
    "MetricDirection": "app.evaluation.regression",
    "RegressionThresholds": "app.evaluation.regression",
    "attach_comparison_to_report": "app.evaluation.regression",
    "check_baseline_compatibility": "app.evaluation.regression",
    "compare_evaluation_reports": "app.evaluation.regression",
    "get_metric_direction": "app.evaluation.regression",
    "CLI_VERSION": "app.evaluation.cli",
    "CliExitCode": "app.evaluation.cli",
    "EvaluationRunManifest": "app.evaluation.cli",
    "MANIFEST_SCHEMA_VERSION": "app.evaluation.cli",
    "SourceReproducibilityState": "app.evaluation.cli",
    "build_cli_parser": "app.evaluation.cli",
    "main": "app.evaluation.cli",
}

__all__ = sorted(_EXPORT_SOURCES)


def __getattr__(name: str) -> Any:
    """Lazily resolve public exports so importing metrics avoids intelligence/storage modules."""
    module_name = _EXPORT_SOURCES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}.")
    module = import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
