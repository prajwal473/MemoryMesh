"""Stage 7.3.5 stdlib-argparse evaluation CLI, manifest, and fail-closed artifact handling."""

import argparse
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from enum import IntEnum, StrEnum
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sys
from typing import TYPE_CHECKING, Any, Literal, Self, TextIO

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from app.models.memory import AwareDatetime, NonEmptyTerm

if TYPE_CHECKING:
    from app.evaluation.regression import BaselineComparisonReport, RegressionThresholds
    from app.evaluation.reports import EvaluationReport, SourceFingerprint
    from app.evaluation.runner import RunModeValue


MANIFEST_SCHEMA_VERSION = "1.0"
CLI_VERSION = "1.0.0"

_HEX_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ALL_BUNDLE_FILENAMES: tuple[str, ...] = (
    "comparison.json",
    "comparison.md",
    "report.json",
    "report.md",
    "run_manifest.json",
)


class CliExitCode(IntEnum):
    """Deterministic CLI process exit codes with strict severity ordering."""

    SUCCESS = 0
    REGRESSION_OR_QUALITY_FAILURE = 1
    INVALID_ARGUMENTS = 2
    INCOMPATIBLE_BASELINE = 3
    INPUT_OR_IO_ERROR = 4
    EXECUTION_OR_INTEGRITY_ERROR = 5
    INTERRUPTED = 130


class SourceReproducibilityState(StrEnum):
    """Source revision verification tier separating clean commits from environment parity."""

    VERIFIED_CLEAN_COMMIT = "verified_clean_commit"
    NON_REPRODUCIBLE_DIRTY_TREE = "non_reproducible_dirty_tree"
    UNVERIFIED_SOURCE_UNAVAILABLE = "unverified_source_unavailable"


def _reject_bool_int(value: Any, *, field_name: str) -> Any:
    if type(value) is bool:
        raise ValueError(f"{field_name} must be an int, not bool.")
    return value


def _reject_strict_bool(value: Any, *, field_name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{field_name} must be a bool.")
    return value


class EvaluationRunManifest(BaseModel):
    """Non-self-referential manifest written LAST after all sibling artifacts stage atomically."""

    model_config = ConfigDict(frozen=True)

    manifest_schema_version: NonEmptyTerm = MANIFEST_SCHEMA_VERSION
    bundle_status: Literal["complete"] = "complete"
    command: Literal["run", "compare"]
    has_comparison: bool
    actual_execution_started_at: AwareDatetime
    actual_execution_finished_at: AwareDatetime
    report_timestamp: AwareDatetime
    report_timestamp_overridden: bool
    dataset_id: NonEmptyTerm | None = None
    dataset_version: NonEmptyTerm | None = None
    run_mode: str | None = None
    repeat_runs: int | None = Field(default=None, ge=1)
    selected_case_ids: tuple[NonEmptyTerm, ...] = ()
    selected_categories: tuple[NonEmptyTerm, ...] = ()
    is_filtered_subset: bool = False
    source_fingerprint: Any
    source_reproducibility: SourceReproducibilityState
    is_source_revision_verified: bool
    hashed_artifacts: tuple[NonEmptyTerm, ...]
    artifact_sha256: dict[NonEmptyTerm, NonEmptyTerm]

    @field_validator("manifest_schema_version")
    @classmethod
    def _validate_manifest_version(cls, value: str) -> str:
        if value != MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported manifest_schema_version {value!r}; expected {MANIFEST_SCHEMA_VERSION!r}."
            )
        return value

    @field_validator(
        "has_comparison",
        "report_timestamp_overridden",
        "is_filtered_subset",
        "is_source_revision_verified",
        mode="before",
    )
    @classmethod
    def _validate_bools(cls, value: Any, info: Any) -> bool:
        return _reject_strict_bool(value, field_name=info.field_name)

    @field_validator("repeat_runs", mode="before")
    @classmethod
    def _validate_repeat_int(cls, value: Any) -> Any:
        if value is not None:
            return _reject_bool_int(value, field_name="repeat_runs")
        return None

    @field_validator("source_fingerprint", mode="before")
    @classmethod
    def _validate_source_fingerprint(cls, value: Any) -> Any:
        from app.evaluation.reports import SourceFingerprint

        if isinstance(value, SourceFingerprint):
            return value
        return SourceFingerprint.model_validate(value)

    @field_validator(
        "actual_execution_started_at",
        "actual_execution_finished_at",
        "report_timestamp",
        mode="after",
    )
    @classmethod
    def _normalize_utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_manifest_invariants(self) -> Self:
        """Enforce exact artifact sets, SHA-256 non-self-hashing, and source-revision consistency."""
        from app.evaluation.reports import GitWorkingTreeState

        if self.actual_execution_finished_at < self.actual_execution_started_at:
            raise ValueError(
                "actual_execution_finished_at cannot precede actual_execution_started_at."
            )
        if not self.report_timestamp_overridden:
            if self.report_timestamp != self.actual_execution_finished_at:
                raise ValueError(
                    "report_timestamp must match actual_execution_finished_at when report_timestamp_overridden is False."
                )

        fp_state = self.source_fingerprint.working_tree_state
        if fp_state is GitWorkingTreeState.CLEAN:
            if self.source_reproducibility is not SourceReproducibilityState.VERIFIED_CLEAN_COMMIT:
                raise ValueError("CLEAN git state requires VERIFIED_CLEAN_COMMIT.")
            if not self.is_source_revision_verified:
                raise ValueError("CLEAN verified commit must set is_source_revision_verified=True.")
        elif fp_state is GitWorkingTreeState.DIRTY:
            if (
                self.source_reproducibility
                is not SourceReproducibilityState.NON_REPRODUCIBLE_DIRTY_TREE
            ):
                raise ValueError("DIRTY git state requires NON_REPRODUCIBLE_DIRTY_TREE.")
            if self.is_source_revision_verified:
                raise ValueError("DIRTY tree must set is_source_revision_verified=False.")
        else:
            if (
                self.source_reproducibility
                is not SourceReproducibilityState.UNVERIFIED_SOURCE_UNAVAILABLE
            ):
                raise ValueError("UNAVAILABLE git state requires UNVERIFIED_SOURCE_UNAVAILABLE.")
            if self.is_source_revision_verified:
                raise ValueError("UNAVAILABLE source state must set is_source_revision_verified=False.")

        if self.command == "compare" and not self.has_comparison:
            raise ValueError("compare command manifest requires has_comparison=True.")

        if self.command == "run":
            expected_set: tuple[str, ...] = (
                ("comparison.json", "comparison.md", "report.json", "report.md")
                if self.has_comparison
                else ("report.json", "report.md")
            )
        else:
            expected_set = ("comparison.json", "comparison.md")

        if "run_manifest.json" in self.hashed_artifacts or "run_manifest.json" in self.artifact_sha256:
            raise ValueError("run_manifest.json cannot be included in its own hash set.")
        for name in self.hashed_artifacts:
            if "/" in name or "\\" in name:
                raise ValueError(f"Artifact name {name!r} must be a bare filename.")
        if tuple(sorted(self.hashed_artifacts)) != expected_set:
            raise ValueError(
                f"hashed_artifacts {tuple(sorted(self.hashed_artifacts))} must match {expected_set}."
            )
        if len(set(self.hashed_artifacts)) != len(self.hashed_artifacts):
            raise ValueError("hashed_artifacts cannot contain duplicate entries.")
        if set(self.artifact_sha256) != set(expected_set):
            raise ValueError(
                f"artifact_sha256 keys {sorted(self.artifact_sha256)} must match {expected_set}."
            )
        for name, digest in self.artifact_sha256.items():
            if not _HEX_SHA256_RE.match(digest):
                raise ValueError(f"artifact_sha256[{name!r}] must be a 64-char hex SHA-256.")
        return self


class _CliArgumentError(Exception):
    """Raised on invalid CLI flags or arguments -> exit 2."""


class _CliInputOrIoError(Exception):
    """Raised on missing/corrupt inputs, overwrite collisions, or IO errors -> exit 4."""


class _ParserExit(Exception):
    """Internal sentinel replacing argparse sys.exit() cleanly for in-process testing."""

    def __init__(self, status: int) -> None:
        super().__init__(status)
        self.status = status


class _EvaluationArgumentParser(argparse.ArgumentParser):
    """ArgumentParser subclass routing output to caller streams without calling sys.exit."""

    def __init__(
        self,
        *args: Any,
        stdout_stream: TextIO | None = None,
        stderr_stream: TextIO | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._stdout_stream = stdout_stream
        self._stderr_stream = stderr_stream

    def _print_message(self, message: str, file: TextIO | None = None) -> None:
        if not message:
            return
        if file is sys.stderr and self._stderr_stream is not None:
            file = self._stderr_stream
        elif file in (None, sys.stdout) and self._stdout_stream is not None:
            file = self._stdout_stream
        elif file is None:
            file = sys.stderr
        file.write(message)

    def exit(self, status: int = 0, message: str | None = None) -> Any:  # type: ignore[override]
        if message:
            target = (
                self._stderr_stream
                if status != 0 and self._stderr_stream is not None
                else self._stdout_stream
                if status == 0 and self._stdout_stream is not None
                else (sys.stderr if status != 0 else sys.stdout)
            )
            target.write(message)
        raise _ParserExit(status)

    def error(self, message: str) -> Any:  # type: ignore[override]
        self.print_usage(self._stderr_stream or sys.stderr)
        self.exit(CliExitCode.INVALID_ARGUMENTS, f"{self.prog}: error: {message}\n")


def _record_supplied_threshold(
    namespace: argparse.Namespace,
    option_string: str | None,
    dest: str,
) -> None:
    supplied = list(getattr(namespace, "_supplied_threshold_flags", ()))
    supplied.append(option_string or dest)
    setattr(namespace, "_supplied_threshold_flags", supplied)


class _TrackedThresholdStoreAction(argparse.Action):
    """argparse store action recording explicitly supplied threshold flags."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, values)
        _record_supplied_threshold(namespace, option_string, self.dest)


class _TrackedThresholdStoreTrueAction(argparse.Action):
    """argparse store_true action recording explicitly supplied threshold flags."""

    def __init__(self, option_strings: Sequence[str], dest: str, **kwargs: Any) -> None:
        kwargs.setdefault("nargs", 0)
        kwargs.setdefault("default", False)
        super().__init__(option_strings, dest, **kwargs)

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, True)
        _record_supplied_threshold(namespace, option_string, self.dest)


class _TrackedThresholdAppendAction(argparse.Action):
    """argparse append action recording explicitly supplied threshold flags."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        current = list(getattr(namespace, self.dest, []) or [])
        current.append(values)
        setattr(namespace, self.dest, current)
        _record_supplied_threshold(namespace, option_string, self.dest)


def _add_threshold_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-regression-delta",
        type=float,
        default=0.0,
        action=_TrackedThresholdStoreAction,
        help="Maximum tolerated regression delta before failing (default: 0.0).",
    )
    parser.add_argument(
        "--min-improvement-delta",
        type=float,
        default=1e-12,
        action=_TrackedThresholdStoreAction,
        help="Minimum positive quality delta required to classify an improvement (default: 1e-12).",
    )
    parser.add_argument(
        "--metric-threshold",
        action=_TrackedThresholdAppendAction,
        default=[],
        metavar="NAME=FLOAT",
        help="Override max regression delta for a specific metric (repeatable).",
    )
    parser.add_argument(
        "--allow-newly-undefined",
        action=_TrackedThresholdStoreTrueAction,
        help="Warn instead of failing when a metric transitions AVAILABLE -> UNDEFINED.",
    )
    parser.add_argument(
        "--allow-missing-metric",
        action=_TrackedThresholdStoreTrueAction,
        help="Warn instead of failing when a baseline metric is missing in current.",
    )
    parser.add_argument(
        "--allow-dataset-version-mismatch",
        action=_TrackedThresholdStoreTrueAction,
        help="Downgrade dataset_version mismatch from INCOMPATIBLE to warning.",
    )
    parser.add_argument(
        "--allow-cross-run-mode",
        action=_TrackedThresholdStoreTrueAction,
        help="Allow comparing reports with differing run modes (emits warning).",
    )
    parser.add_argument(
        "--fail-on-denominator-change",
        action=_TrackedThresholdStoreTrueAction,
        help="Fail overall_passed when any metric denominator or applicability count shifts.",
    )
    parser.add_argument(
        "--allow-new-db-mutation",
        action=_TrackedThresholdStoreTrueAction,
        help="Relax baseline DB mutation gate during comparison (never masks live run exit 5).",
    )
    parser.add_argument(
        "--allow-unverified-db-snapshot",
        action=_TrackedThresholdStoreTrueAction,
        help="Relax baseline unverified snapshot gate during comparison (never masks live run exit 5).",
    )
    parser.add_argument(
        "--allow-new-unexpected-failure",
        action=_TrackedThresholdStoreTrueAction,
        help="Relax baseline unexpected-failure comparison gate (never masks live run exit 5).",
    )


def build_cli_parser(
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> argparse.ArgumentParser:
    """Build the MemoryMesh evaluation CLI ArgumentParser cleanly using stdlib argparse."""
    parser = _EvaluationArgumentParser(
        prog="python -m app.evaluation",
        description="MemoryMesh Stage 7.3 offline evaluation, reporting, and regression CLI.",
        stdout_stream=stdout,
        stderr_stream=stderr,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {CLI_VERSION}",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        parser_class=lambda **kw: _EvaluationArgumentParser(
            stdout_stream=stdout, stderr_stream=stderr, **kw
        ),
    )

    # 1. run
    p_run = subparsers.add_parser(
        "run",
        help="Execute an offline benchmark suite and optionally compare/save artifacts.",
        description=(
            "Execute benchmark cases offline via BenchmarkRunner. "
            "Multiple --case values form a union; multiple --category values form a union; "
            "combining --case and --category selects their intersection."
        ),
    )
    p_run.add_argument(
        "--suite",
        default="builtin",
        help="Benchmark suite JSON path or 'builtin' for the core 21-case suite (default: builtin).",
    )
    p_run.add_argument(
        "--mode",
        default="offline_fake",
        help="Execution mode: 'offline_fake' (default) or 'deterministic_no_llm'. 'live_gemini' is rejected.",
    )
    p_run.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Number of fresh isolated repeats per case (1..20, default: 1).",
    )
    p_run.add_argument(
        "--case",
        action="append",
        dest="cases",
        default=[],
        metavar="CASE_ID",
        help="Filter by case_id (repeatable).",
    )
    p_run.add_argument(
        "--category",
        action="append",
        dest="categories",
        default=[],
        metavar="CATEGORY",
        help="Filter by BenchmarkCategory (repeatable).",
    )
    p_run.add_argument(
        "--require-all-categories",
        action="store_true",
        help="Require full 17-category coverage (cannot combine with --case or --category).",
    )
    p_run.add_argument(
        "--baseline",
        metavar="REPORT_JSON",
        default=None,
        help="Optional saved baseline EvaluationReport JSON for regression comparison.",
    )
    p_run.add_argument(
        "--output-dir",
        metavar="DIR",
        default=None,
        help="Optional output directory where the complete artifact bundle will be written.",
    )
    p_run.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output artifacts in --output-dir (never overwrites input files).",
    )
    p_run.add_argument(
        "--report-timestamp",
        metavar="ISO8601",
        default=None,
        help="Optional timezone-aware ISO-8601 timestamp override for report.run_timestamp only.",
    )
    p_run.add_argument(
        "--format",
        choices=("summary", "json", "markdown"),
        default="summary",
        help="Stdout format (does not affect --output-dir artifact bundle; default: summary).",
    )
    _add_threshold_arguments(p_run)

    # 2. compare
    p_cmp = subparsers.add_parser(
        "compare",
        help="Compare a current EvaluationReport JSON against a saved baseline JSON.",
    )
    p_cmp.add_argument("--baseline", required=True, metavar="REPORT_JSON", help="Baseline report JSON.")
    p_cmp.add_argument("--current", required=True, metavar="REPORT_JSON", help="Current report JSON.")
    p_cmp.add_argument(
        "--output-dir",
        metavar="DIR",
        default=None,
        help="Optional directory to write comparison.json, comparison.md, and run_manifest.json.",
    )
    p_cmp.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing comparison artifacts in --output-dir (never overwrites --baseline/--current).",
    )
    p_cmp.add_argument(
        "--report-timestamp",
        metavar="ISO8601",
        default=None,
        help="Optional timezone-aware ISO-8601 timestamp for run_manifest.json report_timestamp.",
    )
    p_cmp.add_argument(
        "--format",
        choices=("summary", "json", "markdown"),
        default="summary",
        help="Stdout format (default: summary).",
    )
    _add_threshold_arguments(p_cmp)

    # 3. validate
    p_val = subparsers.add_parser(
        "validate",
        help="Strictly validate a benchmark suite JSON or saved EvaluationReport JSON.",
    )
    val_group = p_val.add_mutually_exclusive_group(required=True)
    val_group.add_argument(
        "--suite",
        metavar="PATH_OR_BUILTIN",
        help="Suite JSON path or 'builtin' to validate.",
    )
    val_group.add_argument(
        "--report",
        metavar="REPORT_JSON",
        help="Saved EvaluationReport JSON path to validate.",
    )
    p_val.add_argument(
        "--require-all-categories",
        action="store_true",
        help="For --suite validation, enforce all 17 BenchmarkCategory values.",
    )
    p_val.add_argument(
        "--format",
        choices=("summary", "json"),
        default="summary",
        help="Stdout output format (default: summary).",
    )

    # 4. list-cases
    p_list = subparsers.add_parser(
        "list-cases",
        help="List benchmark cases in the built-in suite or a suite JSON file.",
    )
    p_list.add_argument(
        "--suite",
        default="builtin",
        help="Benchmark suite JSON path or 'builtin' (default: builtin).",
    )
    p_list.add_argument(
        "--category",
        action="append",
        dest="categories",
        default=[],
        metavar="CATEGORY",
        help="Filter listed cases by BenchmarkCategory (repeatable).",
    )
    p_list.add_argument(
        "--tag",
        action="append",
        dest="tags",
        default=[],
        metavar="TAG",
        help="Filter listed cases by tag (repeatable).",
    )
    p_list.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="Stdout output format (default: table).",
    )

    return parser


def _validate_output_dir_arg(raw_output_dir: str | None) -> Path | None:
    if raw_output_dir is None:
        return None
    if not raw_output_dir.strip():
        raise _CliArgumentError("--output-dir cannot be empty or whitespace-only.")
    return Path(raw_output_dir)


def _parse_iso_timestamp(raw: str | None) -> datetime | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        raise _CliArgumentError("--report-timestamp cannot be empty.")
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise _CliArgumentError(f"Invalid --report-timestamp ISO-8601 string: {raw!r}.") from exc
    if parsed.tzinfo is None or parsed.tzinfo.utcoffset(parsed) is None:
        raise _CliArgumentError(
            f"--report-timestamp {raw!r} must include timezone offset or 'Z'."
        )
    return parsed.astimezone(timezone.utc)


def _build_thresholds_from_args(args: argparse.Namespace) -> "RegressionThresholds":
    from app.evaluation.regression import RegressionThresholds

    per_metric: dict[str, float] = {}
    for entry in args.metric_threshold:
        if "=" not in entry:
            raise _CliArgumentError(
                f"Invalid --metric-threshold {entry!r}; expected NAME=FLOAT."
            )
        name, raw_val = entry.split("=", 1)
        clean_name = name.strip()
        if not clean_name:
            raise _CliArgumentError(f"Empty metric name in --metric-threshold {entry!r}.")
        try:
            val = float(raw_val.strip())
        except ValueError as exc:
            raise _CliArgumentError(
                f"Invalid numeric threshold in --metric-threshold {entry!r}."
            ) from exc
        per_metric[clean_name] = val

    try:
        return RegressionThresholds(
            max_regression_delta=args.max_regression_delta,
            min_improvement_delta=args.min_improvement_delta,
            per_metric_max_regression_delta=per_metric,
            fail_on_newly_undefined=not args.allow_newly_undefined,
            fail_on_missing_metric=not args.allow_missing_metric,
            fail_on_dataset_version_mismatch=not args.allow_dataset_version_mismatch,
            allow_cross_run_mode_comparison=args.allow_cross_run_mode,
            fail_on_denominator_change=args.fail_on_denominator_change,
            fail_on_new_database_mutation=not args.allow_new_db_mutation,
            fail_on_unverified_database_snapshot=not args.allow_unverified_db_snapshot,
            fail_on_new_unexpected_failure=not args.allow_new_unexpected_failure,
        )
    except ValidationError as exc:
        raise _CliArgumentError(f"Invalid regression threshold configuration: {exc}") from exc


def _resolve_input_suite(suite_arg: str, *, require_all_categories: bool) -> Any:
    from app.evaluation.datasets import build_stage7_core_suite, load_benchmark_suite_file

    if suite_arg == "builtin":
        suite = build_stage7_core_suite()
        if require_all_categories:
            from app.evaluation.models import validate_benchmark_suite

            return validate_benchmark_suite(suite, require_all_categories=True)
        return suite

    suite_path = Path(suite_arg)
    if not os.path.lexists(suite_path):
        raise _CliInputOrIoError(f"Suite file does not exist: {suite_path}")
    if suite_path.is_dir():
        raise _CliInputOrIoError(f"Suite path is a directory, not a file: {suite_path}")
    try:
        return load_benchmark_suite_file(
            suite_path, require_all_categories=require_all_categories
        )
    except (OSError, ValueError, ValidationError, json.JSONDecodeError) as exc:
        raise _CliInputOrIoError(f"Failed to load suite {suite_path}: {exc}") from exc


def _load_report_input(path_str: str, *, role: str) -> "EvaluationReport":
    from app.evaluation.reports import load_evaluation_report_file

    p = Path(path_str)
    if not os.path.lexists(p):
        raise _CliInputOrIoError(f"{role} report file does not exist: {p}")
    if p.is_dir():
        raise _CliInputOrIoError(f"{role} report path is a directory, not a file: {p}")
    try:
        return load_evaluation_report_file(p)
    except (OSError, ValueError, ValidationError, json.JSONDecodeError) as exc:
        raise _CliInputOrIoError(f"Invalid {role} report {p}: {exc}") from exc


def _filter_suite(
    suite: Any,
    *,
    case_ids: Sequence[str],
    categories: Sequence[str],
    require_all_categories: bool,
) -> tuple[Any, tuple[str, ...], tuple[str, ...], bool]:
    from app.evaluation.models import BenchmarkCategory, BenchmarkSuite, validate_benchmark_suite

    dedup_cases = tuple(dict.fromkeys(c.strip() for c in case_ids if c is not None))
    dedup_cats = tuple(dict.fromkeys(c.strip() for c in categories if c is not None))
    is_filtered = bool(dedup_cases or dedup_cats)

    if is_filtered and require_all_categories:
        raise _CliArgumentError(
            "--require-all-categories cannot be combined with --case or --category filters."
        )

    valid_categories = {cat.value for cat in BenchmarkCategory}
    for cat in dedup_cats:
        if cat not in valid_categories:
            raise _CliArgumentError(
                f"Unknown --category {cat!r}. Valid categories: {', '.join(sorted(valid_categories))}."
            )

    suite_case_ids = {c.case_id for c in suite.cases}
    for cid in dedup_cases:
        if cid not in suite_case_ids:
            raise _CliArgumentError(f"Unknown --case {cid!r} not present in suite {suite.dataset_id!r}.")

    if not is_filtered:
        return suite, (), (), False

    selected = tuple(
        c
        for c in suite.cases
        if (not dedup_cases or c.case_id in dedup_cases)
        and (not dedup_cats or c.category.value in dedup_cats)
    )
    if not selected:
        raise _CliArgumentError(
            "Filtered --case and --category intersection matched 0 benchmark cases."
        )

    filtered_suite = BenchmarkSuite(
        dataset_id=suite.dataset_id,
        dataset_version=suite.dataset_version,
        schema_version=suite.schema_version,
        description=suite.description,
        default_as_of=suite.default_as_of,
        cases=selected,
    )
    validated = validate_benchmark_suite(filtered_suite, require_all_categories=False)
    return validated, tuple(c.case_id for c in validated.cases), dedup_cats, True


def _source_reproducibility_from_fingerprint(
    fp: "SourceFingerprint",
) -> tuple[SourceReproducibilityState, bool]:
    from app.evaluation.reports import GitWorkingTreeState

    if fp.working_tree_state is GitWorkingTreeState.CLEAN:
        return SourceReproducibilityState.VERIFIED_CLEAN_COMMIT, True
    if fp.working_tree_state is GitWorkingTreeState.DIRTY:
        return SourceReproducibilityState.NON_REPRODUCIBLE_DIRTY_TREE, False
    return SourceReproducibilityState.UNVERIFIED_SOURCE_UNAVAILABLE, False


def _expected_artifacts_for(command: Literal["run", "compare"], *, has_comparison: bool) -> tuple[str, ...]:
    if command == "run":
        return (
            ("comparison.json", "comparison.md", "report.json", "report.md")
            if has_comparison
            else ("report.json", "report.md")
        )
    return ("comparison.json", "comparison.md")


def _resolve_strict_false(path: Path) -> Path:
    try:
        return path.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise _CliInputOrIoError(f"Failed closed resolving path safely ({path}): {exc}") from exc


def _dir_identity(path: Path) -> tuple[int, int]:
    try:
        st = os.stat(path)
    except OSError as exc:
        raise _CliInputOrIoError(f"Failed closed inspecting output directory {path}: {exc}") from exc
    return (st.st_dev, st.st_ino)


def _check_no_input_collision(
    candidates: Sequence[Path],
    input_paths: Sequence[Path],
) -> None:
    resolved_inputs: list[tuple[Path, Path, str]] = []
    for inp in input_paths:
        res = _resolve_strict_false(inp)
        resolved_inputs.append((inp, res, os.path.normcase(str(res))))

    for cand in candidates:
        res_cand = _resolve_strict_false(cand)
        norm_cand = os.path.normcase(str(res_cand))
        for raw_inp, res_inp, norm_inp in resolved_inputs:
            if norm_cand == norm_inp:
                raise _CliInputOrIoError(
                    "Refusing to write or stage into protected input path or alias."
                )
            try:
                if os.path.lexists(cand) and os.path.lexists(raw_inp):
                    if os.path.samefile(cand, raw_inp):
                        raise _CliInputOrIoError(
                            "Refusing to overwrite protected input file or hard-linked alias."
                        )
                if os.path.lexists(res_cand) and os.path.lexists(res_inp):
                    if os.path.samefile(res_cand, res_inp):
                        raise _CliInputOrIoError(
                            "Refusing to overwrite resolved protected input alias or hard link."
                        )
            except OSError as exc:
                raise _CliInputOrIoError(
                    f"Fail-closed alias safety check error: {exc}"
                ) from exc


def _preflight_output_directory(
    output_dir: Path,
    *,
    expected_set: tuple[str, ...],
    protected_inputs: Sequence[Path],
    force: bool,
    staging_tag: str,
) -> Path:
    if os.path.lexists(output_dir):
        resolved_dir = _resolve_strict_false(output_dir)
        try:
            if not resolved_dir.exists() or not resolved_dir.is_dir():
                raise _CliInputOrIoError(
                    f"Output target {output_dir} exists and is not a valid directory."
                )
        except OSError as exc:
            raise _CliInputOrIoError(f"Fail-closed directory check error: {exc}") from exc
    else:
        probe = output_dir.parent
        while probe != probe.parent and not os.path.lexists(probe):
            probe = probe.parent
        try:
            resolved_ancestor = probe.resolve(strict=True)
            if not resolved_ancestor.is_dir():
                raise _CliInputOrIoError(
                    f"Parent path {probe} for output directory is not a directory."
                )
        except (OSError, RuntimeError) as exc:
            raise _CliInputOrIoError(f"Fail-closed parent resolution error: {exc}") from exc
        resolved_dir = _resolve_strict_false(output_dir)

    candidates: list[Path] = []
    for name in _ALL_BUNDLE_FILENAMES:
        candidates.append(output_dir / name)
        candidates.append(resolved_dir / name)
    for name in (*expected_set, "run_manifest.json"):
        tmp_name = f".tmp_{name}.{staging_tag}"
        candidates.append(output_dir / tmp_name)
        candidates.append(resolved_dir / tmp_name)

    _check_no_input_collision(candidates, protected_inputs)

    if resolved_dir.exists():
        try:
            existing_entries = {entry.name for entry in os.scandir(resolved_dir)}
        except OSError as exc:
            raise _CliInputOrIoError(f"Cannot inspect output directory {output_dir}: {exc}") from exc
        conflicts = [
            name
            for name in existing_entries
            if name in _ALL_BUNDLE_FILENAMES or name.startswith(".tmp_")
        ]
        if conflicts and not force:
            raise _CliInputOrIoError(
                "Output directory already contains existing or partial artifacts; "
                "use a clean directory or pass --force."
            )

    return resolved_dir


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_staged_file(path: Path, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(str(path), flags, 0o644)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            if os.path.lexists(path):
                os.unlink(path)
        except OSError:
            pass
        raise


def _write_artifact_bundle(
    output_dir: Path,
    *,
    payloads: dict[str, str],
    expected_set: tuple[str, ...],
    manifest_builder: Callable[[dict[str, str]], EvaluationRunManifest],
    protected_inputs: Sequence[Path],
    force: bool,
    staging_tag: str,
    replace_hook: Callable[[str], None] | None = None,
) -> EvaluationRunManifest:
    if tuple(sorted(payloads)) != expected_set:
        raise RuntimeError(
            f"Internal artifact mismatch: {tuple(sorted(payloads))} != {expected_set}"
        )

    resolved_dir = _preflight_output_directory(
        output_dir,
        expected_set=expected_set,
        protected_inputs=protected_inputs,
        force=force,
        staging_tag=staging_tag,
    )

    encoded_payloads = {name: payloads[name].encode("utf-8") for name in expected_set}
    hashes = {name: _sha256_hex(encoded_payloads[name]) for name in expected_set}
    manifest = manifest_builder(hashes)
    manifest_bytes = (
        json.dumps(
            manifest.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
            allow_nan=False,
            ensure_ascii=False,
        )
        + "\n"
    ).encode("utf-8")

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        real_dir = output_dir.resolve(strict=True)
        if not real_dir.is_dir():
            raise _CliInputOrIoError(f"Output directory {output_dir} is not a directory.")
    except _CliInputOrIoError:
        raise
    except (OSError, RuntimeError) as exc:
        raise _CliInputOrIoError(f"Cannot create output directory {output_dir}: {exc}") from exc

    if os.path.normcase(str(real_dir)) != os.path.normcase(str(resolved_dir)):
        raise _CliInputOrIoError("Fail-closed: resolved output directory target changed.")

    initial_identity = _dir_identity(real_dir)
    staged_paths: dict[str, Path] = {}

    try:
        # Stage all payload artifacts and manifest to temp files
        for name in expected_set:
            tmp_path = real_dir / f".tmp_{name}.{staging_tag}"
            _check_no_input_collision([tmp_path, real_dir / name], protected_inputs)
            _write_staged_file(tmp_path, encoded_payloads[name])
            staged_paths[name] = tmp_path

        manifest_tmp = real_dir / f".tmp_run_manifest.json.{staging_tag}"
        _check_no_input_collision(
            [manifest_tmp, real_dir / "run_manifest.json"], protected_inputs
        )
        _write_staged_file(manifest_tmp, manifest_bytes)
        staged_paths["run_manifest.json"] = manifest_tmp

        # Under --force, invalidate any pre-existing run_manifest.json BEFORE replacing
        # sibling payloads so an interrupted overwrite never leaves an old complete manifest.
        if force:
            cur_dir = output_dir.resolve(strict=True)
            if _dir_identity(cur_dir) != initial_identity:
                raise _CliInputOrIoError(
                    "Fail-closed: output directory identity changed before manifest invalidation."
                )
            existing_manifest = cur_dir / "run_manifest.json"
            if os.path.lexists(existing_manifest):
                _check_no_input_collision([existing_manifest], protected_inputs)
                os.unlink(existing_manifest)

        # Replace sibling payload artifacts first, revalidating directory identity before each
        for name in expected_set:
            if replace_hook is not None:
                replace_hook(name)
            cur_dir = output_dir.resolve(strict=True)
            if _dir_identity(cur_dir) != initial_identity:
                raise _CliInputOrIoError(
                    "Fail-closed: output directory identity changed before artifact commit."
                )
            target = cur_dir / name
            _check_no_input_collision([target], protected_inputs)
            os.replace(staged_paths[name], target)
            staged_paths.pop(name, None)

        # Clean stale managed sibling artifacts when --force produced a smaller bundle
        if force:
            stale_names = sorted(
                set(_ALL_BUNDLE_FILENAMES) - set(expected_set) - {"run_manifest.json"}
            )
            for stale_name in stale_names:
                cur_dir = output_dir.resolve(strict=True)
                if _dir_identity(cur_dir) != initial_identity:
                    raise _CliInputOrIoError(
                        "Fail-closed: output directory identity changed before stale cleanup."
                    )
                stale_path = cur_dir / stale_name
                if os.path.lexists(stale_path):
                    _check_no_input_collision([stale_path], protected_inputs)
                    os.unlink(stale_path)

        # Replace run_manifest.json VERY LAST
        if replace_hook is not None:
            replace_hook("run_manifest.json")
        cur_dir = output_dir.resolve(strict=True)
        if _dir_identity(cur_dir) != initial_identity:
            raise _CliInputOrIoError(
                "Fail-closed: output directory identity changed before manifest commit."
            )
        manifest_target = cur_dir / "run_manifest.json"
        _check_no_input_collision([manifest_target], protected_inputs)
        os.replace(staged_paths["run_manifest.json"], manifest_target)
        staged_paths.pop("run_manifest.json", None)

    except _CliInputOrIoError:
        raise
    except (OSError, RuntimeError) as exc:
        raise _CliInputOrIoError(f"Failed writing evaluation artifact bundle: {exc}") from exc
    finally:
        for leftover in list(staged_paths.values()):
            try:
                if os.path.lexists(leftover):
                    os.unlink(leftover)
            except OSError:
                pass
        # Best-effort sweep of any lingering .tmp_*.<staging_tag> in real_dir
        try:
            if real_dir.exists() and real_dir.is_dir():
                for entry in os.scandir(real_dir):
                    if entry.name.startswith(".tmp_") and entry.name.endswith(f".{staging_tag}"):
                        try:
                            os.unlink(entry.path)
                        except OSError:
                            pass
        except OSError:
            pass

    return manifest


def _format_run_summary(
    report: "EvaluationReport",
    comparison: "BaselineComparisonReport | None",
    *,
    is_filtered: bool,
) -> str:
    lines = [
        f"Dataset: {report.dataset.dataset_id} v{report.dataset.dataset_version}",
        f"Mode: {report.run_mode} (repeat_runs={report.repeat_runs}, filtered={is_filtered})",
        f"Source: {report.source_fingerprint.source_label}",
        (
            f"Execution: {report.execution_summary.succeeded_cases}/{report.execution_summary.total_cases} succeeded, "
            f"{report.execution_summary.unexpected_failure_cases} unexpected failures"
        ),
        f"Exact Match: {report.exact_match_passed_count}/{report.exact_match_total_count}",
        (
            f"DB Integrity: all_cases_verified={report.database_integrity.all_cases_verified}, "
            f"mutated_cases={report.database_integrity.mutated_case_count}, "
            f"unverified_cases={report.database_integrity.unverified_case_count}"
        ),
        (
            f"Determinism: {report.determinism.consistent_case_count}/{report.determinism.checked_case_count} "
            f"consistent (inconsistent={len(report.determinism.inconsistent_case_ids)})"
        ),
    ]
    if comparison is not None:
        lines.append(
            f"Comparison: compatibility={comparison.compatibility.status}, "
            f"overall_passed={comparison.overall_passed}, "
            f"regressions={comparison.regression_count}, "
            f"improvements={comparison.improvement_count}"
        )
    return "\n".join(lines) + "\n"


def _format_compare_summary(comparison: "BaselineComparisonReport") -> str:
    lines = [
        f"Compatibility: {comparison.compatibility.status}",
        f"Overall Passed: {comparison.overall_passed}",
        (
            f"Metrics: regressions={comparison.regression_count}, "
            f"improvements={comparison.improvement_count}, "
            f"unchanged={comparison.unchanged_count}, "
            f"newly_undefined={comparison.newly_undefined_count}, "
            f"missing={comparison.missing_metric_count}, "
            f"incomparable={comparison.incomparable_count}"
        ),
        (
            f"DB Comparison: integrity_passed={comparison.database_integrity.overall_integrity_passed}, "
            f"confirmed_regressions={len(comparison.database_integrity.confirmed_regression_case_ids)}, "
            f"incomparable_current_mutations={len(comparison.database_integrity.incomparable_current_mutation_case_ids)}, "
            f"current_observed_mutations={len(comparison.database_integrity.current_observed_mutation_case_ids)}"
        ),
    ]
    return "\n".join(lines) + "\n"


def _handle_run(
    args: argparse.Namespace,
    *,
    stdout: TextIO,
    runner_override: Any = None,
) -> int:
    from app.evaluation.regression import (
        CompatibilityStatus,
        attach_comparison_to_report,
        compare_evaluation_reports,
        render_comparison_markdown_section,
    )
    from app.evaluation.reports import (
        build_evaluation_report,
        export_evaluation_report_json,
        render_evaluation_report_markdown,
    )
    from app.evaluation.runner import (
        BenchmarkRunner,
        BenchmarkRunnerConfig,
        UnsupportedRunModeError,
    )

    if args.mode == "live_gemini":
        raise _CliArgumentError(
            "EvaluationRunMode.LIVE_GEMINI is not permitted in offline evaluation CLI."
        )
    if args.mode not in {"offline_fake", "deterministic_no_llm"}:
        raise _CliArgumentError(
            f"Invalid --mode {args.mode!r}; expected 'offline_fake' or 'deterministic_no_llm'."
        )
    if args.repeat < 1 or args.repeat > 20:
        raise _CliArgumentError("--repeat must be between 1 and 20.")

    override_ts = _parse_iso_timestamp(args.report_timestamp)
    output_dir = _validate_output_dir_arg(args.output_dir)
    validated_thresholds = _build_thresholds_from_args(args)
    if args.baseline is None:
        supplied_flags = tuple(getattr(args, "_supplied_threshold_flags", ()))
        if supplied_flags:
            raise _CliArgumentError(
                f"Regression threshold/comparison flag(s) {', '.join(supplied_flags)} require --baseline."
            )
        thresholds = None
    else:
        thresholds = validated_thresholds

    protected_inputs: list[Path] = []
    if args.suite != "builtin":
        protected_inputs.append(Path(args.suite))
    if args.baseline is not None:
        protected_inputs.append(Path(args.baseline))

    expected_set = _expected_artifacts_for("run", has_comparison=(args.baseline is not None))
    staging_tag = f"{os.getpid()}.{secrets.token_hex(4)}"

    if output_dir is not None:
        _preflight_output_directory(
            output_dir,
            expected_set=expected_set,
            protected_inputs=protected_inputs,
            force=args.force,
            staging_tag=staging_tag,
        )

    base_suite = _resolve_input_suite(
        args.suite,
        require_all_categories=bool(args.require_all_categories and not (args.cases or args.categories)),
    )
    active_suite, selected_case_ids, selected_categories, is_filtered = _filter_suite(
        base_suite,
        case_ids=args.cases,
        categories=args.categories,
        require_all_categories=args.require_all_categories,
    )

    baseline_report = (
        _load_report_input(args.baseline, role="baseline")
        if args.baseline is not None
        else None
    )

    runner = runner_override if runner_override is not None else BenchmarkRunner()
    try:
        cfg = BenchmarkRunnerConfig(
            run_mode=args.mode,
            repeat_runs=args.repeat,
            validate_suite=True,
            require_all_categories=bool(args.require_all_categories and not is_filtered),
            verify_read_only_db=True,
        )
    except ValidationError as exc:
        raise _CliArgumentError(f"Invalid runner configuration: {exc}") from exc

    started_at = datetime.now(timezone.utc)
    try:
        run_result = runner.run(active_suite, config=cfg)
    except UnsupportedRunModeError as exc:
        raise _CliArgumentError(str(exc)) from exc
    finished_at = datetime.now(timezone.utc)

    effective_report_ts = override_ts if override_ts is not None else finished_at
    extra_limitations: tuple[str, ...] = (
        (
            f"Filtered benchmark subset execution ({len(selected_case_ids)} case(s) selected); "
            "results do not cover unselected suite cases.",
        )
        if is_filtered
        else ()
    )
    report = build_evaluation_report(
        run_result,
        run_timestamp=effective_report_ts,
        additional_limitations=extra_limitations,
    )

    comparison: BaselineComparisonReport | None = None
    if baseline_report is not None:
        comparison = compare_evaluation_reports(
            baseline_report,
            report,
            thresholds=thresholds,
        )
        report = attach_comparison_to_report(report, comparison)

    report_json = export_evaluation_report_json(report)
    report_md = render_evaluation_report_markdown(report)

    if output_dir is not None:
        payloads: dict[str, str] = {
            "report.json": report_json + ("\n" if not report_json.endswith("\n") else ""),
            "report.md": report_md,
        }
        if comparison is not None:
            comp_json = json.dumps(
                comparison.model_dump(mode="json"),
                indent=2,
                sort_keys=True,
                allow_nan=False,
                ensure_ascii=False,
            ) + "\n"
            comp_md = (
                f"# Baseline Comparison Report — `{report.dataset.dataset_id}`\n\n"
                + "\n".join(render_comparison_markdown_section(comparison)).rstrip()
                + "\n"
            )
            payloads["comparison.json"] = comp_json
            payloads["comparison.md"] = comp_md

        src_repro, src_verified = _source_reproducibility_from_fingerprint(
            report.source_fingerprint
        )

        def _build_manifest(hashes: dict[str, str]) -> EvaluationRunManifest:
            return EvaluationRunManifest(
                command="run",
                has_comparison=(comparison is not None),
                actual_execution_started_at=started_at,
                actual_execution_finished_at=finished_at,
                report_timestamp=effective_report_ts,
                report_timestamp_overridden=(override_ts is not None),
                dataset_id=report.dataset.dataset_id,
                dataset_version=report.dataset.dataset_version,
                run_mode=report.run_mode,
                repeat_runs=report.repeat_runs,
                selected_case_ids=selected_case_ids,
                selected_categories=selected_categories,
                is_filtered_subset=is_filtered,
                source_fingerprint=report.source_fingerprint,
                source_reproducibility=src_repro,
                is_source_revision_verified=src_verified,
                hashed_artifacts=tuple(sorted(hashes)),
                artifact_sha256=hashes,
            )

        _write_artifact_bundle(
            output_dir,
            payloads=payloads,
            expected_set=expected_set,
            manifest_builder=_build_manifest,
            protected_inputs=protected_inputs,
            force=args.force,
            staging_tag=staging_tag,
        )

    if args.format == "json":
        stdout.write(report_json + ("\n" if not report_json.endswith("\n") else ""))
    elif args.format == "markdown":
        stdout.write(report_md)
    else:
        stdout.write(_format_run_summary(report, comparison, is_filtered=is_filtered))

    # Strict deterministic exit-code precedence:
    # 5 (Unexpected execution failure OR DB mutation OR unverified DB) > 3 (Incompatible) > 1 (Mismatch/Regression) > 0
    if (
        report.execution_summary.unexpected_failure_cases > 0
        or report.database_integrity.mutated_case_count > 0
        or report.database_integrity.unverified_case_count > 0
    ):
        return CliExitCode.EXECUTION_OR_INTEGRITY_ERROR

    if comparison is not None and comparison.compatibility.status is CompatibilityStatus.INCOMPATIBLE:
        return CliExitCode.INCOMPATIBLE_BASELINE

    if (
        report.exact_match_passed_count < report.exact_match_total_count
        or bool(report.determinism.inconsistent_case_ids)
        or (comparison is not None and not comparison.overall_passed)
    ):
        return CliExitCode.REGRESSION_OR_QUALITY_FAILURE

    return CliExitCode.SUCCESS


def _handle_compare(args: argparse.Namespace, *, stdout: TextIO) -> int:
    from app.evaluation.regression import (
        CompatibilityStatus,
        compare_evaluation_reports,
        render_comparison_markdown_section,
    )
    from app.evaluation.reports import capture_source_fingerprint

    override_ts = _parse_iso_timestamp(args.report_timestamp)
    output_dir = _validate_output_dir_arg(args.output_dir)
    thresholds = _build_thresholds_from_args(args)
    protected_inputs = [Path(args.baseline), Path(args.current)]
    expected_set = _expected_artifacts_for("compare", has_comparison=True)
    staging_tag = f"{os.getpid()}.{secrets.token_hex(4)}"

    if output_dir is not None:
        _preflight_output_directory(
            output_dir,
            expected_set=expected_set,
            protected_inputs=protected_inputs,
            force=args.force,
            staging_tag=staging_tag,
        )

    baseline = _load_report_input(args.baseline, role="baseline")
    current = _load_report_input(args.current, role="current")

    started_at = datetime.now(timezone.utc)
    comparison = compare_evaluation_reports(baseline, current, thresholds=thresholds)
    finished_at = datetime.now(timezone.utc)
    effective_report_ts = override_ts if override_ts is not None else finished_at

    comp_json = json.dumps(
        comparison.model_dump(mode="json"),
        indent=2,
        sort_keys=True,
        allow_nan=False,
        ensure_ascii=False,
    ) + "\n"
    comp_md = (
        f"# Baseline Comparison Report — `{current.dataset.dataset_id}`\n\n"
        + "\n".join(render_comparison_markdown_section(comparison)).rstrip()
        + "\n"
    )

    if output_dir is not None:
        fp = capture_source_fingerprint()
        src_repro, src_verified = _source_reproducibility_from_fingerprint(fp)

        def _build_manifest(hashes: dict[str, str]) -> EvaluationRunManifest:
            return EvaluationRunManifest(
                command="compare",
                has_comparison=True,
                actual_execution_started_at=started_at,
                actual_execution_finished_at=finished_at,
                report_timestamp=effective_report_ts,
                report_timestamp_overridden=(override_ts is not None),
                dataset_id=current.dataset.dataset_id,
                dataset_version=current.dataset.dataset_version,
                run_mode=current.run_mode,
                repeat_runs=current.repeat_runs,
                source_fingerprint=fp,
                source_reproducibility=src_repro,
                is_source_revision_verified=src_verified,
                hashed_artifacts=tuple(sorted(hashes)),
                artifact_sha256=hashes,
            )

        _write_artifact_bundle(
            output_dir,
            payloads={"comparison.json": comp_json, "comparison.md": comp_md},
            expected_set=expected_set,
            manifest_builder=_build_manifest,
            protected_inputs=protected_inputs,
            force=args.force,
            staging_tag=staging_tag,
        )

    if args.format == "json":
        stdout.write(comp_json)
    elif args.format == "markdown":
        stdout.write(comp_md)
    else:
        stdout.write(_format_compare_summary(comparison))

    if comparison.compatibility.status is CompatibilityStatus.INCOMPATIBLE:
        return CliExitCode.INCOMPATIBLE_BASELINE
    if not comparison.overall_passed:
        return CliExitCode.REGRESSION_OR_QUALITY_FAILURE
    return CliExitCode.SUCCESS


def _handle_validate(args: argparse.Namespace, *, stdout: TextIO) -> int:
    if args.suite is not None:
        suite = _resolve_input_suite(
            args.suite, require_all_categories=args.require_all_categories
        )
        payload = {
            "kind": "benchmark_suite",
            "valid": True,
            "dataset_id": suite.dataset_id,
            "dataset_version": suite.dataset_version,
            "schema_version": suite.schema_version,
            "case_count": len(suite.cases),
            "category_count": len({c.category.value for c in suite.cases}),
        }
    else:
        if args.require_all_categories:
            raise _CliArgumentError(
                "--require-all-categories is only valid when validating --suite."
            )
        report = _load_report_input(args.report, role="evaluation")
        payload = {
            "kind": "evaluation_report",
            "valid": True,
            "report_schema_version": report.report_schema_version,
            "dataset_id": report.dataset.dataset_id,
            "dataset_version": report.dataset.dataset_version,
            "run_mode": report.run_mode,
            "case_count": len(report.case_outcomes),
            "exact_match_passed": report.exact_match_passed_count,
        }

    if args.format == "json":
        stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    else:
        stdout.write(
            f"VALID {payload['kind']}: dataset={payload['dataset_id']} v{payload['dataset_version']} "
            f"(cases={payload['case_count']})\n"
        )
    return CliExitCode.SUCCESS


def _handle_list_cases(args: argparse.Namespace, *, stdout: TextIO) -> int:
    from app.evaluation.models import BenchmarkCategory

    valid_categories = {cat.value for cat in BenchmarkCategory}
    dedup_cats = tuple(dict.fromkeys(c.strip() for c in args.categories))
    dedup_tags = tuple(dict.fromkeys(t.strip() for t in args.tags))
    for cat in dedup_cats:
        if cat not in valid_categories:
            raise _CliArgumentError(
                f"Unknown --category {cat!r}. Valid categories: {', '.join(sorted(valid_categories))}."
            )

    suite = _resolve_input_suite(args.suite, require_all_categories=False)
    filtered = [
        c
        for c in suite.cases
        if (not dedup_cats or c.category.value in dedup_cats)
        and (not dedup_tags or any(t in c.tags for t in dedup_tags))
    ]
    if args.format == "json":
        items = [
            {
                "case_id": c.case_id,
                "category": c.category.value,
                "use_llm": c.use_llm,
                "is_adversarial": c.is_adversarial,
                "provider_scenario": c.provider_scenario.kind.value,
                "tags": list(c.tags),
                "title": c.title,
            }
            for c in filtered
        ]
        stdout.write(json.dumps(items, indent=2, sort_keys=True) + "\n")
    else:
        stdout.write(
            f"Suite: {suite.dataset_id} v{suite.dataset_version} ({len(filtered)}/{len(suite.cases)} cases)\n"
        )
        for c in filtered:
            stdout.write(
                f"- {c.case_id} | {c.category.value} | use_llm={c.use_llm} | "
                f"scenario={c.provider_scenario.kind.value} | {c.title}\n"
            )
    return CliExitCode.SUCCESS


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    runner_override: Any = None,
) -> int:
    """Execute the Stage 7.3.5 evaluation CLI and return a deterministic CliExitCode int."""
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr
    parser = build_cli_parser(stdout=out_stream, stderr=err_stream)

    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except _ParserExit as exc:
        return int(exc.status)
    except KeyboardInterrupt:
        err_stream.write("Interrupted.\n")
        return int(CliExitCode.INTERRUPTED)

    try:
        if args.command == "run":
            return int(_handle_run(args, stdout=out_stream, runner_override=runner_override))
        if args.command == "compare":
            return int(_handle_compare(args, stdout=out_stream))
        if args.command == "validate":
            return int(_handle_validate(args, stdout=out_stream))
        if args.command == "list-cases":
            return int(_handle_list_cases(args, stdout=out_stream))
        raise _CliArgumentError(f"Unknown command: {args.command!r}")
    except KeyboardInterrupt:
        err_stream.write("Interrupted.\n")
        return int(CliExitCode.INTERRUPTED)
    except _CliArgumentError as exc:
        err_stream.write(f"Argument error: {exc}\n")
        return int(CliExitCode.INVALID_ARGUMENTS)
    except _CliInputOrIoError as exc:
        err_stream.write(f"Input/IO error: {exc}\n")
        return int(CliExitCode.INPUT_OR_IO_ERROR)
    except Exception as exc:
        err_stream.write(f"Execution/integrity error ({type(exc).__name__}).\n")
        return int(CliExitCode.EXECUTION_OR_INTEGRITY_ERROR)
