"""Tests for Stage 7.3.5 evaluation CLI, artifact manifest, and fail-closed IO safety."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import pytest

import app.evaluation as evaluation_pkg
from app.evaluation import (
    CLI_VERSION,
    CliExitCode,
    EvaluationRunManifest,
    MANIFEST_SCHEMA_VERSION,
    SourceReproducibilityState,
    build_cli_parser,
    cli as evaluation_cli_module,
    main as cli_main,
)
from app.evaluation.datasets import build_stage7_core_suite, export_benchmark_suite_json
from app.evaluation.models import BenchmarkCategory, BenchmarkSuite, validate_benchmark_suite
from app.evaluation.reports import (
    GitWorkingTreeState,
    SourceFingerprint,
    export_evaluation_report_json,
    load_evaluation_report_file,
)
from app.evaluation.runner import (
    BenchmarkRunResult,
    BenchmarkRunner,
    DatabaseDiffSummary,
    RunnerFailureCategory,
)
from app.core.config import DEFAULT_DB_PATH

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = _REPO_ROOT / "backend"


def _run_cli_in_process(
    argv: list[str],
    *,
    runner_override: Any = None,
) -> tuple[int, str, str]:
    import io

    out = io.StringIO()
    err = io.StringIO()
    code = cli_main(argv, stdout=out, stderr=err, runner_override=runner_override)
    return code, out.getvalue(), err.getvalue()


def _build_single_case_report(
    tmp_path: Path,
    *,
    case_id: str = "curr_01_single_employer",
    mode: str = "offline_fake",
    timestamp: datetime | None = None,
    label: str = "default",
) -> tuple[Path, Any]:
    out_dir = tmp_path / f"seed_{case_id}_{mode}_{label}"
    code, _, err = _run_cli_in_process(
        [
            "run",
            "--case",
            case_id,
            "--mode",
            mode,
            "--output-dir",
            str(out_dir),
        ]
    )
    assert code in {0, 1}, err
    report_path = out_dir / "report.json"
    report = load_evaluation_report_file(report_path)
    if timestamp is not None:
        patched = report.model_copy(update={"run_timestamp": timestamp})
        patched_path = tmp_path / f"patched_{case_id}.json"
        patched_path.write_text(export_evaluation_report_json(patched), encoding="utf-8")
        return patched_path, patched
    return report_path, report


def test_lazy_package_exports_and_parser_metadata() -> None:
    """Package lazily exposes Stage 7.3.5 symbols and builds all four subcommands."""
    assert CLI_VERSION == "1.0.0"
    assert MANIFEST_SCHEMA_VERSION == "1.0"
    assert evaluation_pkg.CliExitCode is CliExitCode
    assert evaluation_pkg.EvaluationRunManifest is EvaluationRunManifest
    assert evaluation_pkg.SourceReproducibilityState is SourceReproducibilityState
    assert evaluation_pkg.build_cli_parser is build_cli_parser
    assert evaluation_pkg.main is cli_main

    code_help, out_help, err_help = _run_cli_in_process(["--help"])
    assert code_help == CliExitCode.SUCCESS
    assert "run" in out_help and "compare" in out_help and "validate" in out_help and "list-cases" in out_help
    assert err_help == ""

    code_ver, out_ver, _ = _run_cli_in_process(["--version"])
    assert code_ver == CliExitCode.SUCCESS
    assert CLI_VERSION in out_ver


def test_windows_invocation_and_subprocess_import_isolation(tmp_path: Path) -> None:
    """Fresh subprocess CLI invocations never import google.genai, dotenv, or forbidden modules."""
    env_from_root = dict(os.environ)
    env_from_root["PYTHONPATH"] = str(_BACKEND_DIR)

    # Probe helper executed inside a clean Python subprocess that runs main() and dumps sys.modules
    probe_code = (
        "import json, sys\n"
        "from app.evaluation.cli import main\n"
        "argv = sys.argv[1:]\n"
        "try:\n"
        "    rc = main(argv)\n"
        "except SystemExit as exc:\n"
        "    rc = int(exc.code or 0)\n"
        "print('__SYS_MODULES__:' + json.dumps(sorted(sys.modules)))\n"
        "raise SystemExit(rc)\n"
    )

    seed_compare_base, _ = _build_single_case_report(
        tmp_path, case_id="curr_01_single_employer", label="iso_cmp_b"
    )
    seed_compare_curr, _ = _build_single_case_report(
        tmp_path, case_id="curr_01_single_employer", label="iso_cmp_c"
    )

    for argv in (
        ["--help"],
        ["run", "--help"],
        ["list-cases", "--format", "json"],
        ["validate", "--suite", "builtin"],
        ["run", "--case", "curr_01_single_employer", "--mode", "offline_fake"],
        ["run", "--case", "curr_01_single_employer", "--mode", "deterministic_no_llm"],
        ["compare", "--baseline", str(seed_compare_base), "--current", str(seed_compare_curr)],
    ):
        proc = subprocess.run(
            [sys.executable, "-c", probe_code, *argv],
            cwd=str(_REPO_ROOT),
            env=env_from_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode in {0, 1}, proc.stderr
        marker_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("__SYS_MODULES__:")][-1]
        loaded = set(json.loads(marker_line.split(":", 1)[1]))
        assert not any(m == "google.genai" or m.startswith("google.genai.") for m in loaded), argv
        assert "dotenv" not in loaded, argv
        if "--help" in argv:
            assert "app.evaluation.runner" not in loaded
            assert "app.evaluation.reports" not in loaded
            assert "app.evaluation.regression" not in loaded
            assert not any(m.startswith("app.intelligence") for m in loaded)
            assert "sqlite3" not in loaded

    # Real python -m app.evaluation execution from backend cwd and from repo root with PYTHONPATH=backend
    res_backend = subprocess.run(
        [sys.executable, "-m", "app.evaluation", "list-cases", "--category", "current_factual"],
        cwd=str(_BACKEND_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_backend.returncode == 0
    assert "curr_01_single_employer" in res_backend.stdout

    res_root = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.evaluation",
            "compare",
            "--baseline",
            str(_build_single_case_report(tmp_path, case_id="curr_01_single_employer")[0]),
            "--current",
            str(_build_single_case_report(tmp_path, case_id="hist_01_past_employer")[0]),
        ],
        cwd=str(_REPO_ROOT),
        env=env_from_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_root.returncode == CliExitCode.INCOMPATIBLE_BASELINE


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["unknown-cmd"],
        ["run", "--unknown-flag"],
        ["run", "--mode", "live_gemini"],
        ["run", "--mode", "invalid_mode"],
        ["run", "--repeat", "0"],
        ["run", "--repeat", "21"],
        ["run", "--repeat", "not_an_int"],
        ["run", "--case", "nonexistent_case"],
        ["run", "--category", "not_a_category"],
        ["run", "--case", "curr_01_single_employer", "--category", "historical_factual"],
        ["run", "--case", "curr_01_single_employer", "--require-all-categories"],
        ["run", "--category", "current_factual", "--require-all-categories"],
        ["run", "--report-timestamp", "2026-01-01T00:00:00"],  # naive datetime
        ["run", "--report-timestamp", "   "],
        ["run", "--baseline", "x.json", "--metric-threshold", "bad_format"],
        ["run", "--baseline", "x.json", "--metric-threshold", "=0.5"],
        ["run", "--baseline", "x.json", "--metric-threshold", "overall_accuracy=nan"],
        ["run", "--baseline", "x.json", "--max-regression-delta", "-0.1"],
        ["run", "--baseline", "x.json", "--max-regression-delta", "nan"],
        # Empty/whitespace output dirs must fail with exit 2 before touching filesystem
        ["run", "--case", "curr_01_single_employer", "--output-dir", ""],
        ["run", "--case", "curr_01_single_employer", "--output-dir", "   "],
        ["compare", "--baseline", "b.json", "--current", "c.json", "--output-dir", ""],
        ["compare", "--baseline", "b.json", "--current", "c.json", "--output-dir", "   "],
        # Threshold flags WITHOUT --baseline (both invalid and valid flags rejected with exit 2)
        ["run", "--max-regression-delta", "-0.5"],
        ["run", "--min-improvement-delta", "-0.1"],
        ["run", "--min-improvement-delta", "nan"],
        ["run", "--min-improvement-delta", "1.5"],
        ["run", "--metric-threshold", "bad_format"],
        ["run", "--metric-threshold", "unknown_metric=0.25"],
        ["run", "--metric-threshold", "exact_case_outcome_match_rate=nan"],
        ["run", "--max-regression-delta", "0.1"],
        ["run", "--min-improvement-delta", "0.01"],
        ["run", "--metric-threshold", "exact_case_outcome_match_rate=0.5"],
        ["run", "--allow-cross-run-mode"],
        ["compare", "--baseline", "b.json", "--current", "c.json", "--report-timestamp", "2026-01-01T00:00:00"],
        ["validate", "--report", "some_report.json", "--require-all-categories"],
        ["list-cases", "--category", "bogus_category"],
    ],
)
def test_invalid_arguments_return_exit_2(argv: list[str]) -> None:
    """Invalid flags, rejected live mode, bad thresholds, and empty filters exit with 2."""
    code, _, _ = _run_cli_in_process(argv)
    assert code == CliExitCode.INVALID_ARGUMENTS


def test_list_cases_and_validate_commands(tmp_path: Path) -> None:
    """list-cases and validate support table/summary/json formats and catch malformed inputs."""
    code, out_table, _ = _run_cli_in_process(["list-cases"])
    assert code == CliExitCode.SUCCESS
    assert "(21/21 cases)" in out_table

    code_tag, out_tag, _ = _run_cli_in_process(
        ["list-cases", "--tag", "provider_failure", "--format", "json"]
    )
    assert code_tag == CliExitCode.SUCCESS
    tagged = json.loads(out_tag)
    assert [item["case_id"] for item in tagged] == [
        "rel_01_provider_timeout_fallback",
        "rel_02_provider_response_error_fallback",
    ]

    code_val, out_val, _ = _run_cli_in_process(
        ["validate", "--suite", "builtin", "--require-all-categories", "--format", "json"]
    )
    assert code_val == CliExitCode.SUCCESS
    val_payload = json.loads(out_val)
    assert val_payload["valid"] is True
    assert val_payload["case_count"] == 21
    assert val_payload["category_count"] == 17

    report_path, _ = _build_single_case_report(tmp_path)
    code_rep, out_rep, _ = _run_cli_in_process(["validate", "--report", str(report_path)])
    assert code_rep == CliExitCode.SUCCESS
    assert "VALID evaluation_report" in out_rep

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    code_bad, _, _ = _run_cli_in_process(["validate", "--report", str(corrupt)])
    assert code_bad == CliExitCode.INPUT_OR_IO_ERROR

    code_missing, _, _ = _run_cli_in_process(["validate", "--suite", str(tmp_path / "missing.json")])
    assert code_missing == CliExitCode.INPUT_OR_IO_ERROR


def test_run_execution_filtering_modes_and_prod_db_untouched() -> None:
    """Execute built-in suite, union/intersection filters, deterministic_no_llm, leaving prod DB intact."""
    db_before = (
        (
            DEFAULT_DB_PATH.exists(),
            DEFAULT_DB_PATH.stat().st_mtime_ns,
            DEFAULT_DB_PATH.stat().st_size,
            hashlib.sha256(DEFAULT_DB_PATH.read_bytes()).hexdigest(),
        )
        if DEFAULT_DB_PATH.exists()
        else None
    )

    # Full built-in suite in offline_fake fails cleanly with exit 1 due to known adv_02 baseline gap
    code_full, out_full_json, _ = _run_cli_in_process(["run", "--format", "json"])
    assert code_full == CliExitCode.REGRESSION_OR_QUALITY_FAILURE
    full_payload = json.loads(out_full_json)
    assert full_payload["exact_match_total_count"] == 21
    assert full_payload["exact_match_passed_count"] == 20
    assert full_payload["database_integrity"]["all_cases_verified"] is True
    assert full_payload["database_integrity"]["mutated_case_count"] == 0

    # Full built-in suite in deterministic_no_llm completes cleanly without unexpected errors
    code_det, out_det, _ = _run_cli_in_process(
        ["run", "--mode", "deterministic_no_llm", "--format", "summary"]
    )
    assert code_det in {CliExitCode.SUCCESS, CliExitCode.REGRESSION_OR_QUALITY_FAILURE}
    assert "unexpected failures" in out_det and "0 unexpected failures" in out_det

    # Passing single case + --repeat 2 exits 0 across formats
    code_pass, out_md, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--case",
            "curr_01_single_employer",  # deduplicated
            "--repeat",
            "2",
            "--format",
            "markdown",
        ]
    )
    assert code_pass == CliExitCode.SUCCESS
    assert "# MemoryMesh Evaluation Report" in out_md

    # Union of categories -> 4 cases
    code_cat, out_cat, _ = _run_cli_in_process(
        [
            "run",
            "--category",
            "current_factual",
            "--category",
            "historical_factual",
            "--format",
            "json",
        ]
    )
    assert code_cat == CliExitCode.SUCCESS
    cat_payload = json.loads(out_cat)
    assert [c["case_id"] for c in cat_payload["case_outcomes"]] == [
        "curr_01_single_employer",
        "hist_01_past_employer",
        "rel_01_provider_timeout_fallback",
        "rel_02_provider_response_error_fallback",
    ]

    # Intersection of --case union and --category -> only curr_01_single_employer
    code_inter, out_inter, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--case",
            "hist_01_past_employer",
            "--category",
            "current_factual",
            "--format",
            "json",
        ]
    )
    assert code_inter == CliExitCode.SUCCESS
    inter_payload = json.loads(out_inter)
    assert [c["case_id"] for c in inter_payload["case_outcomes"]] == ["curr_01_single_employer"]
    assert any("Filtered benchmark subset execution" in lim for lim in inter_payload["limitations"])

    if db_before is None:
        assert not DEFAULT_DB_PATH.exists()
    else:
        db_after = (
            DEFAULT_DB_PATH.exists(),
            DEFAULT_DB_PATH.stat().st_mtime_ns,
            DEFAULT_DB_PATH.stat().st_size,
            hashlib.sha256(DEFAULT_DB_PATH.read_bytes()).hexdigest(),
        )
        assert db_after == db_before


class _FakeRunner:
    """Controllable BenchmarkRunner replacement for exit-code and precedence tests."""

    def __init__(self, outcome_mutator: Any) -> None:
        self._mutator = outcome_mutator

    def run(self, suite: Any, *, config: Any) -> BenchmarkRunResult:
        real_result = BenchmarkRunner().run(suite, config=config)
        return self._mutator(real_result)


def test_exit_code_precedence_integrity_determinism_and_exceptions(tmp_path: Path) -> None:
    """Verify 5 > 3 > 1 > 0 precedence, determinism divergence, exceptions, and KeyboardInterrupt."""
    baseline_path, _ = _build_single_case_report(tmp_path, case_id="hist_01_past_employer")

    def _with_db_mutation(res: BenchmarkRunResult) -> BenchmarkRunResult:
        o = res.case_outcomes[0]
        mutated_diff = DatabaseDiffSummary(
            verified=True,
            mutated=True,
            total_inserted=1,
            table_changes=("facts:+1",),
        )
        new_outcome = o.model_copy(update={"db_diff": mutated_diff})
        return res.model_copy(
            update={
                "case_outcomes": (new_outcome,),
                "summary": res.summary.model_copy(update={"database_mutation_cases": 1}),
            }
        )

    # DB mutation + incompatible baseline -> MUST exit 5 (5 > 3), even with --allow-new-db-mutation!
    code_mut, _, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--baseline",
            str(baseline_path),
            "--allow-new-db-mutation",
        ],
        runner_override=_FakeRunner(_with_db_mutation),
    )
    assert code_mut == CliExitCode.EXECUTION_OR_INTEGRITY_ERROR

    def _with_unverified_db(res: BenchmarkRunResult) -> BenchmarkRunResult:
        o = res.case_outcomes[0]
        unverified_diff = DatabaseDiffSummary(verified=False, mutated=False)
        return res.model_copy(
            update={"case_outcomes": (o.model_copy(update={"db_diff": unverified_diff}),)}
        )

    curr_base_for_unver, _ = _build_single_case_report(
        tmp_path, case_id="curr_01_single_employer", label="unver_base"
    )
    code_unver, _, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--baseline",
            str(curr_base_for_unver),
            "--allow-unverified-db-snapshot",
        ],
        runner_override=_FakeRunner(_with_unverified_db),
    )
    assert code_unver == CliExitCode.EXECUTION_OR_INTEGRITY_ERROR

    def _with_unexpected_failure(res: BenchmarkRunResult) -> BenchmarkRunResult:
        o = res.case_outcomes[0]
        bad_outcome = o.model_copy(
            update={
                "execution_succeeded": False,
                "failure_category": RunnerFailureCategory.UNKNOWN,
                "raised_error_code": "SimulatedError",
                "error_summary": "Simulated failure",
                "actual_status": None,
                "actual_overall_support_level": None,
                "actual_llm_calls_made": 0,
            }
        )
        return res.model_copy(
            update={
                "case_outcomes": (bad_outcome,),
                "summary": res.summary.model_copy(
                    update={
                        "succeeded_cases": 0,
                        "failed_cases": 1,
                        "unexpected_failure_cases": 1,
                    }
                ),
            }
        )

    code_fail, _, _ = _run_cli_in_process(
        ["run", "--case", "curr_01_single_employer"],
        runner_override=_FakeRunner(_with_unexpected_failure),
    )
    assert code_fail == CliExitCode.EXECUTION_OR_INTEGRITY_ERROR

    def _with_determinism_divergence(res: BenchmarkRunResult) -> BenchmarkRunResult:
        o = res.case_outcomes[0]
        return res.model_copy(
            update={
                "repeat_runs": 2,
                "case_outcomes": (
                    o.model_copy(
                        update={
                            "determinism": o.determinism.model_copy(update={"consistent": False})
                        }
                    ),
                ),
                "summary": res.summary.model_copy(update={"deterministic_consistent_cases": 0}),
            }
        )

    code_det, _, _ = _run_cli_in_process(
        ["run", "--case", "curr_01_single_employer", "--repeat", "2"],
        runner_override=_FakeRunner(_with_determinism_divergence),
    )
    assert code_det == CliExitCode.REGRESSION_OR_QUALITY_FAILURE

    class _ExplodingRunner:
        def __init__(self, exc: BaseException) -> None:
            self._exc = exc

        def run(self, suite: Any, *, config: Any) -> Any:
            raise self._exc

    code_exc, _, err_exc = _run_cli_in_process(
        ["run", "--case", "curr_01_single_employer"],
        runner_override=_ExplodingRunner(RuntimeError("boom")),
    )
    assert code_exc == CliExitCode.EXECUTION_OR_INTEGRITY_ERROR
    assert "Traceback" not in err_exc

    code_kb, _, _ = _run_cli_in_process(
        ["run", "--case", "curr_01_single_employer"],
        runner_override=_ExplodingRunner(KeyboardInterrupt()),
    )
    assert code_kb == CliExitCode.INTERRUPTED


def test_compare_and_run_baseline_workflows(tmp_path: Path) -> None:
    """Compare handles compatible pass (0), regression (1), thresholds (0), and incompatible (3)."""
    base_path, base_report = _build_single_case_report(
        tmp_path, case_id="curr_01_single_employer", mode="offline_fake", label="base"
    )
    curr_same_path, _ = _build_single_case_report(
        tmp_path, case_id="curr_01_single_employer", mode="offline_fake", label="curr"
    )

    code_ok, out_ok, _ = _run_cli_in_process(
        ["compare", "--baseline", str(base_path), "--current", str(curr_same_path)]
    )
    assert code_ok == CliExitCode.SUCCESS
    assert "Compatibility: compatible" in out_ok

    # Construct degraded compatible report (exact_case_outcome_match_rate drops from 1.0 -> 0.0)
    degraded_suite = tuple(
        (
            m.model_copy(update={"value": 0.0, "numerator": 0})
            if m.name == "exact_case_outcome_match_rate"
            else m
        )
        for m in base_report.suite_metrics
    )
    degraded_cats = tuple(
        c.model_copy(
            update={
                "metrics": tuple(
                    (
                        m.model_copy(update={"value": 0.0, "numerator": 0})
                        if m.name == "exact_case_outcome_match_rate"
                        else m
                    )
                    for m in c.metrics
                )
            }
        )
        for c in base_report.category_metrics
    )
    degraded_report = base_report.model_copy(
        update={
            "suite_metrics": degraded_suite,
            "category_metrics": degraded_cats,
        }
    )
    degraded_path = tmp_path / "degraded.json"
    degraded_path.write_text(export_evaluation_report_json(degraded_report), encoding="utf-8")

    code_reg, out_reg_json, _ = _run_cli_in_process(
        [
            "compare",
            "--baseline",
            str(base_path),
            "--current",
            str(degraded_path),
            "--format",
            "json",
        ]
    )
    assert code_reg == CliExitCode.REGRESSION_OR_QUALITY_FAILURE
    assert json.loads(out_reg_json)["overall_passed"] is False

    code_relaxed, _, _ = _run_cli_in_process(
        [
            "compare",
            "--baseline",
            str(base_path),
            "--current",
            str(degraded_path),
            "--metric-threshold",
            "exact_case_outcome_match_rate=1.0",
            "--format",
            "markdown",
        ]
    )
    assert code_relaxed == CliExitCode.SUCCESS

    # Incompatible cross-mode comparison -> exit 3, unless --allow-cross-run-mode
    det_path, _ = _build_single_case_report(
        tmp_path, case_id="curr_01_single_employer", mode="deterministic_no_llm"
    )
    code_incomp, _, _ = _run_cli_in_process(
        ["compare", "--baseline", str(base_path), "--current", str(det_path)]
    )
    assert code_incomp == CliExitCode.INCOMPATIBLE_BASELINE

    code_cross_ok, _, _ = _run_cli_in_process(
        [
            "compare",
            "--baseline",
            str(base_path),
            "--current",
            str(det_path),
            "--allow-cross-run-mode",
            "--max-regression-delta",
            "1.0",
        ]
    )
    assert code_cross_ok in {CliExitCode.SUCCESS, CliExitCode.REGRESSION_OR_QUALITY_FAILURE}


def test_artifact_bundles_manifest_sha256_timestamp_force_and_cleanup(tmp_path: Path) -> None:
    """Verify exact bundle sets, SHA-256 hashes, non-self-hashing, timestamp override, and --force cleanup."""
    run_no_base_dir = tmp_path / "bundle_run_only"
    override_ts = "2026-06-01T12:34:56Z"
    code1, out1, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--report-timestamp",
            override_ts,
            "--format",
            "summary",
            "--output-dir",
            str(run_no_base_dir),
        ]
    )
    assert code1 == CliExitCode.SUCCESS
    assert {p.name for p in run_no_base_dir.iterdir()} == {
        "report.json",
        "report.md",
        "run_manifest.json",
    }

    manifest1 = EvaluationRunManifest.model_validate(
        json.loads((run_no_base_dir / "run_manifest.json").read_text(encoding="utf-8"))
    )
    assert manifest1.command == "run"
    assert manifest1.has_comparison is False
    assert manifest1.report_timestamp_overridden is True
    assert manifest1.report_timestamp == datetime(2026, 6, 1, 12, 34, 56, tzinfo=timezone.utc)
    assert manifest1.actual_execution_finished_at >= manifest1.actual_execution_started_at
    assert manifest1.actual_execution_started_at.year >= 2026
    assert "run_manifest.json" not in manifest1.hashed_artifacts
    assert "run_manifest.json" not in manifest1.artifact_sha256
    for fname, digest in manifest1.artifact_sha256.items():
        actual_hash = hashlib.sha256((run_no_base_dir / fname).read_bytes()).hexdigest()
        assert actual_hash == digest

    # Refusing overwrite without --force -> exit 4
    code_refuse, _, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--output-dir",
            str(run_no_base_dir),
        ]
    )
    assert code_refuse == CliExitCode.INPUT_OR_IO_ERROR

    # With --baseline + --force -> writes all 5 files including comparison.*
    run_with_base_dir = tmp_path / "bundle_force_lifecycle"
    code2, _, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--baseline",
            str(run_no_base_dir / "report.json"),
            "--output-dir",
            str(run_with_base_dir),
        ]
    )
    assert code2 == CliExitCode.SUCCESS
    assert {p.name for p in run_with_base_dir.iterdir()} == {
        "report.json",
        "report.md",
        "comparison.json",
        "comparison.md",
        "run_manifest.json",
    }

    # Re-run into same dir WITHOUT --baseline under --force -> removes stale comparison.* files!
    code3, _, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--force",
            "--output-dir",
            str(run_with_base_dir),
        ]
    )
    assert code3 == CliExitCode.SUCCESS
    assert {p.name for p in run_with_base_dir.iterdir()} == {
        "report.json",
        "report.md",
        "run_manifest.json",
    }

    # compare --output-dir -> exactly comparison.json, comparison.md, run_manifest.json
    cmp_dir = tmp_path / "bundle_compare"
    code_cmp, _, _ = _run_cli_in_process(
        [
            "compare",
            "--baseline",
            str(run_no_base_dir / "report.json"),
            "--current",
            str(run_with_base_dir / "report.json"),
            "--output-dir",
            str(cmp_dir),
        ]
    )
    assert code_cmp == CliExitCode.SUCCESS
    assert {p.name for p in cmp_dir.iterdir()} == {
        "comparison.json",
        "comparison.md",
        "run_manifest.json",
    }


def test_manifest_written_last_and_staged_cleanup_on_interrupt(tmp_path: Path) -> None:
    """_write_artifact_bundle commits siblings before run_manifest.json and sweeps .tmp_* on interrupt."""
    order: list[str] = []
    out_dir = tmp_path / "bundle_order"

    def _record_hook(name: str) -> None:
        order.append(name)

    def _mk_manifest(hashes: dict[str, str]) -> EvaluationRunManifest:
        now = datetime.now(timezone.utc)
        return EvaluationRunManifest(
            command="compare",
            has_comparison=True,
            actual_execution_started_at=now,
            actual_execution_finished_at=now,
            report_timestamp=now,
            report_timestamp_overridden=False,
            source_fingerprint=SourceFingerprint(
                source_label="memorymesh@test",
                working_tree_state=GitWorkingTreeState.DIRTY,
                has_uncommitted_changes=True,
            ),
            source_reproducibility=SourceReproducibilityState.NON_REPRODUCIBLE_DIRTY_TREE,
            is_source_revision_verified=False,
            hashed_artifacts=tuple(sorted(hashes)),
            artifact_sha256=hashes,
        )

    evaluation_cli_module._write_artifact_bundle(
        out_dir,
        payloads={"comparison.json": "{}\n", "comparison.md": "# cmp\n"},
        expected_set=("comparison.json", "comparison.md"),
        manifest_builder=_mk_manifest,
        protected_inputs=(),
        force=False,
        staging_tag="testtag1",
        replace_hook=_record_hook,
    )
    assert order == ["comparison.json", "comparison.md", "run_manifest.json"]

    # Interrupted before manifest commit leaves zero .tmp_* files
    interrupted_dir = tmp_path / "bundle_interrupted"

    def _interrupt_on_manifest(name: str) -> None:
        if name == "run_manifest.json":
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        evaluation_cli_module._write_artifact_bundle(
            interrupted_dir,
            payloads={"comparison.json": "{}\n", "comparison.md": "# cmp\n"},
            expected_set=("comparison.json", "comparison.md"),
            manifest_builder=_mk_manifest,
            protected_inputs=(),
            force=False,
            staging_tag="testtag2",
            replace_hook=_interrupt_on_manifest,
        )
    assert not any(p.name.startswith(".tmp_") for p in interrupted_dir.iterdir())
    assert not (interrupted_dir / "run_manifest.json").exists()


def test_manifest_source_reproducibility_tiers() -> None:
    """Verify CLEAN, DIRTY, and UNAVAILABLE fingerprint states map cleanly without overclaiming."""
    now = datetime.now(timezone.utc)
    for git_state, expected_tier, expected_verified in (
        (GitWorkingTreeState.CLEAN, SourceReproducibilityState.VERIFIED_CLEAN_COMMIT, True),
        (GitWorkingTreeState.DIRTY, SourceReproducibilityState.NON_REPRODUCIBLE_DIRTY_TREE, False),
        (GitWorkingTreeState.UNAVAILABLE, SourceReproducibilityState.UNVERIFIED_SOURCE_UNAVAILABLE, False),
    ):
        fp = SourceFingerprint(
            source_label="memorymesh@abc",
            git_commit="a" * 40 if git_state is not GitWorkingTreeState.UNAVAILABLE else None,
            has_uncommitted_changes=(
                False
                if git_state is GitWorkingTreeState.CLEAN
                else True
                if git_state is GitWorkingTreeState.DIRTY
                else None
            ),
            verified_commit_sha="a" * 40 if git_state is GitWorkingTreeState.CLEAN else None,
            unavailable_reason="git_unavailable" if git_state is GitWorkingTreeState.UNAVAILABLE else None,
            working_tree_state=git_state,
        )
        tier, verified = evaluation_cli_module._source_reproducibility_from_fingerprint(fp)
        assert tier is expected_tier
        assert verified is expected_verified
        manifest = EvaluationRunManifest(
            command="compare",
            has_comparison=True,
            actual_execution_started_at=now,
            actual_execution_finished_at=now,
            report_timestamp=now,
            report_timestamp_overridden=False,
            source_fingerprint=fp,
            source_reproducibility=tier,
            is_source_revision_verified=verified,
            hashed_artifacts=("comparison.json", "comparison.md"),
            artifact_sha256={"comparison.json": "0" * 64, "comparison.md": "1" * 64},
        )
        assert manifest.is_source_revision_verified is expected_verified


def test_fail_closed_input_collision_aliases_hardlink_junction_and_toctou(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Protect input files across relative aliases, hard links, junctions, symlinks, and dir swaps."""
    seed_dir = tmp_path / "inputs"
    seed_dir.mkdir()
    report_path, _ = _build_single_case_report(tmp_path)
    protected_report = seed_dir / "report.json"
    shutil.copy2(report_path, protected_report)
    original_bytes = protected_report.read_bytes()

    # 1. Direct collision with --force MUST refuse (exit 4) and leave input intact
    code_direct, _, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--baseline",
            str(protected_report),
            "--output-dir",
            str(seed_dir),
            "--force",
        ]
    )
    assert code_direct == CliExitCode.INPUT_OR_IO_ERROR
    assert protected_report.read_bytes() == original_bytes

    # 2. Relative / parent-traversal alias collision -> exit 4
    alias_dir = seed_dir / ".." / "inputs"
    code_alias, _, _ = _run_cli_in_process(
        [
            "compare",
            "--baseline",
            str(protected_report),
            "--current",
            str(protected_report),
            "--output-dir",
            str(seed_dir),
            "--force",
        ]
    )
    assert code_alias == CliExitCode.INPUT_OR_IO_ERROR
    comp_dir = tmp_path / "cmp_alias"
    comp_dir.mkdir()
    linked_cmp = comp_dir / "comparison.json"
    shutil.copy2(report_path, linked_cmp)
    rel_out = tmp_path / "inputs" / ".." / "cmp_alias"
    # Even when protected input is passed via another name, direct overlap in --output-dir is refused
    code_rel, _, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--baseline",
            str(alias_dir / "report.json"),
            "--output-dir",
            str(seed_dir),
            "--force",
        ]
    )
    assert code_rel == CliExitCode.INPUT_OR_IO_ERROR

    # 3. Hard-link collision (simulated via os.samefile when samefile detects shared inode)
    out_hl = tmp_path / "out_hl"
    out_hl.mkdir()
    other_hl = tmp_path / "base_hl.json"
    other_hl.write_bytes(original_bytes)
    (out_hl / "report.json").write_bytes(original_bytes)
    real_samefile = os.path.samefile

    def _samefile_hardlink(a: Any, b: Any) -> bool:
        sa, sb = {os.path.normcase(str(a)), os.path.normcase(str(b))}
        if str(other_hl).lower() in {sa.lower(), sb.lower()} and "report.json" in (sa + sb).lower():
            return True
        return real_samefile(a, b)

    monkeypatch.setattr(os.path, "samefile", _samefile_hardlink)
    code_hl, _, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--baseline",
            str(other_hl),
            "--output-dir",
            str(out_hl),
            "--force",
        ]
    )
    monkeypatch.undo()
    assert code_hl == CliExitCode.INPUT_OR_IO_ERROR
    assert other_hl.read_bytes() == original_bytes

    # 4. Junction check happens only when host grants Windows junction permission
    # (covered in test_windows_junction_collision_when_supported)

    # 5. Missing output dir must NOT be created if preflight fails (e.g. parent is a file or collision)
    nonexistent_under_file = protected_report / "child_out"
    code_no_mkdir, _, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--output-dir",
            str(nonexistent_under_file),
        ]
    )
    assert code_no_mkdir == CliExitCode.INPUT_OR_IO_ERROR

    # 6. Fail-closed path-resolution error -> exit 4 (directory must not be created)
    uncreated = tmp_path / "never_created"

    def _boom_resolve(self: Path, strict: bool = False) -> Path:
        raise OSError("Simulated resolve failure")

    monkeypatch.setattr(Path, "resolve", _boom_resolve)
    code_res_err, _, _ = _run_cli_in_process(
        ["run", "--case", "curr_01_single_employer", "--output-dir", str(uncreated)]
    )
    assert code_res_err == CliExitCode.INPUT_OR_IO_ERROR
    assert not uncreated.exists()
    monkeypatch.undo()

    # 7. Output directory identity change during commit (TOCTOU) -> exit 4
    swap_dir = tmp_path / "swap_out"
    alt_dir = tmp_path / "alt_out"
    alt_dir.mkdir()
    swap_dir.mkdir()

    def _swap_hook(name: str) -> None:
        if name == "comparison.md":
            # Swap directory underneath output_dir so inode/identity changes before commit
            tmp_hold = tmp_path / "hold_out"
            swap_dir.rename(tmp_hold)
            alt_dir.rename(swap_dir)

    with pytest.raises(evaluation_cli_module._CliInputOrIoError):
        now = datetime.now(timezone.utc)
        evaluation_cli_module._write_artifact_bundle(
            swap_dir,
            payloads={"comparison.json": "{}\n", "comparison.md": "# cmp\n"},
            expected_set=("comparison.json", "comparison.md"),
            manifest_builder=lambda h: EvaluationRunManifest(
                command="compare",
                has_comparison=True,
                actual_execution_started_at=now,
                actual_execution_finished_at=now,
                report_timestamp=now,
                report_timestamp_overridden=False,
                source_fingerprint=SourceFingerprint(
                    source_label="memorymesh@test",
                    working_tree_state=GitWorkingTreeState.UNAVAILABLE,
                    unavailable_reason="git_unavailable",
                ),
                source_reproducibility=SourceReproducibilityState.UNVERIFIED_SOURCE_UNAVAILABLE,
                is_source_revision_verified=False,
                hashed_artifacts=tuple(sorted(h)),
                artifact_sha256=h,
            ),
            protected_inputs=(),
            force=True,
            staging_tag="toctou",
            replace_hook=_swap_hook,
        )


def test_symlink_collision_when_supported(tmp_path: Path) -> None:
    """If the host OS permits symlinks, symlinked output targets colliding with inputs are rejected."""
    target_dir = tmp_path / "real_in"
    target_dir.mkdir()
    seed_report, _ = _build_single_case_report(tmp_path)
    protected = target_dir / "report.json"
    shutil.copy2(seed_report, protected)
    sym_dir = tmp_path / "sym_out"
    try:
        sym_dir.symlink_to(target_dir, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows account lacks symlink creation privilege without Developer Mode.")
        raise

    code, _, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--baseline",
            str(protected),
            "--output-dir",
            str(sym_dir),
            "--force",
        ]
    )
    assert code == CliExitCode.INPUT_OR_IO_ERROR


def test_real_os_hardlink_collision_when_supported(tmp_path: Path) -> None:
    """If the host OS permits os.link, real hard-linked alias collisions are rejected."""
    seed_report, _ = _build_single_case_report(tmp_path)
    other_hl = tmp_path / "real_hl.json"
    other_hl.write_bytes(seed_report.read_bytes())
    out_hl = tmp_path / "real_out_hl"
    out_hl.mkdir()
    try:
        os.link(other_hl, out_hl / "report.json")
    except OSError as exc:
        if getattr(exc, "winerror", None) in {5, 1314} or isinstance(exc, PermissionError):
            pytest.skip("Host sandbox denies NTFS hard-link creation.")
        raise

    code, _, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--baseline",
            str(other_hl),
            "--output-dir",
            str(out_hl),
            "--force",
        ]
    )
    assert code == CliExitCode.INPUT_OR_IO_ERROR


def test_windows_junction_collision_when_supported(tmp_path: Path) -> None:
    """If the host OS permits NTFS directory junctions, junction alias collisions are rejected."""
    if os.name != "nt":
        pytest.skip("Windows-only NTFS junction test.")
    import _winapi  # type: ignore[import-not-found]

    real_dir = tmp_path / "junction_target"
    real_dir.mkdir()
    seed_report, _ = _build_single_case_report(tmp_path)
    protected = real_dir / "report.json"
    shutil.copy2(seed_report, protected)
    junction_dir = tmp_path / "junction_out"
    try:
        _winapi.CreateJunction(str(real_dir), str(junction_dir))
    except OSError as exc:
        if getattr(exc, "winerror", None) in {5, 1314} or isinstance(exc, PermissionError):
            pytest.skip("Host sandbox denies NTFS junction creation.")
        raise

    code, _, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--baseline",
            str(protected),
            "--output-dir",
            str(junction_dir),
            "--force",
        ]
    )
    assert code == CliExitCode.INPUT_OR_IO_ERROR


def test_artifacts_and_output_contain_no_secrets_paths_prose_or_tracebacks(tmp_path: Path) -> None:
    """Artifacts and CLI stdout/stderr leak zero secrets, local paths, raw memory text, or tracebacks."""
    out_dir = tmp_path / "sanitized_bundle"
    base_path, _ = _build_single_case_report(tmp_path, case_id="curr_01_single_employer")
    code, out_stdout, out_stderr = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--baseline",
            str(base_path),
            "--output-dir",
            str(out_dir),
            "--format",
            "markdown",
        ]
    )
    assert code == CliExitCode.SUCCESS

    suite = build_stage7_core_suite()
    curr_case = next(c for c in suite.cases if c.case_id == "curr_01_single_employer")
    corpus = [out_stdout, out_stderr] + [
        p.read_text(encoding="utf-8") for p in out_dir.iterdir()
    ]
    joined = "\n".join(corpus)
    assert "AIza" not in joined
    assert "Traceback (most recent call last)" not in joined
    assert str(tmp_path) not in joined
    assert str(_REPO_ROOT) not in joined
    for mem in curr_case.fixture.memories:
        assert mem.memory.original_text not in joined


def test_empty_output_dir_leaves_cwd_clean_and_preserves_valid_relative_and_abs_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty/whitespace --output-dir exits 2 before creating CWD files; valid paths work."""
    cwd_dir = tmp_path / "isolated_cwd"
    cwd_dir.mkdir()
    base_path, _ = _build_single_case_report(tmp_path, case_id="curr_01_single_employer", label="cwd_b")
    curr_path, _ = _build_single_case_report(tmp_path, case_id="curr_01_single_employer", label="cwd_c")
    monkeypatch.chdir(cwd_dir)

    for argv in (
        ["run", "--case", "curr_01_single_employer", "--output-dir", ""],
        ["run", "--case", "curr_01_single_employer", "--output-dir", "   "],
        ["compare", "--baseline", str(base_path), "--current", str(curr_path), "--output-dir", ""],
        ["compare", "--baseline", str(base_path), "--current", str(curr_path), "--output-dir", "   "],
    ):
        code, _, _ = _run_cli_in_process(argv)
        assert code == CliExitCode.INVALID_ARGUMENTS
        assert list(cwd_dir.iterdir()) == []

    # Valid relative path and absolute path continue to work normally
    code_rel, _, _ = _run_cli_in_process(
        ["run", "--case", "curr_01_single_employer", "--output-dir", "rel_out"]
    )
    assert code_rel == CliExitCode.SUCCESS
    assert (cwd_dir / "rel_out" / "run_manifest.json").exists()

    abs_out = tmp_path / "abs_out"
    code_abs, _, _ = _run_cli_in_process(
        ["compare", "--baseline", str(base_path), "--current", str(curr_path), "--output-dir", str(abs_out)]
    )
    assert code_abs == CliExitCode.SUCCESS
    assert (abs_out / "run_manifest.json").exists()


def test_run_baseline_exit_codes_and_thresholds(tmp_path: Path) -> None:
    """Verify run --baseline for exit 0, exit 3 precedence over 1, and exit 1 solely via regression."""
    curr_base_path, curr_base_report = _build_single_case_report(
        tmp_path, case_id="curr_01_single_employer", label="run_base"
    )
    hist_base_path, _ = _build_single_case_report(
        tmp_path, case_id="hist_01_past_employer", label="hist_base"
    )

    # 1. Compatible passing run --baseline -> exit 0 (and valid threshold flags accepted with --baseline)
    code_pass, _, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--baseline",
            str(curr_base_path),
            "--max-regression-delta",
            "0.05",
            "--min-improvement-delta",
            "0.01",
            "--metric-threshold",
            "exact_case_outcome_match_rate=0.05",
        ]
    )
    assert code_pass == CliExitCode.SUCCESS

    # 2. Incompatible case set on passing case -> exit 3
    code_incomp_pass, _, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--baseline",
            str(hist_base_path),
        ]
    )
    assert code_incomp_pass == CliExitCode.INCOMPATIBLE_BASELINE

    # 3. Incompatible case set + clean execution + mismatched case (adv_02) -> exit 3 (3 > 1)
    code_incomp_prec, _, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "adv_02_cross_subquery_and_prose",
            "--baseline",
            str(hist_base_path),
        ]
    )
    assert code_incomp_prec == CliExitCode.INCOMPATIBLE_BASELINE

    # 4. Exit 1 caused solely by baseline comparison while live case matches 1/1
    def _with_metric_regression_only(res: BenchmarkRunResult) -> BenchmarkRunResult:
        # Keep exact_case_match=True (1/1 exact match) while degrading citation_precision in suite_metrics
        updated_suite_tuple = tuple(
            (
                m.model_copy(update={"numerator": 1, "denominator": 2, "value": 0.5})
                if m.name == "citation_precision"
                else m
            )
            for m in res.suite_metrics.metrics
        )
        updated_cats = tuple(
            c.model_copy(
                update={
                    "metrics": tuple(
                        (
                            m.model_copy(update={"numerator": 1, "denominator": 2, "value": 0.5})
                            if m.name == "citation_precision"
                            else m
                        )
                        for m in c.metrics
                    )
                }
            )
            for c in res.suite_metrics.by_category
        )
        degraded_metrics = res.suite_metrics.model_copy(
            update={"metrics": updated_suite_tuple, "by_category": updated_cats}
        )
        return res.model_copy(update={"suite_metrics": degraded_metrics})

    code_reg_only, out_reg_json, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--baseline",
            str(curr_base_path),
            "--format",
            "json",
        ],
        runner_override=_FakeRunner(_with_metric_regression_only),
    )
    assert code_reg_only == CliExitCode.REGRESSION_OR_QUALITY_FAILURE
    payload = json.loads(out_reg_json)
    assert payload["exact_match_passed_count"] == payload["exact_match_total_count"] == 1
    assert payload["comparison"]["overall_passed"] is False

    # Passing threshold override matching the 0.5 regression recovers exit 0
    code_reg_relaxed, _, _ = _run_cli_in_process(
        [
            "run",
            "--case",
            "curr_01_single_employer",
            "--baseline",
            str(curr_base_path),
            "--metric-threshold",
            "citation_precision=0.5",
        ],
        runner_override=_FakeRunner(_with_metric_regression_only),
    )
    assert code_reg_relaxed == CliExitCode.SUCCESS
    _ = curr_base_report


def test_custom_json_suites_across_run_validate_and_list_cases(tmp_path: Path) -> None:
    """run, validate, and list-cases support valid custom JSON suites and reject invalid ones."""
    builtin = build_stage7_core_suite()
    subset = validate_benchmark_suite(
        BenchmarkSuite(
            dataset_id="custom-stage7-subset",
            dataset_version="1.2.3",
            schema_version=builtin.schema_version,
            description="Two-case custom test suite.",
            default_as_of=builtin.default_as_of,
            cases=tuple(
                c
                for c in builtin.cases
                if c.case_id in {"curr_01_single_employer", "hist_01_past_employer"}
            ),
        ),
        require_all_categories=False,
    )
    custom_path = tmp_path / "custom_suite.json"
    custom_path.write_text(export_benchmark_suite_json(subset), encoding="utf-8")

    code_list, out_list, _ = _run_cli_in_process(
        ["list-cases", "--suite", str(custom_path), "--format", "json"]
    )
    assert code_list == CliExitCode.SUCCESS
    listed = json.loads(out_list)
    assert [c["case_id"] for c in listed] == ["curr_01_single_employer", "hist_01_past_employer"]

    code_val, out_val, _ = _run_cli_in_process(
        ["validate", "--suite", str(custom_path), "--format", "json"]
    )
    assert code_val == CliExitCode.SUCCESS
    val_obj = json.loads(out_val)
    assert val_obj["dataset_id"] == "custom-stage7-subset"
    assert val_obj["case_count"] == 2

    out_custom_run = tmp_path / "custom_run_out"
    code_run, out_run_json, _ = _run_cli_in_process(
        ["run", "--suite", str(custom_path), "--output-dir", str(out_custom_run), "--format", "json"]
    )
    assert code_run == CliExitCode.SUCCESS
    run_obj = json.loads(out_run_json)
    assert run_obj["dataset"]["dataset_id"] == "custom-stage7-subset"
    assert run_obj["exact_match_passed_count"] == 2

    bad_suite = tmp_path / "invalid_custom_suite.json"
    bad_suite.write_text('{"dataset_id": "broken"}', encoding="utf-8")
    for argv in (
        ["validate", "--suite", str(bad_suite)],
        ["list-cases", "--suite", str(bad_suite)],
        ["run", "--suite", str(bad_suite)],
    ):
        bad_code, _, _ = _run_cli_in_process(argv)
        assert bad_code == CliExitCode.INPUT_OR_IO_ERROR


def test_partial_bundle_tmp_refusal_compare_force_and_interrupted_force_invalidation(
    tmp_path: Path,
) -> None:
    """Partial/.tmp_ bundles refuse without --force; compare --force cleans stale run files; interrupted --force invalidates old manifest."""
    base_path, _ = _build_single_case_report(tmp_path, case_id="curr_01_single_employer", label="art_b")
    curr_path, _ = _build_single_case_report(tmp_path, case_id="curr_01_single_employer", label="art_c")

    # 1. Partial bundle (report.json only, no manifest) refused without --force
    partial_dir = tmp_path / "partial_bundle"
    partial_dir.mkdir()
    (partial_dir / "report.json").write_text("{}\n", encoding="utf-8")
    code_partial, _, _ = _run_cli_in_process(
        ["compare", "--baseline", str(base_path), "--current", str(curr_path), "--output-dir", str(partial_dir)]
    )
    assert code_partial == CliExitCode.INPUT_OR_IO_ERROR

    # 2. Lingering .tmp_* file refused without --force
    tmp_leftover_dir = tmp_path / "tmp_leftover"
    tmp_leftover_dir.mkdir()
    (tmp_leftover_dir / ".tmp_report.json.9999").write_text("{}\n", encoding="utf-8")
    code_tmp, _, _ = _run_cli_in_process(
        ["run", "--case", "curr_01_single_employer", "--output-dir", str(tmp_leftover_dir)]
    )
    assert code_tmp == CliExitCode.INPUT_OR_IO_ERROR

    # 3. compare --force removes stale report.json and report.md from prior run
    force_cmp_dir = tmp_path / "run_then_compare"
    code_seed, _, _ = _run_cli_in_process(
        ["run", "--case", "curr_01_single_employer", "--output-dir", str(force_cmp_dir)]
    )
    assert code_seed == CliExitCode.SUCCESS
    assert (force_cmp_dir / "report.json").exists() and (force_cmp_dir / "report.md").exists()

    code_force_cmp, _, _ = _run_cli_in_process(
        [
            "compare",
            "--baseline",
            str(base_path),
            "--current",
            str(curr_path),
            "--force",
            "--output-dir",
            str(force_cmp_dir),
        ]
    )
    assert code_force_cmp == CliExitCode.SUCCESS
    assert {p.name for p in force_cmp_dir.iterdir()} == {
        "comparison.json",
        "comparison.md",
        "run_manifest.json",
    }

    # 4. Deterministic interrupted forced overwrite invalidates old manifest before sibling replace
    overwrite_dir = tmp_path / "interrupted_force_dir"

    def _mk_manifest(hashes: dict[str, str], ts: datetime) -> EvaluationRunManifest:
        return EvaluationRunManifest(
            command="compare",
            has_comparison=True,
            actual_execution_started_at=ts,
            actual_execution_finished_at=ts,
            report_timestamp=ts,
            report_timestamp_overridden=False,
            source_fingerprint=SourceFingerprint(
                source_label="memorymesh@test",
                working_tree_state=GitWorkingTreeState.DIRTY,
                has_uncommitted_changes=True,
            ),
            source_reproducibility=SourceReproducibilityState.NON_REPRODUCIBLE_DIRTY_TREE,
            is_source_revision_verified=False,
            hashed_artifacts=tuple(sorted(hashes)),
            artifact_sha256=hashes,
        )

    old_ts = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    old_manifest = evaluation_cli_module._write_artifact_bundle(
        overwrite_dir,
        payloads={"comparison.json": '{"version": 1}\n', "comparison.md": "# v1\n"},
        expected_set=("comparison.json", "comparison.md"),
        manifest_builder=lambda h: _mk_manifest(h, old_ts),
        protected_inputs=(),
        force=False,
        staging_tag="seed_old",
    )
    assert (overwrite_dir / "run_manifest.json").exists()
    assert old_manifest.bundle_status == "complete"

    replaced_names: list[str] = []

    def _abort_mid_force(name: str) -> None:
        if name == "comparison.md":
            # comparison.json (new payload) has already replaced the old file at this point;
            # confirm the old manifest was already invalidated before comparison.json was replaced
            assert not (overwrite_dir / "run_manifest.json").exists()
            raise KeyboardInterrupt()
        replaced_names.append(name)

    new_ts = datetime(2026, 2, 2, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(KeyboardInterrupt):
        evaluation_cli_module._write_artifact_bundle(
            overwrite_dir,
            payloads={"comparison.json": '{"version": 2}\n', "comparison.md": "# v2\n"},
            expected_set=("comparison.json", "comparison.md"),
            manifest_builder=lambda h: _mk_manifest(h, new_ts),
            protected_inputs=(),
            force=True,
            staging_tag="force_new",
            replace_hook=_abort_mid_force,
        )

    assert replaced_names == ["comparison.json"]
    assert (overwrite_dir / "comparison.json").read_text(encoding="utf-8") == '{"version": 2}\n'
    # Old manifest must be gone (no stale bundle_status='complete') and temp files cleaned up
    assert not (overwrite_dir / "run_manifest.json").exists()
    assert not any(p.name.startswith(".tmp_") for p in overwrite_dir.iterdir())
    # Directory is now detectable as incomplete and refused without --force
    code_incomplete, _, _ = _run_cli_in_process(
        ["compare", "--baseline", str(base_path), "--current", str(curr_path), "--output-dir", str(overwrite_dir)]
    )
    assert code_incomplete == CliExitCode.INPUT_OR_IO_ERROR

    # Ordinary successful forced overwrite succeeds and writes a complete updated manifest
    code_recover, _, _ = _run_cli_in_process(
        [
            "compare",
            "--baseline",
            str(base_path),
            "--current",
            str(curr_path),
            "--force",
            "--output-dir",
            str(overwrite_dir),
        ]
    )
    assert code_recover == CliExitCode.SUCCESS
    recovered_manifest = EvaluationRunManifest.model_validate(
        json.loads((overwrite_dir / "run_manifest.json").read_text(encoding="utf-8"))
    )
    assert recovered_manifest.bundle_status == "complete"
    assert (overwrite_dir / "comparison.md").read_text(encoding="utf-8") != "# v1\n"
