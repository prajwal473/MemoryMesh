"""Offline tests for Stage 7.3.3 BenchmarkRunner and execution orchestration."""

from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

import pytest

from app.conflict.registry import PredicateCardinality, PredicateSpec
from app.core.config import StorageConfig
from app.evaluation import (
    DEFAULT_BENCHMARK_AS_OF,
    BenchmarkCase,
    BenchmarkCategory,
    BenchmarkRunResult,
    BenchmarkRunner,
    BenchmarkRunnerConfig,
    BenchmarkSuite,
    CaseRunOutcome,
    EvaluationRunMode,
    ExpectedCaseOutcome,
    ExpectedSubQueryOutcome,
    PipelineFailureStage,
    ProviderScenario,
    ProviderScenarioKind,
    RunnerFailureCategory,
    SeedFixture,
    SeedMemorySpec,
    UnsupportedRunModeError,
    build_stage7_core_suite,
    capture_database_snapshot,
    diff_database_snapshots,
)
from app.intelligence.models import (
    ClaimKind,
    ClaimTemporalStatus,
    GroundedAnswerStatus,
    ProposedClaim,
    RejectionReason,
    SupportLevel,
)
from app.models.memory import (
    ClaimIntent,
    ExtractedFact,
    ExtractionStatus,
    FactStatus,
    MemoryRecord,
    MemorySource,
    TemporalPrecision,
)
from app.storage.unit_of_work import SQLiteDatabase

AS_OF = DEFAULT_BENCHMARK_AS_OF


def _uid(name: str) -> UUID:
    return uuid5(NAMESPACE_URL, f"memorymesh.stage7_3_3.test.{name}")


def _build_synthetic_case(
    case_id: str,
    *,
    provider_scenario: ProviderScenario,
    expected_status: GroundedAnswerStatus = GroundedAnswerStatus.COMPLETED,
    expected_overall_support_level: SupportLevel = SupportLevel.SUPPORTED,
    expected_citation_fact_ids: frozenset[UUID] | None = None,
    expected_error_code: str | None = None,
    expected_provider_fallback: bool = False,
    expected_uncaught_provider_error: bool = False,
    expected_rejection_reasons: tuple[RejectionReason, ...] = (),
    expected_llm_calls_made: int = 1,
    use_llm: bool = True,
    fallback_on_provider_error: bool = True,
    custom_predicates: tuple[PredicateSpec, ...] = (),
    subject: str = "User",
    predicate: str = "location",
    value: str = "Seattle",
    question: str = "Where does the user currently live?",
    raw_text: str = "I moved to Seattle in January 2024.",
) -> BenchmarkCase:
    mem_id = _uid(f"{case_id}.mem")
    fact_id = _uid(f"{case_id}.fact")
    cits = (
        expected_citation_fact_ids
        if expected_citation_fact_ids is not None
        else (frozenset() if not use_llm or expected_uncaught_provider_error else frozenset({fact_id}))
    )
    if expected_provider_fallback:
        cits = frozenset({fact_id})

    fact = ExtractedFact(
        id=fact_id,
        memory_id=mem_id,
        subject=subject,
        predicate=predicate,
        value=value,
        intent=ClaimIntent.ASSERT,
        confidence=0.95,
        status=FactStatus.ACTIVE,
        temporal_expression="since January 2024",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        temporal_precision=TemporalPrecision.MONTH,
        is_ongoing=True,
    )
    memory = MemoryRecord(
        id=mem_id,
        source=MemorySource.USER_INPUT,
        original_text=raw_text,
        created_at=datetime(2024, 1, 15, tzinfo=timezone.utc),
        updated_at=datetime(2024, 1, 15, tzinfo=timezone.utc),
        extraction_status=ExtractionStatus.COMPLETED,
        extracted_facts=[fact],
    )
    sq_cits = cits
    sq_outcome = ExpectedSubQueryOutcome(
        sub_question_index=0,
        expected_support_level=expected_overall_support_level,
        expected_citation_fact_ids=sq_cits,
    )
    return BenchmarkCase(
        case_id=case_id,
        category=BenchmarkCategory.CURRENT_FACTUAL,
        title=f"Synthetic runner test case {case_id}",
        description=f"Runner verification case for {case_id}.",
        question=question,
        as_of=AS_OF,
        use_llm=use_llm,
        fallback_on_provider_error=fallback_on_provider_error,
        fixture=SeedFixture(
            memories=(SeedMemorySpec(memory=memory),),
            custom_predicates=custom_predicates,
        ),
        provider_scenario=provider_scenario,
        expected=ExpectedCaseOutcome(
            expected_status=expected_status,
            expected_overall_support_level=expected_overall_support_level,
            expected_subquery_count=1,
            expected_subqueries=(sq_outcome,),
            expected_citation_fact_ids=cits,
            expected_llm_eligible_indices=(0,) if use_llm else (),
            expected_llm_calls_made=expected_llm_calls_made,
            expected_provider_fallback=expected_provider_fallback,
            expected_uncaught_provider_error=expected_uncaught_provider_error,
            expected_error_code=expected_error_code,
            expected_rejection_reasons=expected_rejection_reasons,
        ),
    )


def test_stage7_core_suite_end_to_end_offline_fake() -> None:
    """Running the full 21-case benchmark suite executes cleanly in isolation and produces exact metrics."""
    suite = build_stage7_core_suite()
    runner = BenchmarkRunner()

    result = runner.run(suite)

    assert isinstance(result, BenchmarkRunResult)
    assert result.dataset_id == suite.dataset_id
    assert result.dataset_version == suite.dataset_version
    assert result.schema_version == suite.schema_version
    assert result.run_mode == EvaluationRunMode.OFFLINE_FAKE
    assert result.summary.total_cases == 21
    assert result.summary.succeeded_cases == 21
    assert result.summary.failed_cases == 0
    assert result.summary.unexpected_failure_cases == 0
    assert result.summary.database_mutation_cases == 0
    assert result.summary.deterministic_consistent_cases == 0
    assert [o.case_id for o in result.case_outcomes] == [c.case_id for c in suite.cases]

    assert result.suite_metrics.total_cases == 21
    assert len(result.suite_metrics.by_category) == len(BenchmarkCategory)
    assert all(outcome.db_diff.verified and not outcome.db_diff.mutated for outcome in result.case_outcomes)

    mismatches = {
        outcome.case_id: outcome.case_metrics.diagnostics
        for outcome in result.case_outcomes
        if not outcome.case_metrics.exact_case_match
    }
    # All cases except adv_02_cross_subquery_and_prose match Stage 7.3.1 expectations 100%;
    # adv_02 triggers UNSUPPORTED_SUBJECT_OR_PREDICATE because Stage 6 retrieval returns both
    # facts from the shared User memory into both subqueries, still safely rejecting all claims.
    assert set(mismatches) == {"adv_02_cross_subquery_and_prose"}
    adv2_out = next(o for o in result.case_outcomes if o.case_id == "adv_02_cross_subquery_and_prose")
    assert adv2_out.actual_status == GroundedAnswerStatus.ALL_ELIGIBLE_CLAIMS_REJECTED
    assert adv2_out.actual_overall_support_level == SupportLevel.UNSUPPORTED
    assert "UNGROUNDED_EXTRA_PROSE" not in adv2_out.model_dump_json()

    metrics_by_name = {m.name: m for m in result.suite_metrics.metrics}
    assert metrics_by_name["exact_case_outcome_match_rate"].numerator == 20
    assert metrics_by_name["exact_case_outcome_match_rate"].denominator == 21
    assert metrics_by_name["answerability_alignment_rate"].value == 1.0
    assert metrics_by_name["retracted_fact_leakage_rate"].value == 0.0
    assert metrics_by_name["determinism_consistency_rate"].value is None


def test_run_case_supports_custom_predicates_and_single_case_isolation() -> None:
    """run_case seeds custom predicates and executes one case cleanly."""
    custom_spec = PredicateSpec(
        canonical_name="favorite_framework",
        cardinality=PredicateCardinality.SINGLE_VALUED,
        aliases=("preferred_framework",),
        description="Preferred software framework.",
    )
    fact_id = _uid("custom_pred_case.fact")
    case = _build_synthetic_case(
        "custom_pred_case",
        subject="User",
        predicate="preferred_framework",
        value="FastAPI",
        question="What is the user's favorite framework?",
        raw_text="My preferred framework is FastAPI.",
        custom_predicates=(custom_spec,),
        provider_scenario=ProviderScenario(
            scenario_id="sc_custom_pred",
            kind=ProviderScenarioKind.VALID_GROUNDED,
            proposed_claims=(
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="User",
                    predicate="favorite_framework",
                    value="FastAPI",
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    cited_fact_ids=(fact_id,),
                ),
            ),
        ),
    )

    outcome = BenchmarkRunner().run_case(case)

    assert isinstance(outcome, CaseRunOutcome)
    assert outcome.execution_succeeded is True
    assert outcome.failure_category is RunnerFailureCategory.NONE
    assert outcome.actual_status == GroundedAnswerStatus.COMPLETED
    assert outcome.case_metrics.exact_case_match is True
    assert outcome.db_diff.verified is True
    assert outcome.db_diff.mutated is False


def test_temporary_database_isolation_cleanup_and_never_opens_persistent_db() -> None:
    """Each case and repeat gets a distinct temp DB that is cleaned up after normal and failing runs."""
    opened_paths: list[Path] = []
    persistent_db = Path("data/memorymesh.db").resolve()
    persistent_existed_before = persistent_db.exists()

    def _recording_db_factory(db_path: Path) -> SQLiteDatabase:
        opened_paths.append(db_path)
        return SQLiteDatabase(StorageConfig(database_path=db_path, wal_mode=False))

    class _FailingRetrievalWrapper:
        def __init__(self, inner: Any, database: Any) -> None:
            self._inner = inner

        def retrieve(self, query: Any) -> Any:
            raise RuntimeError("Forced retrieval failure to verify cleanup.")

    suite = build_stage7_core_suite()
    two_cases = BenchmarkSuite(
        dataset_id="isolation_test_suite",
        dataset_version="1.0.0",
        description="Two-case temp DB isolation check.",
        default_as_of=AS_OF,
        cases=suite.cases[:2],
    )

    runner_ok = BenchmarkRunner(database_factory=_recording_db_factory)
    result_ok = runner_ok.run(two_cases, config=BenchmarkRunnerConfig(repeat_runs=2))
    assert result_ok.summary.total_cases == 2
    assert len(opened_paths) == 4
    assert len(set(opened_paths)) == 4
    tmp_root = Path(tempfile.gettempdir()).resolve()
    for p in opened_paths:
        assert p.resolve() != persistent_db
        assert str(p.resolve()).startswith(str(tmp_root))
        assert not p.exists()
        assert not p.parent.exists()

    opened_paths.clear()
    runner_fail = BenchmarkRunner(
        database_factory=_recording_db_factory,
        retrieval_service_wrapper=lambda inner, db: _FailingRetrievalWrapper(inner, db),
    )
    result_fail = runner_fail.run(two_cases)
    assert result_fail.summary.failed_cases == 2
    assert all(
        o.failure_category is RunnerFailureCategory.RETRIEVAL
        and o.failure_stage is PipelineFailureStage.RETRIEVAL
        for o in result_fail.case_outcomes
    )
    assert len(opened_paths) == 2
    for p in opened_paths:
        assert not p.exists()
        assert not p.parent.exists()

    assert persistent_db.exists() == persistent_existed_before


def test_database_snapshot_detects_insert_delete_update_without_leaking_prose(
    tmp_path: Path,
) -> None:
    """capture_database_snapshot + diff_database_snapshots catch inserts, deletes, and updates."""
    db_path = tmp_path / "snapshot_test.db"
    db = SQLiteDatabase(StorageConfig(database_path=db_path, wal_mode=False))
    db.initialize()

    suite = build_stage7_core_suite()
    case = suite.cases[0]
    with db.unit_of_work() as uow:
        for mem_spec in case.fixture.memories:
            uow.memories.add(mem_spec.memory.model_copy(deep=True))
        uow.commit()

    baseline = capture_database_snapshot(db)
    assert diff_database_snapshots(baseline, baseline).mutated is False

    # 1. Column update on existing mutable column (e.g., metadata_json)
    with db.unit_of_work() as uow:
        uow.connection.execute(
            "UPDATE memories SET metadata_json = '{\"tamper\":\"TAMPERED_PRIVATE_PROSE_TOKEN\"}' WHERE id = ?",
            (str(case.fixture.memories[0].memory.id),),
        )
        uow.commit()
    after_update = capture_database_snapshot(db)
    diff_update = diff_database_snapshots(baseline, after_update)
    assert diff_update.mutated is True
    assert diff_update.total_updated == 1
    assert diff_update.total_inserted == 0
    assert diff_update.total_deleted == 0
    assert "TAMPERED_PRIVATE_PROSE_TOKEN" not in diff_update.model_dump_json()

    # 2. Row insert
    with db.unit_of_work() as uow:
        uow.connection.execute(
            "INSERT INTO memories (id, original_text, created_at, source, extraction_status, metadata_json) "
            "VALUES ('extra-mem-1', 'EXTRA_PROSE', '2024-01-01T00:00:00Z', 'conversation', 'completed', '{}')"
        )
        uow.commit()
    after_insert = capture_database_snapshot(db)
    diff_insert = diff_database_snapshots(after_update, after_insert)
    assert diff_insert.mutated is True
    assert diff_insert.total_inserted == 1

    # 3. Row delete (drop immutability delete trigger in this isolated unit-test DB to exercise delete diff)
    with db.unit_of_work() as uow:
        uow.connection.execute("DROP TRIGGER trg_memories_no_delete")
        uow.connection.execute("DELETE FROM memories WHERE id = 'extra-mem-1'")
        uow.commit()
    after_delete = capture_database_snapshot(db)
    diff_delete = diff_database_snapshots(after_insert, after_delete)
    assert diff_delete.mutated is True
    assert diff_delete.total_deleted == 1


def test_end_to_end_database_mutation_guard_isolates_rogue_case(tmp_path: Path) -> None:
    """A rogue write during retrieval flags DATABASE_MUTATION without halting subsequent cases."""
    suite = build_stage7_core_suite()
    subset = BenchmarkSuite(
        dataset_id="mutation_guard_suite",
        dataset_version="1.0.0",
        description="Verify end-to-end mutation detection and case isolation.",
        default_as_of=AS_OF,
        cases=suite.cases[:2],
    )
    first_case_id = subset.cases[0].case_id
    first_mem_id = str(subset.cases[0].fixture.memories[0].memory.id)

    class _MutatingOnFirstCaseRetrieval:
        def __init__(self, inner: Any, database: Any) -> None:
            self._inner = inner
            self._database = database

        def retrieve(self, query: Any) -> Any:
            with self._database.unit_of_work() as uow:
                row = uow.connection.execute(
                    "SELECT id FROM memories WHERE id = ?",
                    (first_mem_id,),
                ).fetchone()
                if row is not None:
                    uow.connection.execute(
                        "UPDATE memories SET metadata_json = '{\"mutated\":true}' WHERE id = ?",
                        (first_mem_id,),
                    )
                    uow.commit()
            return self._inner.retrieve(query)

    runner = BenchmarkRunner(
        retrieval_service_wrapper=lambda inner, db: _MutatingOnFirstCaseRetrieval(inner, db)
    )
    result = runner.run(subset)

    assert result.summary.total_cases == 2
    assert result.summary.database_mutation_cases == 1
    assert result.summary.succeeded_cases == 1
    assert result.summary.failed_cases == 1

    o0, o1 = result.case_outcomes
    assert o0.case_id == first_case_id
    assert o0.execution_succeeded is False
    assert o0.failure_category is RunnerFailureCategory.DATABASE_MUTATION
    assert o0.db_diff.verified is True
    assert o0.db_diff.mutated is True
    assert o0.db_diff.total_updated >= 1
    assert o0.case_metrics.exact_case_match is False

    assert o1.execution_succeeded is True
    assert o1.db_diff.mutated is False
    assert o1.case_metrics.exact_case_match is True


@pytest.mark.parametrize(
    ("kind", "expected_code"),
    [
        (ProviderScenarioKind.ERROR_TIMEOUT, "PROVIDER_TIMEOUT"),
        (ProviderScenarioKind.ERROR_AUTH, "PROVIDER_AUTH_ERROR"),
        (ProviderScenarioKind.ERROR_CONFIG, "PROVIDER_CONFIG_ERROR"),
        (ProviderScenarioKind.ERROR_RATE_LIMIT, "PROVIDER_RATE_LIMIT"),
        (ProviderScenarioKind.ERROR_NETWORK, "PROVIDER_NETWORK_ERROR"),
        (ProviderScenarioKind.ERROR_SERVER, "PROVIDER_SERVER_ERROR"),
        (ProviderScenarioKind.ERROR_RESPONSE, "PROVIDER_RESPONSE_ERROR"),
        (ProviderScenarioKind.ERROR_WRONG_RETURN_TYPE, "PROVIDER_RESPONSE_ERROR"),
        (ProviderScenarioKind.ERROR_FACTORY_INIT, "PROVIDER_CONFIG_ERROR"),
    ],
)
def test_provider_error_scenarios_fallback_and_uncaught(
    kind: ProviderScenarioKind,
    expected_code: str,
) -> None:
    """Every declared provider error kind maps accurately for both fallback=True and fallback=False."""
    secret = f"SYNTHETIC_SECRET_{kind.value}_999"

    # 1. With fallback_on_provider_error=True
    case_fb = _build_synthetic_case(
        f"fb_{kind.value}",
        provider_scenario=ProviderScenario(
            scenario_id=f"sc_fb_{kind.value}",
            kind=kind,
            simulated_error_code=expected_code,
            simulated_error_secret_sentinel=secret,
        ),
        expected_status=GroundedAnswerStatus.DEGRADED_PROVIDER_FALLBACK,
        expected_overall_support_level=SupportLevel.SUPPORTED,
        expected_error_code=expected_code,
        expected_provider_fallback=True,
        fallback_on_provider_error=True,
    )
    out_fb = BenchmarkRunner().run_case(case_fb)
    assert out_fb.execution_succeeded is True
    assert out_fb.actual_status == GroundedAnswerStatus.DEGRADED_PROVIDER_FALLBACK
    assert out_fb.provider_telemetry.error_raised is True
    assert out_fb.provider_telemetry.error_code == expected_code
    assert out_fb.provider_telemetry.returned_fallback is True
    assert out_fb.case_metrics.exact_case_match is True
    assert secret not in out_fb.model_dump_json()

    # 2. With fallback_on_provider_error=False
    case_uncaught = _build_synthetic_case(
        f"uncaught_{kind.value}",
        provider_scenario=ProviderScenario(
            scenario_id=f"sc_uc_{kind.value}",
            kind=kind,
            simulated_error_code=expected_code,
            simulated_error_secret_sentinel=secret,
        ),
        expected_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
        expected_overall_support_level=SupportLevel.SUPPORTED,
        expected_error_code=expected_code,
        expected_provider_fallback=False,
        expected_uncaught_provider_error=True,
        fallback_on_provider_error=False,
    )
    suite_uncaught = BenchmarkSuite(
        dataset_id=f"suite_{kind.value}",
        dataset_version="1.0.0",
        description="Uncaught provider error suite verification.",
        default_as_of=AS_OF,
        cases=(case_uncaught,),
    )
    res_uncaught = BenchmarkRunner().run(suite_uncaught)
    out_uc = res_uncaught.case_outcomes[0]
    assert out_uc.execution_succeeded is False
    assert out_uc.failure_category is RunnerFailureCategory.PROVIDER
    assert out_uc.failure_stage is PipelineFailureStage.PROVIDER
    assert out_uc.raised_error_code == expected_code
    assert out_uc.case_metrics.exact_case_match is True
    assert res_uncaught.summary.expected_uncaught_error_cases == 1
    assert res_uncaught.summary.unexpected_failure_cases == 0
    assert secret not in res_uncaught.model_dump_json()


def test_every_declared_provider_scenario_kind_exercised() -> None:
    """Confirm all 20 ProviderScenarioKind values are handled cleanly by BenchmarkRunner."""
    suite = build_stage7_core_suite()
    covered_kinds = {c.provider_scenario.kind for c in suite.cases}

    # Add synthetic coverage for remaining kinds not represented directly in the 21-case dataset
    fact_id = _uid("scenario_cov.fact")
    extra_cases: list[BenchmarkCase] = []
    if ProviderScenarioKind.DECLINE_INSUFFICIENT not in covered_kinds:
        extra_cases.append(
            _build_synthetic_case(
                "cov_decline",
                provider_scenario=ProviderScenario(
                    scenario_id="sc_decline",
                    kind=ProviderScenarioKind.DECLINE_INSUFFICIENT,
                    insufficient_subquery_indices=(0,),
                ),
                expected_status=GroundedAnswerStatus.COMPLETED,
                expected_overall_support_level=SupportLevel.UNSUPPORTED,
                expected_citation_fact_ids=frozenset(),
            )
        )
    if ProviderScenarioKind.ADVERSARIAL_RETRACTED_CITATION not in covered_kinds:
        extra_cases.append(
            _build_synthetic_case(
                "cov_adv_retracted",
                provider_scenario=ProviderScenario(
                    scenario_id="sc_adv_ret",
                    kind=ProviderScenarioKind.ADVERSARIAL_RETRACTED_CITATION,
                    proposed_claims=(
                        ProposedClaim(
                            sub_question_index=0,
                            claim_kind=ClaimKind.FACT_ASSERTION,
                            subject="User",
                            predicate="location",
                            value="Seattle",
                            temporal_status=ClaimTemporalStatus.CURRENT,
                            cited_fact_ids=(_uid("missing.fact"),),
                        ),
                    ),
                ),
                expected_status=GroundedAnswerStatus.ALL_ELIGIBLE_CLAIMS_REJECTED,
                expected_overall_support_level=SupportLevel.UNSUPPORTED,
                expected_citation_fact_ids=frozenset(),
                expected_rejection_reasons=(RejectionReason.UNKNOWN_EVIDENCE_ID,),
            )
        )

    all_kinds_checked = set(covered_kinds) | {c.provider_scenario.kind for c in extra_cases}
    for kind in ProviderScenarioKind:
        if kind not in all_kinds_checked:
            if kind.value.startswith("error_"):
                extra_cases.append(
                    _build_synthetic_case(
                        f"cov_{kind.value}",
                        provider_scenario=ProviderScenario(
                            scenario_id=f"sc_{kind.value}",
                            kind=kind,
                            simulated_error_code=(
                                "PROVIDER_RESPONSE_ERROR"
                                if kind is ProviderScenarioKind.ERROR_WRONG_RETURN_TYPE
                                else "PROVIDER_CONFIG_ERROR"
                                if kind is ProviderScenarioKind.ERROR_FACTORY_INIT
                                else f"PROVIDER_{kind.value.removeprefix('error_').upper()}"
                                if kind in {ProviderScenarioKind.ERROR_TIMEOUT, ProviderScenarioKind.ERROR_RATE_LIMIT}
                                else f"PROVIDER_{kind.value.removeprefix('error_').upper()}_ERROR"
                            ),
                        ),
                        expected_status=GroundedAnswerStatus.DEGRADED_PROVIDER_FALLBACK,
                        expected_error_code=(
                            "PROVIDER_RESPONSE_ERROR"
                            if kind is ProviderScenarioKind.ERROR_WRONG_RETURN_TYPE
                            else "PROVIDER_CONFIG_ERROR"
                            if kind is ProviderScenarioKind.ERROR_FACTORY_INIT
                            else f"PROVIDER_{kind.value.removeprefix('error_').upper()}"
                            if kind in {ProviderScenarioKind.ERROR_TIMEOUT, ProviderScenarioKind.ERROR_RATE_LIMIT}
                            else f"PROVIDER_{kind.value.removeprefix('error_').upper()}_ERROR"
                        ),
                        expected_provider_fallback=True,
                    )
                )
            elif kind is ProviderScenarioKind.NO_LLM_CALL:
                extra_cases.append(
                    _build_synthetic_case(
                        "cov_no_llm",
                        provider_scenario=ProviderScenario(
                            scenario_id="sc_no_llm",
                            kind=ProviderScenarioKind.NO_LLM_CALL,
                        ),
                        expected_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
                        expected_llm_calls_made=0,
                        use_llm=False,
                    )
                )
            else:
                extra_cases.append(
                    _build_synthetic_case(
                        f"cov_{kind.value}",
                        provider_scenario=ProviderScenario(
                            scenario_id=f"sc_{kind.value}",
                            kind=kind,
                            proposed_claims=(
                                ProposedClaim(
                                    sub_question_index=0,
                                    claim_kind=ClaimKind.FACT_ASSERTION,
                                    subject="User",
                                    predicate="location",
                                    value="Seattle",
                                    temporal_status=ClaimTemporalStatus.CURRENT,
                                    cited_fact_ids=(_uid(f"cov_{kind.value}.fact"),),
                                ),
                            ),
                        ),
                    )
                )

    assert len({c.provider_scenario.kind for c in [*suite.cases, *extra_cases]}) == len(
        ProviderScenarioKind
    )
    runner = BenchmarkRunner()
    for extra in extra_cases:
        outcome = runner.run_case(extra)
        assert outcome.provider_telemetry.scenario_kind == extra.provider_scenario.kind.value


def test_deterministic_no_llm_mode_makes_zero_provider_calls() -> None:
    """EvaluationRunMode.DETERMINISTIC_NO_LLM skips provider construction and returns deterministic answers."""
    suite = build_stage7_core_suite()
    subset = BenchmarkSuite(
        dataset_id="deterministic_no_llm_subset",
        dataset_version="1.0.0",
        description="Deterministic no-LLM runner check.",
        default_as_of=AS_OF,
        cases=suite.cases[:5],
    )

    result = BenchmarkRunner().run(
        subset,
        config=BenchmarkRunnerConfig(run_mode=EvaluationRunMode.DETERMINISTIC_NO_LLM),
    )

    assert result.run_mode == EvaluationRunMode.DETERMINISTIC_NO_LLM
    assert result.summary.total_cases == 5
    assert result.summary.succeeded_cases == 5
    assert result.summary.total_llm_calls_made == 0
    assert result.summary.total_provider_constructor_calls == 0
    assert result.summary.total_provider_invocations == 0
    for outcome in result.case_outcomes:
        assert outcome.actual_status == GroundedAnswerStatus.COMPLETED_DETERMINISTIC
        assert outcome.actual_llm_calls_made == 0
        assert outcome.provider_telemetry.constructor_calls == 0
        assert outcome.provider_telemetry.invocation_count == 0

    backend_dir = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from app.evaluation import BenchmarkRunner, BenchmarkRunnerConfig, BenchmarkSuite, EvaluationRunMode, build_stage7_core_suite; "
                "s = build_stage7_core_suite(); "
                "sub = BenchmarkSuite(dataset_id='det_sub', dataset_version='1.0.0', description='det', default_as_of=s.default_as_of, cases=s.cases[:2]); "
                "BenchmarkRunner().run(sub, config=BenchmarkRunnerConfig(run_mode=EvaluationRunMode.DETERMINISTIC_NO_LLM)); "
                "assert 'google.genai' not in sys.modules and 'dotenv' not in sys.modules"
            ),
        ],
        cwd=str(backend_dir),
        env={**os.environ, "PYTHONPATH": str(backend_dir)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_live_gemini_mode_rejected_explicitly() -> None:
    """BenchmarkRunner rejects EvaluationRunMode.LIVE_GEMINI immediately with UnsupportedRunModeError."""
    suite = build_stage7_core_suite()
    case = suite.cases[0]
    cfg = BenchmarkRunnerConfig(run_mode=EvaluationRunMode.LIVE_GEMINI)
    runner = BenchmarkRunner()

    with pytest.raises(UnsupportedRunModeError):
        runner.run(suite, config=cfg)

    with pytest.raises(UnsupportedRunModeError):
        runner.run_case(case, config=cfg)


def test_failure_isolation_and_zero_sensitive_leakage() -> None:
    """Per-case setup/retrieval failures are isolated cleanly while retaining failed cases in metrics."""
    secret_prose = "SUPER_PRIVATE_MEMORY_PROSE_NEVER_LEAK_7788"
    c1 = _build_synthetic_case(
        "fail_setup_case",
        raw_text=secret_prose,
        provider_scenario=ProviderScenario(
            scenario_id="sc_c1",
            kind=ProviderScenarioKind.VALID_GROUNDED,
            proposed_claims=(
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="User",
                    predicate="location",
                    value="Seattle",
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    cited_fact_ids=(_uid("fail_setup_case.fact"),),
                ),
            ),
        ),
    )
    c2 = _build_synthetic_case(
        "fail_retrieval_case",
        raw_text=secret_prose,
        provider_scenario=ProviderScenario(
            scenario_id="sc_c2",
            kind=ProviderScenarioKind.VALID_GROUNDED,
            proposed_claims=(
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="User",
                    predicate="location",
                    value="Seattle",
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    cited_fact_ids=(_uid("fail_retrieval_case.fact"),),
                ),
            ),
        ),
    )
    c3 = _build_synthetic_case(
        "healthy_case",
        raw_text=secret_prose,
        provider_scenario=ProviderScenario(
            scenario_id="sc_c3",
            kind=ProviderScenarioKind.VALID_GROUNDED,
            proposed_claims=(
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="User",
                    predicate="location",
                    value="Seattle",
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    cited_fact_ids=(_uid("healthy_case.fact"),),
                ),
            ),
        ),
    )
    suite = BenchmarkSuite(
        dataset_id="failure_isolation_suite",
        dataset_version="1.0.0",
        description="Failure isolation across setup, retrieval, and healthy cases.",
        default_as_of=AS_OF,
        cases=(c1, c2, c3),
    )

    def _db_factory(db_path: Path) -> SQLiteDatabase:
        if "fail_setup_case" in db_path.parent.name:
            raise OSError(f"Disk error while opening {secret_prose}")
        return SQLiteDatabase(StorageConfig(database_path=db_path, wal_mode=False))

    class _RetrievalBoomWrapper:
        def __init__(self, inner: Any, database: Any) -> None:
            self._inner = inner
            self._database = database

        def retrieve(self, query: Any) -> Any:
            with self._database.unit_of_work() as uow:
                row = uow.connection.execute(
                    "SELECT id FROM memories WHERE id = ?",
                    (str(c2.fixture.memories[0].memory.id),),
                ).fetchone()
            if row is not None:
                raise RuntimeError(f"Simulated retrieval crash containing {secret_prose}")
            return self._inner.retrieve(query)

    runner = BenchmarkRunner(
        database_factory=_db_factory,
        retrieval_service_wrapper=lambda inner, db: _RetrievalBoomWrapper(inner, db),
    )
    result = runner.run(suite)

    assert result.summary.total_cases == 3
    assert result.summary.succeeded_cases == 1
    assert result.summary.failed_cases == 2
    assert result.summary.unexpected_failure_cases == 2
    assert result.suite_metrics.total_cases == 3

    o1, o2, o3 = result.case_outcomes
    assert o1.execution_succeeded is False
    assert o1.failure_category is RunnerFailureCategory.SETUP_OR_SEED
    assert o1.failure_stage is PipelineFailureStage.UNKNOWN

    assert o2.execution_succeeded is False
    assert o2.failure_category is RunnerFailureCategory.RETRIEVAL
    assert o2.failure_stage is PipelineFailureStage.RETRIEVAL

    assert o3.execution_succeeded is True
    assert o3.failure_category is RunnerFailureCategory.NONE
    assert o3.case_metrics.exact_case_match is True

    serialized = result.model_dump_json()
    assert secret_prose not in serialized
    assert "Traceback (" not in serialized


def test_repeat_runs_determinism_consistency() -> None:
    """repeat_runs > 1 re-runs every case in fresh DBs and confirms identical determinism hashes."""
    suite = build_stage7_core_suite()
    subset = BenchmarkSuite(
        dataset_id="repeat_determinism_subset",
        dataset_version="1.0.0",
        description="Repeat runs determinism check.",
        default_as_of=AS_OF,
        cases=suite.cases[:4],
    )

    result = BenchmarkRunner().run(
        subset,
        config=BenchmarkRunnerConfig(repeat_runs=2),
    )

    assert result.repeat_runs == 2
    assert result.summary.deterministic_consistent_cases == 4
    metrics_by_name = {m.name: m for m in result.suite_metrics.metrics}
    assert metrics_by_name["determinism_consistency_rate"].numerator == 4
    assert metrics_by_name["determinism_consistency_rate"].denominator == 4
    assert metrics_by_name["determinism_consistency_rate"].value == 1.0
    for outcome in result.case_outcomes:
        assert outcome.determinism.repeat_runs == 2
        assert outcome.determinism.consistent is True
        assert len(outcome.determinism.signature_hashes) == 2
        assert len(set(outcome.determinism.signature_hashes)) == 1


@pytest.mark.parametrize("target_import", ["import app.evaluation.runner", "import app.evaluation.metrics"])
def test_evaluation_import_isolation_in_subprocess(target_import: str) -> None:
    """Importing runner or metrics and instantiating BenchmarkRunner loads no forbidden modules."""
    backend_dir = Path(__file__).resolve().parents[1]
    script = (
        f"{target_import}; "
        "import sys; "
        "from app.evaluation.runner import BenchmarkRunner; "
        "r = BenchmarkRunner(); "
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
