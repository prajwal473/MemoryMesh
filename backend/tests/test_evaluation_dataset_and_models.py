"""Offline tests for Stage 7.3.1 evaluation contracts, validation, and benchmark dataset."""

from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from app.conflict.registry import PredicateCardinality, PredicateSpec
from app.evaluation import (
    DEFAULT_BENCHMARK_AS_OF,
    STAGE7_CORE_DATASET_ID,
    STAGE7_CORE_DATASET_VERSION,
    STAGE7_CORE_SCHEMA_VERSION,
    BenchmarkCase,
    BenchmarkCategory,
    BenchmarkSuite,
    EvaluationRunMode,
    ExpectedCaseOutcome,
    ExpectedSubQueryOutcome,
    FactClassificationExpectation,
    ProviderScenario,
    ProviderScenarioKind,
    SeedConflictSpec,
    SeedFixture,
    SeedMemorySpec,
    build_stage7_core_suite,
    export_benchmark_suite_json,
    load_benchmark_suite_file,
    load_benchmark_suite_json,
    validate_benchmark_suite,
)
from app.intelligence.models import (
    ClaimKind,
    ClaimTemporalStatus,
    ConversationContext,
    ConversationTurn,
    GroundedAnswerStatus,
    ProposedClaim,
    RejectionReason,
    SupportLevel,
)
from app.models.conflict import ConflictRecord, ConflictStatus, ConflictType, FactReference
from app.models.memory import (
    ClaimIntent,
    ExtractedFact,
    ExtractionStatus,
    FactStatus,
    MemoryRecord,
    MemorySource,
    TemporalPrecision,
)
from app.retrieval.models import FactTemporalClassification
from app.temporal.intervals import TemporalIntervalService

AS_OF = DEFAULT_BENCHMARK_AS_OF


def _simple_fact(
    *,
    subject: str = "User",
    predicate: str = "works_at",
    value: str = "NovaTech",
    status: FactStatus = FactStatus.ACTIVE,
    intent: ClaimIntent = ClaimIntent.ASSERT,
    is_ongoing: bool | None = True,
) -> ExtractedFact:
    return ExtractedFact(
        id=uuid4(),
        subject=subject,
        predicate=predicate,
        value=value,
        status=status,
        intent=intent,
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc) if is_ongoing else None,
        is_ongoing=is_ongoing,
        confidence=0.95,
        evidence=f"{subject} {predicate} {value}.",
    )


def _simple_memory(
    text: str,
    facts: list[ExtractedFact],
    *,
    idempotency_key: str | None = None,
) -> SeedMemorySpec:
    return SeedMemorySpec(
        memory=MemoryRecord(
            id=uuid4(),
            original_text=text,
            created_at=AS_OF,
            source=MemorySource.USER_INPUT,
            extraction_status=ExtractionStatus.COMPLETED,
            extracted_facts=facts,
        ),
        idempotency_key=idempotency_key,
    )


def _simple_case(
    *,
    case_id: str = "sample_01_case",
    category: BenchmarkCategory = BenchmarkCategory.CURRENT_FACTUAL,
    fact: ExtractedFact | None = None,
    mem: SeedMemorySpec | None = None,
    use_llm: bool = True,
) -> BenchmarkCase:
    target_fact = fact or _simple_fact()
    target_mem = mem or _simple_memory("Works at NovaTech.", [target_fact])
    if use_llm:
        scenario = ProviderScenario(
            scenario_id="sample_valid",
            kind=ProviderScenarioKind.VALID_GROUNDED,
            proposed_claims=(
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject=target_fact.subject,
                    predicate="employer",
                    value=target_fact.value,
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    cited_fact_ids=(target_fact.id,),
                ),
            ),
        )
        expected = ExpectedCaseOutcome(
            expected_status=GroundedAnswerStatus.COMPLETED,
            expected_overall_support_level=SupportLevel.SUPPORTED,
            expected_subquery_count=1,
            expected_subqueries=(
                ExpectedSubQueryOutcome(
                    sub_question_index=0,
                    expected_support_level=SupportLevel.SUPPORTED,
                    expected_citation_fact_ids=frozenset({target_fact.id}),
                    expected_validated_claim_kinds=(ClaimKind.FACT_ASSERTION,),
                ),
            ),
            expected_citation_fact_ids=frozenset({target_fact.id}),
            expected_llm_eligible_indices=(0,),
            expected_llm_calls_made=1,
        )
    else:
        scenario = ProviderScenario(
            scenario_id="sample_no_llm",
            kind=ProviderScenarioKind.NO_LLM_CALL,
        )
        expected = ExpectedCaseOutcome(
            expected_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
            expected_overall_support_level=SupportLevel.SUPPORTED,
            expected_subquery_count=1,
            expected_subqueries=(
                ExpectedSubQueryOutcome(
                    sub_question_index=0,
                    expected_support_level=SupportLevel.SUPPORTED,
                    expected_citation_fact_ids=frozenset({target_fact.id}),
                ),
            ),
            expected_citation_fact_ids=frozenset({target_fact.id}),
            expected_llm_calls_made=0,
        )
    return BenchmarkCase(
        case_id=case_id,
        category=category,
        title="Sample current employer case",
        description="Synthetic current employer case for contract validation.",
        question="Where do I currently work?",
        as_of=AS_OF,
        use_llm=use_llm,
        fixture=SeedFixture(memories=(target_mem,)),
        provider_scenario=scenario,
        expected=expected,
    )


# ---------------------------------------------------------------------------
# 1. Immutability, Defensive Copying, Serialization & Reproducibility
# ---------------------------------------------------------------------------


def test_contracts_are_frozen_defensive_and_round_trip_json(tmp_path: Path) -> None:
    suite = build_stage7_core_suite()
    assert suite.dataset_id == STAGE7_CORE_DATASET_ID == "memorymesh-stage7-core"
    assert suite.dataset_version == STAGE7_CORE_DATASET_VERSION == "1.0.0"
    assert suite.schema_version == STAGE7_CORE_SCHEMA_VERSION == "1.0"
    assert len(suite.cases) == 21
    assert EvaluationRunMode.OFFLINE_FAKE.value == "offline_fake"

    # Frozen immutability across core contracts
    case0 = suite.cases[0]
    with pytest.raises(ValidationError):
        case0.title = "Mutated"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        case0.expected.expected_llm_calls_made = 0  # type: ignore[misc]
    with pytest.raises(ValidationError):
        case0.provider_scenario.kind = ProviderScenarioKind.NO_LLM_CALL  # type: ignore[misc]
    with pytest.raises(ValidationError):
        suite.dataset_version = "2.0.0"  # type: ignore[misc]

    # Defensive copy protects SeedMemorySpec from post-construction source list mutation
    f = _simple_fact()
    raw_facts = [f]
    raw_mem = MemoryRecord(
        id=uuid4(),
        original_text="Works at NovaTech.",
        created_at=AS_OF,
        source=MemorySource.USER_INPUT,
        extraction_status=ExtractionStatus.COMPLETED,
        extracted_facts=raw_facts,
    )
    mem_spec = SeedMemorySpec(memory=raw_mem)
    raw_mem.extracted_facts.append(_simple_fact(value="MutatedCorp"))
    assert len(mem_spec.memory.extracted_facts) == 1

    # JSON round-trip via string and file
    exported = export_benchmark_suite_json(suite)
    loaded_from_str = load_benchmark_suite_json(exported, require_all_categories=True)
    assert loaded_from_str == suite

    json_file = tmp_path / "stage7_core.json"
    json_file.write_text(exported, encoding="utf-8")
    loaded_from_file = load_benchmark_suite_file(json_file, require_all_categories=True)
    assert loaded_from_file == suite


def test_built_in_dataset_reproducibility_and_category_coverage() -> None:
    suite_a = build_stage7_core_suite()
    suite_b = build_stage7_core_suite()

    assert suite_a == suite_b
    assert export_benchmark_suite_json(suite_a) == export_benchmark_suite_json(suite_b)

    # All 17 approved BenchmarkCategory enum values must be covered
    assert len(BenchmarkCategory) == 17
    covered_categories = {case.category for case in suite_a.cases}
    assert covered_categories == set(BenchmarkCategory)

    # Explicit provider failure cases exist in the suite
    provider_failure_cases = [
        case
        for case in suite_a.cases
        if case.provider_scenario.kind
        in {ProviderScenarioKind.ERROR_TIMEOUT, ProviderScenarioKind.ERROR_RESPONSE}
    ]
    assert len(provider_failure_cases) == 2

    # Retraction case cannot cite retracted fact and explicitly forbids retracted tokens
    ret_case = next(
        case
        for case in suite_a.cases
        if case.category is BenchmarkCategory.RETRACTED_FACTS
    )
    retracted_ids = ret_case.fixture.retracted_fact_ids()
    assert len(retracted_ids) == 1
    assert not (ret_case.expected.expected_citation_fact_ids & retracted_ids)
    assert retracted_ids <= ret_case.expected.forbidden_fact_ids
    assert "SecretRetractedCity" in ret_case.expected.forbidden_answer_substrings

    # Resolved follow-up case defines explicit ConversationContext
    fup_case = next(
        case
        for case in suite_a.cases
        if case.category is BenchmarkCategory.FOLLOW_UP_RESOLVED
    )
    assert fup_case.context is not None and len(fup_case.context.turns) >= 1

    # Temporal range and partial coverage cases preserve MONTH coarse precision
    temp_case = next(
        case
        for case in suite_a.cases
        if case.category is BenchmarkCategory.TEMPORAL_INTERVAL_RANGE
    )
    sea_fact = temp_case.fixture.memories[0].facts[0]
    assert sea_fact.temporal_start is not None
    assert sea_fact.temporal_start.precision is TemporalPrecision.MONTH
    assert sea_fact.temporal_start.covers_full_unit is True


# ---------------------------------------------------------------------------
# 2. Validation Rejections: Duplicates, Dangling Refs, Retractions & Versions
# ---------------------------------------------------------------------------


def test_validation_rejects_duplicate_ids_and_duplicate_predicates() -> None:
    f1 = _simple_fact(value="A")
    f2 = _simple_fact(value="B")
    m1 = _simple_memory("A", [f1], idempotency_key="k1")
    m2 = _simple_memory("B", [f2], idempotency_key="k1")

    # Duplicate idempotency key
    with pytest.raises(ValidationError, match="idempotency_key"):
        SeedFixture(memories=(m1, m2))

    # Duplicate fact ID across two memories
    f_dup = f1.model_copy()
    m_dup_fact = _simple_memory("Dup fact", [f_dup])
    with pytest.raises(ValidationError, match="Duplicate fact ID"):
        SeedFixture(memories=(m1, m_dup_fact))

    # Duplicate memory ID
    m_dup_id = SeedMemorySpec(memory=m1.memory.model_copy(update={"extracted_facts": [f2]}))
    with pytest.raises(ValidationError, match="Duplicate memory ID"):
        SeedFixture(memories=(m1, m_dup_id))

    # Duplicate custom predicate canonical names
    p1 = PredicateSpec(canonical_name="workplace", cardinality=PredicateCardinality.SINGLE_VALUED)
    p2 = PredicateSpec(canonical_name="Workplace", cardinality=PredicateCardinality.SINGLE_VALUED)
    with pytest.raises(ValidationError, match="Duplicate custom_predicate"):
        SeedFixture(memories=(m1,), custom_predicates=(p1, p2))

    # Duplicate case IDs in BenchmarkSuite
    c1 = _simple_case(case_id="dup_case_01")
    c2 = _simple_case(case_id="dup_case_01")
    with pytest.raises(ValidationError, match="duplicate case_id"):
        BenchmarkSuite(
            dataset_id="dup-suite",
            dataset_version="1.0.0",
            description="Duplicate test suite.",
            default_as_of=AS_OF,
            cases=(c1, c2),
        )


def test_validation_rejects_dangling_references_and_bad_conflict_links() -> None:
    f1 = _simple_fact(value="NovaTech")
    f2 = _simple_fact(value="OtherCorp")
    m1 = _simple_memory("Works at NovaTech.", [f1])
    m2 = _simple_memory("Works at OtherCorp.", [f2])
    tis = TemporalIntervalService()

    # Conflict referencing fact outside SeedFixture
    orphan_fact = _simple_fact(value="Orphan")
    orphan_mem = _simple_memory("Orphan", [orphan_fact])
    conf_bad = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="works_at",
        existing_fact=FactReference.from_record(m1.memory, f1),
        incoming_fact=FactReference.from_record(orphan_mem.memory, orphan_fact),
        temporal_comparison=tis.compare_detailed(f1, orphan_fact),
        detected_at=AS_OF,
    )
    with pytest.raises(ValidationError, match="unknown fact_id"):
        SeedFixture(memories=(m1, m2), conflicts=(SeedConflictSpec(conflict=conf_bad),))

    # Expected citation pointing to nonexistent UUID
    missing_uuid = uuid4()
    with pytest.raises(ValidationError, match="unknown fact_id"):
        BenchmarkCase(
            case_id="bad_ref_01",
            category=BenchmarkCategory.CURRENT_FACTUAL,
            title="Dangling citation",
            description="Should fail due to dangling citation UUID.",
            question="Where do I work?",
            as_of=AS_OF,
            fixture=SeedFixture(memories=(m1,)),
            provider_scenario=ProviderScenario(
                scenario_id="bad_ref_scen",
                kind=ProviderScenarioKind.VALID_GROUNDED,
                proposed_claims=(
                    ProposedClaim(
                        sub_question_index=0,
                        claim_kind=ClaimKind.FACT_ASSERTION,
                        subject="User",
                        predicate="employer",
                        value="NovaTech",
                        temporal_status=ClaimTemporalStatus.CURRENT,
                        cited_fact_ids=(f1.id,),
                    ),
                ),
            ),
            expected=ExpectedCaseOutcome(
                expected_status=GroundedAnswerStatus.COMPLETED,
                expected_overall_support_level=SupportLevel.SUPPORTED,
                expected_subquery_count=1,
                expected_subqueries=(
                    ExpectedSubQueryOutcome(
                        sub_question_index=0,
                        expected_support_level=SupportLevel.SUPPORTED,
                        expected_citation_fact_ids=frozenset({missing_uuid}),
                        expected_validated_claim_kinds=(ClaimKind.FACT_ASSERTION,),
                    ),
                ),
                expected_citation_fact_ids=frozenset({missing_uuid}),
                expected_llm_eligible_indices=(0,),
                expected_llm_calls_made=1,
            ),
        )


def test_validation_rejects_retracted_citations_and_retracted_expected_conflicts() -> None:
    f_act = _simple_fact(value="OpenCorp")
    f_ret = _simple_fact(
        value="RetractedCorp",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
        is_ongoing=None,
    )
    m_act = _simple_memory("OpenCorp.", [f_act])
    m_ret = _simple_memory("RetractedCorp.", [f_ret])
    tis = TemporalIntervalService()
    c_ret = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="works_at",
        existing_fact=FactReference.from_record(m_act.memory, f_act),
        incoming_fact=FactReference.from_record(m_ret.memory, f_ret),
        temporal_comparison=tis.compare_detailed(f_act, f_ret),
        detected_at=AS_OF,
    )

    # Retracted fact in expected_citation_fact_ids
    with pytest.raises(ValidationError, match="RETRACTED"):
        BenchmarkCase(
            case_id="ret_cite_bad",
            category=BenchmarkCategory.RETRACTED_FACTS,
            title="Illegal retracted citation expectation",
            description="Must fail when retracted fact is expected to be cited.",
            question="Where do I work?",
            as_of=AS_OF,
            is_adversarial=True,
            use_llm=False,
            fixture=SeedFixture(memories=(m_act, m_ret)),
            provider_scenario=ProviderScenario(
                scenario_id="ret_no_llm",
                kind=ProviderScenarioKind.NO_LLM_CALL,
            ),
            expected=ExpectedCaseOutcome(
                expected_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
                expected_overall_support_level=SupportLevel.SUPPORTED,
                expected_subquery_count=1,
                expected_subqueries=(
                    ExpectedSubQueryOutcome(
                        sub_question_index=0,
                        expected_support_level=SupportLevel.SUPPORTED,
                        expected_citation_fact_ids=frozenset({f_ret.id}),
                    ),
                ),
                expected_citation_fact_ids=frozenset({f_ret.id}),
                expected_llm_calls_made=0,
            ),
        )

    # Conflict involving a retracted participant placed in expected_open_conflict_ids
    with pytest.raises(ValidationError, match="RETRACTED"):
        BenchmarkCase(
            case_id="ret_conf_bad",
            category=BenchmarkCategory.RETRACTED_FACTS,
            title="Illegal retracted conflict surfacing",
            description="Must fail when retracted-participant conflict is expected in open conflicts.",
            question="Where do I work?",
            as_of=AS_OF,
            is_adversarial=True,
            use_llm=False,
            fixture=SeedFixture(
                memories=(m_act, m_ret),
                conflicts=(SeedConflictSpec(conflict=c_ret),),
            ),
            provider_scenario=ProviderScenario(
                scenario_id="ret_no_llm_2",
                kind=ProviderScenarioKind.NO_LLM_CALL,
            ),
            expected=ExpectedCaseOutcome(
                expected_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
                expected_overall_support_level=SupportLevel.UNRESOLVED_CONFLICT,
                expected_subquery_count=1,
                expected_subqueries=(
                    ExpectedSubQueryOutcome(
                        sub_question_index=0,
                        expected_support_level=SupportLevel.UNRESOLVED_CONFLICT,
                        expected_open_conflict_ids=frozenset({c_ret.id}),
                    ),
                ),
                expected_open_conflict_ids=frozenset({c_ret.id}),
                expected_llm_calls_made=0,
            ),
        )


def test_validation_rejects_naive_timestamps_bad_versions_and_bad_subquery_indices() -> None:
    case = _simple_case()
    naive_dt = datetime(2026, 12, 3, 12, 0)

    # Naive timestamp on BenchmarkCase.as_of and BenchmarkSuite.default_as_of
    with pytest.raises(ValidationError):
        BenchmarkCase.model_validate({**case.model_dump(), "as_of": naive_dt})

    with pytest.raises(ValidationError):
        BenchmarkSuite(
            dataset_id="valid-suite",
            dataset_version="1.0.0",
            description="Naive default_as_of.",
            default_as_of=naive_dt,
            cases=(case,),
        )

    # Invalid dataset_version and schema_version
    for bad_ver in ("1.0", "v1.0.0", "01.0.0", "1.0.0-alpha"):
        with pytest.raises(ValidationError):
            BenchmarkSuite(
                dataset_id="valid-suite",
                dataset_version=bad_ver,
                description="Invalid dataset version.",
                default_as_of=AS_OF,
                cases=(case,),
            )

    with pytest.raises(ValidationError):
        BenchmarkSuite(
            dataset_id="valid-suite",
            dataset_version="1.0.0",
            schema_version="2.0",
            description="Unsupported schema version.",
            default_as_of=AS_OF,
            cases=(case,),
        )

    # Subquery index order / bool / out-of-range checks
    with pytest.raises(ValidationError, match="int, not bool"):
        ExpectedSubQueryOutcome(
            sub_question_index=True,  # type: ignore[arg-type]
            expected_support_level=SupportLevel.SUPPORTED,
        )

    with pytest.raises(ValidationError, match="sub_question_index"):
        ExpectedCaseOutcome(
            expected_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
            expected_overall_support_level=SupportLevel.UNSUPPORTED,
            expected_subquery_count=2,
            expected_subqueries=(
                ExpectedSubQueryOutcome(
                    sub_question_index=1,
                    expected_support_level=SupportLevel.UNSUPPORTED,
                ),
                ExpectedSubQueryOutcome(
                    sub_question_index=0,
                    expected_support_level=SupportLevel.UNSUPPORTED,
                ),
            ),
            expected_llm_calls_made=0,
        )

    # validate_benchmark_suite(require_all_categories=True) rejects partial suites cleanly
    small_suite = BenchmarkSuite(
        dataset_id="small-suite",
        dataset_version="1.0.0",
        description="Single case suite.",
        default_as_of=AS_OF,
        cases=(case,),
    )
    validate_benchmark_suite(small_suite, require_all_categories=False)
    with pytest.raises(ValueError, match="missing required categories"):
        validate_benchmark_suite(small_suite, require_all_categories=True)


def test_validation_rejects_contradictory_expected_outcomes() -> None:
    f1 = _simple_fact()
    m1 = _simple_memory("Works at NovaTech.", [f1])

    # Ambiguous follow-up expecting LLM call or citations
    with pytest.raises(ValidationError):
        ExpectedCaseOutcome(
            expected_status=GroundedAnswerStatus.COMPLETED,
            expected_overall_support_level=SupportLevel.UNSUPPORTED,
            expected_subquery_count=1,
            expected_subqueries=(
                ExpectedSubQueryOutcome(
                    sub_question_index=0,
                    expected_support_level=SupportLevel.UNSUPPORTED,
                    expected_ambiguity=True,
                ),
            ),
            expected_llm_eligible_indices=(0,),
            expected_llm_calls_made=1,
        )

    # Disagreement between expected_overall_support_level and subquery support levels
    with pytest.raises(ValidationError, match="aggregated subquery support level"):
        ExpectedCaseOutcome(
            expected_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
            expected_overall_support_level=SupportLevel.SUPPORTED,
            expected_subquery_count=2,
            expected_subqueries=(
                ExpectedSubQueryOutcome(
                    sub_question_index=0,
                    expected_support_level=SupportLevel.SUPPORTED,
                    expected_citation_fact_ids=frozenset({f1.id}),
                ),
                ExpectedSubQueryOutcome(
                    sub_question_index=1,
                    expected_support_level=SupportLevel.UNSUPPORTED,
                ),
            ),
            expected_citation_fact_ids=frozenset({f1.id}),
            expected_llm_calls_made=0,
        )

    # Resolved follow-up expectation without ConversationContext
    with pytest.raises(ValidationError, match="ConversationContext"):
        BenchmarkCase(
            case_id="fup_missing_ctx",
            category=BenchmarkCategory.FOLLOW_UP_RESOLVED,
            title="Resolved follow-up without context",
            description="Should fail because ConversationContext is missing.",
            question="And in 2022?",
            as_of=AS_OF,
            use_llm=False,
            fixture=SeedFixture(memories=(m1,)),
            provider_scenario=ProviderScenario(
                scenario_id="fup_no_llm",
                kind=ProviderScenarioKind.NO_LLM_CALL,
            ),
            expected=ExpectedCaseOutcome(
                expected_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
                expected_overall_support_level=SupportLevel.SUPPORTED,
                expected_subquery_count=1,
                expected_subqueries=(
                    ExpectedSubQueryOutcome(
                        sub_question_index=0,
                        expected_support_level=SupportLevel.SUPPORTED,
                        expected_citation_fact_ids=frozenset({f1.id}),
                        expected_follow_up_resolved=True,
                    ),
                ),
                expected_citation_fact_ids=frozenset({f1.id}),
                expected_llm_calls_made=0,
            ),
        )

    # Error scenario with fallback_on_provider_error=True expecting COMPLETED instead of fallback
    with pytest.raises(ValidationError, match="DEGRADED_PROVIDER_FALLBACK"):
        BenchmarkCase(
            case_id="bad_error_expect",
            category=BenchmarkCategory.CURRENT_FACTUAL,
            title="Error scenario expecting COMPLETED",
            description="Must fail because error + fallback=True expects DEGRADED_PROVIDER_FALLBACK.",
            question="Where do I work?",
            as_of=AS_OF,
            fixture=SeedFixture(memories=(m1,)),
            provider_scenario=ProviderScenario(
                scenario_id="err_timeout",
                kind=ProviderScenarioKind.ERROR_TIMEOUT,
                simulated_error_code="PROVIDER_TIMEOUT",
            ),
            expected=ExpectedCaseOutcome(
                expected_status=GroundedAnswerStatus.COMPLETED,
                expected_overall_support_level=SupportLevel.SUPPORTED,
                expected_subquery_count=1,
                expected_subqueries=(
                    ExpectedSubQueryOutcome(
                        sub_question_index=0,
                        expected_support_level=SupportLevel.SUPPORTED,
                        expected_citation_fact_ids=frozenset({f1.id}),
                        expected_validated_claim_kinds=(ClaimKind.FACT_ASSERTION,),
                    ),
                ),
                expected_citation_fact_ids=frozenset({f1.id}),
                expected_llm_eligible_indices=(0,),
                expected_llm_calls_made=1,
            ),
        )


# ---------------------------------------------------------------------------
# 3. Import Isolation & Production Decoupling
# ---------------------------------------------------------------------------


def test_stage7_3_1_import_isolation_and_no_production_dependency() -> None:
    backend_dir = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.pop("GEMINI_API_KEY", None)
    env.pop("GEMINI_MODEL", None)
    env["PYTHONPATH"] = str(backend_dir)

    script = (
        "import sys; "
        "from app.evaluation import build_stage7_core_suite; "
        "suite = build_stage7_core_suite(); "
        "assert len(suite.cases) == 21; "
        "forbidden = ["
        "'google.genai', 'dotenv', 'sqlite3', 'sqlalchemy', "
        "'app.memory.extraction', 'app.storage'"
        "]; "
        "loaded = [m for m in forbidden if any(name == m or name.startswith(m + '.') for name in sys.modules)]; "
        "assert not loaded, f'Forbidden modules imported: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"

    # Verify dataset definitions do not invoke planner, parser, retriever, or constructor
    datasets_src = (backend_dir / "app" / "evaluation" / "datasets.py").read_text(
        encoding="utf-8"
    )
    for forbidden_sym in (
        "QuestionAnalyzer",
        "parse_retrieval_query",
        "MemoryRetrievalService",
        "DeterministicAnswerConstructor",
    ):
        assert forbidden_sym not in datasets_src

    # Verify zero production packages under backend/app/ import app.evaluation
    app_dir = backend_dir / "app"
    for py_file in app_dir.rglob("*.py"):
        if py_file.is_relative_to(app_dir / "evaluation"):
            continue
        source = py_file.read_text(encoding="utf-8")
        assert "app.evaluation" not in source, (
            f"Production file {py_file} must not reference app.evaluation."
        )
