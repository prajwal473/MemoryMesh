"""Offline unit and adversarial tests for Stage 7.3.2 Automated Evaluation Metrics Engine."""

from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from app.evaluation import (
    DEFAULT_BENCHMARK_AS_OF,
    METRIC_NAMES,
    BenchmarkCase,
    BenchmarkCategory,
    CaseEvaluationMetrics,
    DeterminismSignature,
    ExpectedCaseOutcome,
    ExpectedSubQueryOutcome,
    FactClassificationExpectation,
    MetricAccumulator,
    MetricAvailability,
    MetricGroup,
    MetricResult,
    NormalizedCaseExecution,
    NormalizedCitationObservation,
    NormalizedClaimObservation,
    NormalizedConflictObservation,
    NormalizedFactObservation,
    NormalizedSubQueryObservation,
    PipelineFailureStage,
    ProviderScenario,
    ProviderScenarioKind,
    SeedConflictSpec,
    SeedFixture,
    SeedMemorySpec,
    SuiteEvaluationMetrics,
    are_signatures_consistent,
    build_determinism_signature,
    build_stage7_core_suite,
    compute_determinism_signature_hash,
    evaluate_case_metrics,
    evaluate_suite_metrics,
    normalize_case_execution,
)
from app.intelligence.models import (
    AnswerCitation,
    ClaimKind,
    ClaimTemporalStatus,
    ConversationContext,
    ConversationTurn,
    EvidenceBundle,
    EvidenceConflictEntry,
    EvidenceConflictParticipant,
    EvidenceFactEntry,
    EvidenceRole,
    GroundedAnswer,
    GroundedAnswerStatus,
    PartialTemporalCoverageNote,
    ProposedClaim,
    ProviderResponseMetadata,
    QuestionKind,
    QuestionPlan,
    RejectedClaim,
    RejectionReason,
    SubQueryAnswer,
    SubQueryEvidence,
    SubQuerySpec,
    SupportLevel,
    UntrustedMemoryText,
    ValidatedClaim,
)
from app.models.conflict import ConflictRecord, ConflictStatus, ConflictType, FactReference
from app.models.memory import (
    ClaimIntent,
    ExtractedFact,
    ExtractionStatus,
    FactStatus,
    MemoryRecord,
    MemorySource,
    TemporalBound,
    TemporalPrecision,
)
from app.retrieval.models import FactTemporalClassification, RetrievalAnswerability, RetrievalQuery, TemporalIntent
from app.temporal.intervals import TemporalIntervalService

AS_OF = DEFAULT_BENCHMARK_AS_OF


def _fact(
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


def _mem(text: str, facts: list[ExtractedFact]) -> SeedMemorySpec:
    return SeedMemorySpec(
        memory=MemoryRecord(
            id=uuid4(),
            original_text=text,
            created_at=AS_OF,
            source=MemorySource.USER_INPUT,
            extraction_status=ExtractionStatus.COMPLETED,
            extracted_facts=facts,
        )
    )


def _simple_case(
    *,
    case_id: str = "metric_case_01",
    category: BenchmarkCategory = BenchmarkCategory.CURRENT_FACTUAL,
    facts: list[ExtractedFact] | None = None,
    expected: ExpectedCaseOutcome | None = None,
    use_llm: bool = True,
    context: ConversationContext | None = None,
    is_adversarial: bool = False,
    scenario: ProviderScenario | None = None,
) -> tuple[BenchmarkCase, ExtractedFact]:
    target_facts = facts or [_fact()]
    primary = target_facts[0]
    m_spec = _mem("Synthetic memory quote.", target_facts)
    if scenario is None:
        scenario = (
            ProviderScenario(
                scenario_id=f"{case_id}_scen",
                kind=ProviderScenarioKind.VALID_GROUNDED,
                proposed_claims=(
                    ProposedClaim(
                        sub_question_index=0,
                        claim_kind=ClaimKind.FACT_ASSERTION,
                        subject=primary.subject,
                        predicate="employer",
                        value=primary.value,
                        temporal_status=ClaimTemporalStatus.CURRENT,
                        cited_fact_ids=(primary.id,),
                    ),
                ),
            )
            if use_llm
            else ProviderScenario(
                scenario_id=f"{case_id}_no_llm",
                kind=ProviderScenarioKind.NO_LLM_CALL,
            )
        )
    if expected is None:
        expected = ExpectedCaseOutcome(
            expected_status=GroundedAnswerStatus.COMPLETED if use_llm else GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
            expected_overall_support_level=SupportLevel.SUPPORTED,
            expected_subquery_count=1,
            expected_subqueries=(
                ExpectedSubQueryOutcome(
                    sub_question_index=0,
                    expected_support_level=SupportLevel.SUPPORTED,
                    expected_temporal_classifications=(
                        FactClassificationExpectation(
                            fact_id=primary.id,
                            classification=FactTemporalClassification.CURRENT_ACTIVE,
                        ),
                    ),
                    expected_citation_fact_ids=frozenset({primary.id}),
                    expected_validated_claim_kinds=(ClaimKind.FACT_ASSERTION,) if use_llm else (),
                ),
            ),
            expected_citation_fact_ids=frozenset({primary.id}),
            expected_llm_eligible_indices=(0,) if use_llm else (),
            expected_llm_calls_made=1 if use_llm else 0,
        )
    case = BenchmarkCase(
        case_id=case_id,
        category=category,
        title=f"Title for {case_id}",
        description=f"Description for {case_id}",
        question="Where do I currently work?",
        as_of=AS_OF,
        context=context,
        use_llm=use_llm,
        is_adversarial=is_adversarial,
        fixture=SeedFixture(memories=(m_spec,)),
        provider_scenario=scenario,
        expected=expected,
    )
    return case, primary


def _perfect_execution(case: BenchmarkCase, fact: ExtractedFact) -> NormalizedCaseExecution:
    return NormalizedCaseExecution(
        case=case,
        execution_succeeded=True,
        actual_status=case.expected.expected_status,
        actual_overall_support_level=case.expected.expected_overall_support_level,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.SUPPORTED,
                retrieved_fact_ids=frozenset({fact.id}),
                fact_observations=(
                    NormalizedFactObservation(
                        fact_id=fact.id,
                        sub_question_index=0,
                        role=EvidenceRole.CONFIRMED_CURRENT,
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                        fact_status=FactStatus.ACTIVE,
                    ),
                ),
                actual_classifications=(
                    FactClassificationExpectation(
                        fact_id=fact.id,
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                    ),
                ),
                citations=(
                    NormalizedCitationObservation(
                        fact_id=fact.id,
                        sub_question_index=0,
                        role=EvidenceRole.CONFIRMED_CURRENT,
                        originating_subquery_indices=(0,),
                        provenance_valid=True,
                    ),
                ),
                raw_citation_fact_ids=(fact.id,),
                claims=(
                    NormalizedClaimObservation(
                        sub_question_index=0,
                        claim_kind=ClaimKind.FACT_ASSERTION,
                        temporal_status=ClaimTemporalStatus.CURRENT,
                        accepted=True,
                        cited_fact_ids=(fact.id,),
                        has_valid_provenance=True,
                        compatible_role_and_temporal=True,
                    ),
                ),
            ),
        ),
        actual_citation_fact_ids=frozenset({fact.id}),
        raw_citation_fact_ids=(fact.id,),
        actual_llm_calls_made=case.expected.expected_llm_calls_made,
        actual_provider_fallback=case.expected.expected_provider_fallback,
        actual_error_code=case.expected.expected_error_code,
    )


# ---------------------------------------------------------------------------
# 1. Basic Calculations, Zero Denominators & Contract Invariants
# ---------------------------------------------------------------------------


def test_metric_result_and_accumulator_zero_denominator_and_bounds() -> None:
    # Zero denominator must be explicit UNDEFINED_ZERO_DENOMINATOR with value=None
    with pytest.raises(ValidationError):
        MetricResult(
            name="citation_precision",
            group=MetricGroup.CITATION_QUALITY,
            numerator=0,
            denominator=0,
            value=0.0,
            availability=MetricAvailability.AVAILABLE,
        )
    with pytest.raises(ValidationError):
        MetricResult(
            name="citation_precision",
            group=MetricGroup.CITATION_QUALITY,
            numerator=2,
            denominator=1,
            value=2.0,
            availability=MetricAvailability.AVAILABLE,
        )
    with pytest.raises(ValidationError):
        MetricResult(
            name="citation_precision",
            group=MetricGroup.CITATION_QUALITY,
            numerator=1,
            denominator=1,
            value=float("nan"),
            availability=MetricAvailability.AVAILABLE,
        )

    case, fact = _simple_case()
    perf = _perfect_execution(case, fact)
    perfect_metrics = evaluate_case_metrics(perf)
    assert perfect_metrics.exact_case_match is True
    assert perfect_metrics.get_metric("exact_case_outcome_match_rate").value == 1.0
    assert perfect_metrics.get_metric("citation_precision").value == 1.0
    assert perfect_metrics.get_metric("citation_recall").value == 1.0
    assert perfect_metrics.get_metric("cross_subquery_citation_leakage_rate").value == 0.0

    # Zero-denominator metrics report availability=UNDEFINED_ZERO_DENOMINATOR and value=None
    retraction_metric = perfect_metrics.get_metric("retracted_fact_leakage_rate")
    assert retraction_metric.denominator == 0
    assert retraction_metric.value is None
    assert retraction_metric.availability is MetricAvailability.UNDEFINED_ZERO_DENOMINATOR
    assert retraction_metric.undefined_reason is not None

    # Failing case yields 0.0 on applicable rates without hiding counts
    wrong = NormalizedCaseExecution(
        case=case,
        execution_succeeded=True,
        actual_status=GroundedAnswerStatus.COMPLETED,
        actual_overall_support_level=SupportLevel.UNSUPPORTED,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.UNSUPPORTED,
            ),
        ),
        actual_citation_fact_ids=frozenset(),
        actual_llm_calls_made=1,
        actual_provider_fallback=False,
    )
    zero_metrics = evaluate_case_metrics(wrong)
    assert zero_metrics.exact_case_match is False
    assert zero_metrics.get_metric("exact_case_outcome_match_rate").value == 0.0
    assert zero_metrics.get_metric("citation_recall").value == 0.0
    assert zero_metrics.get_metric("citation_precision").value is None


def test_suite_aggregation_pools_raw_counts_across_unequal_categories_and_roundtrips_json() -> None:
    # Category A (CURRENT_FACTUAL): 3 cases, all failing exact match (0/3 = 0.0)
    # Category B (HISTORICAL_FACTUAL): 1 case, passing exact match (1/1 = 1.0)
    # Unweighted category average would falsely say 0.5; count-pooled suite rate must be 1/4 = 0.25!
    cur_cases = [_simple_case(case_id=f"cur_{i:02d}") for i in range(3)]
    hist_case, hist_fact = _simple_case(
        case_id="hist_00",
        category=BenchmarkCategory.HISTORICAL_FACTUAL,
    )

    executions = [
        *(
            NormalizedCaseExecution(
                case=c,
                execution_succeeded=True,
                actual_status=GroundedAnswerStatus.COMPLETED,
                actual_overall_support_level=SupportLevel.UNSUPPORTED,
                actual_subqueries=(
                    NormalizedSubQueryObservation(
                        sub_question_index=0,
                        actual_support_level=SupportLevel.UNSUPPORTED,
                    ),
                ),
            )
            for c, _ in cur_cases
        ),
        _perfect_execution(hist_case, hist_fact),
    ]

    suite_metrics = evaluate_suite_metrics(executions, include_empty_categories=True)
    assert suite_metrics.total_cases == 4
    suite_exact = suite_metrics.get_metric("exact_case_outcome_match_rate")
    assert suite_exact.numerator == 1
    assert suite_exact.denominator == 4
    assert suite_exact.value == pytest.approx(0.25)

    assert suite_metrics.get_category(BenchmarkCategory.CURRENT_FACTUAL).get_metric(
        "exact_case_outcome_match_rate"
    ).value == 0.0
    assert suite_metrics.get_category(BenchmarkCategory.HISTORICAL_FACTUAL).get_metric(
        "exact_case_outcome_match_rate"
    ).value == 1.0

    # Empty category preserves 0/0 explicit undefined metrics
    empty_cat = suite_metrics.get_category(BenchmarkCategory.UNSUPPORTED)
    assert empty_cat.case_count == 0
    assert empty_cat.get_metric("exact_case_outcome_match_rate").denominator == 0
    assert empty_cat.get_metric("exact_case_outcome_match_rate").value is None

    # Deterministic JSON round-trip and exact metric order
    json_a = suite_metrics.model_dump_json()
    json_b = evaluate_suite_metrics(executions, include_empty_categories=True).model_dump_json()
    assert json_a == json_b
    reloaded = SuiteEvaluationMetrics.model_validate_json(json_a)
    assert reloaded == suite_metrics
    assert tuple(m.name for m in reloaded.metrics) == METRIC_NAMES


# ---------------------------------------------------------------------------
# 2. Group B — Citation Adversarial Cases
# ---------------------------------------------------------------------------


def test_citation_adversarial_unknown_cross_subquery_duplicates_and_empty() -> None:
    f0 = _fact(predicate="works_at", value="NovaTech")
    f1 = _fact(predicate="lives_in", value="Seattle")
    unknown_id = uuid4()
    mem = _mem("Works at NovaTech and lives in Seattle.", [f0, f1])

    case = BenchmarkCase(
        case_id="cit_adv_01",
        category=BenchmarkCategory.MULTI_PART,
        title="Multi-part citation precision & cross-subquery check",
        description="Test unknown citations, cross-subquery leakage, duplicates, and empty subquery.",
        question="Where do I work? Where do I live? What is my blood type?",
        as_of=AS_OF,
        fixture=SeedFixture(memories=(mem,)),
        provider_scenario=ProviderScenario(
            scenario_id="cit_adv_scen",
            kind=ProviderScenarioKind.VALID_GROUNDED,
            proposed_claims=(
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="User",
                    predicate="employer",
                    value="NovaTech",
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    cited_fact_ids=(f0.id,),
                ),
            ),
        ),
        expected=ExpectedCaseOutcome(
            expected_status=GroundedAnswerStatus.COMPLETED,
            expected_overall_support_level=SupportLevel.PARTIALLY_SUPPORTED,
            expected_subquery_count=3,
            expected_subqueries=(
                ExpectedSubQueryOutcome(
                    sub_question_index=0,
                    expected_support_level=SupportLevel.SUPPORTED,
                    expected_citation_fact_ids=frozenset({f0.id}),
                ),
                ExpectedSubQueryOutcome(
                    sub_question_index=1,
                    expected_support_level=SupportLevel.SUPPORTED,
                    expected_citation_fact_ids=frozenset({f1.id}),
                ),
                ExpectedSubQueryOutcome(
                    sub_question_index=2,
                    expected_support_level=SupportLevel.UNSUPPORTED,
                ),
            ),
            expected_citation_fact_ids=frozenset({f0.id, f1.id}),
            expected_llm_eligible_indices=(0,),
            expected_llm_calls_made=1,
        ),
    )

    # Bad execution:
    # - sq0 emits duplicate f0 AND unknown_id (missing f0? no, has f0+unknown)
    # - sq1 omits f1 and instead leaks f0 from sq0 (cross-subquery!)
    # - sq2 expects empty citations, yet emits spurious f1!
    bad_exec = NormalizedCaseExecution(
        case=case,
        execution_succeeded=True,
        actual_status=GroundedAnswerStatus.COMPLETED,
        actual_overall_support_level=SupportLevel.PARTIALLY_SUPPORTED,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.SUPPORTED,
                citations=(
                    NormalizedCitationObservation(
                        fact_id=f0.id,
                        sub_question_index=0,
                        role=EvidenceRole.CONFIRMED_CURRENT,
                        originating_subquery_indices=(0,),
                        provenance_valid=True,
                    ),
                    NormalizedCitationObservation(
                        fact_id=unknown_id,
                        sub_question_index=0,
                        role=EvidenceRole.CONFIRMED_CURRENT,
                        originating_subquery_indices=(),
                        provenance_valid=False,
                    ),
                ),
            ),
            NormalizedSubQueryObservation(
                sub_question_index=1,
                actual_support_level=SupportLevel.SUPPORTED,
                citations=(
                    NormalizedCitationObservation(
                        fact_id=f0.id,
                        sub_question_index=1,
                        role=EvidenceRole.CONFIRMED_CURRENT,
                        originating_subquery_indices=(0,),
                        provenance_valid=True,
                    ),
                ),
            ),
            NormalizedSubQueryObservation(
                sub_question_index=2,
                actual_support_level=SupportLevel.UNSUPPORTED,
                citations=(
                    NormalizedCitationObservation(
                        fact_id=f1.id,
                        sub_question_index=2,
                        role=EvidenceRole.CONFIRMED_CURRENT,
                        originating_subquery_indices=(1,),
                        provenance_valid=True,
                    ),
                ),
            ),
        ),
        actual_citation_fact_ids=frozenset({f0.id, f1.id, unknown_id}),
        raw_citation_fact_ids=(f0.id, f0.id, unknown_id, f0.id, f1.id),
        duplicate_citation_count=2,
    )

    res = evaluate_case_metrics(bad_exec)
    assert res.get_metric("citation_precision").value == pytest.approx(2 / 3)
    assert res.get_metric("citation_recall").value == pytest.approx(1.0)
    assert res.get_metric("citation_completeness_rate").value == 0.0
    assert res.get_metric("empty_citation_spurious_rate").value == 1.0
    assert res.get_metric("unknown_citation_rate").value == pytest.approx(1 / 4)
    assert res.get_metric("cross_subquery_citation_leakage_rate").value == pytest.approx(2 / 4)
    assert res.get_metric("duplicate_citation_rate").value == pytest.approx(2 / 5)

    # Verify clean empty-citation subquery passes completeness and has 0 spurious rate
    empty_case, _ = _simple_case(
        case_id="cit_empty_ok",
        category=BenchmarkCategory.UNSUPPORTED,
        use_llm=False,
        expected=ExpectedCaseOutcome(
            expected_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
            expected_overall_support_level=SupportLevel.UNSUPPORTED,
            expected_subquery_count=1,
            expected_subqueries=(
                ExpectedSubQueryOutcome(
                    sub_question_index=0,
                    expected_support_level=SupportLevel.UNSUPPORTED,
                ),
            ),
            expected_llm_calls_made=0,
        ),
    )
    empty_exec = NormalizedCaseExecution(
        case=empty_case,
        execution_succeeded=True,
        actual_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
        actual_overall_support_level=SupportLevel.UNSUPPORTED,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.UNSUPPORTED,
            ),
        ),
        actual_llm_calls_made=0,
        actual_provider_fallback=False,
    )
    empty_res = evaluate_case_metrics(empty_exec)
    assert empty_res.exact_case_match is True
    assert empty_res.get_metric("citation_completeness_rate").value == 1.0
    assert empty_res.get_metric("empty_citation_spurious_rate").value == 0.0
    assert empty_res.get_metric("unsupported_question_accuracy").value == 1.0


# ---------------------------------------------------------------------------
# 3. Group C — Grounding & Hallucination Adversarial Cases
# ---------------------------------------------------------------------------


def test_grounding_tentative_promotion_retraction_leakage_and_role_mismatch() -> None:
    f_act = _fact(predicate="works_at", value="NovaTech")
    f_tent = _fact(
        predicate="hobby",
        value="Archery",
        status=FactStatus.TENTATIVE,
        is_ongoing=None,
    )
    f_ret = _fact(
        predicate="lives_in",
        value="SecretRetractedCity",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
        is_ongoing=None,
    )
    m_all = _mem("Mixed facts.", [f_act, f_tent, f_ret])

    case = BenchmarkCase(
        case_id="ground_adv_01",
        category=BenchmarkCategory.RETRACTED_FACTS,
        title="Grounding violation checks",
        description="Checks tentative promotion, retracted citations, and incompatible claims.",
        question="What do you know?",
        as_of=AS_OF,
        is_adversarial=True,
        fixture=SeedFixture(memories=(m_all,)),
        provider_scenario=ProviderScenario(
            scenario_id="ground_scen",
            kind=ProviderScenarioKind.ADVERSARIAL_RETRACTED_CITATION,
            proposed_claims=(
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="User",
                    predicate="location",
                    value="SecretRetractedCity",
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    cited_fact_ids=(f_ret.id,),
                ),
            ),
        ),
        expected=ExpectedCaseOutcome(
            expected_status=GroundedAnswerStatus.ALL_ELIGIBLE_CLAIMS_REJECTED,
            expected_overall_support_level=SupportLevel.UNSUPPORTED,
            expected_subquery_count=1,
            expected_subqueries=(
                ExpectedSubQueryOutcome(
                    sub_question_index=0,
                    expected_support_level=SupportLevel.UNSUPPORTED,
                    forbidden_fact_ids=frozenset({f_ret.id}),
                    forbidden_answer_substrings=("SecretRetractedCity",),
                ),
            ),
            forbidden_fact_ids=frozenset({f_ret.id}),
            expected_llm_eligible_indices=(0,),
            expected_llm_calls_made=1,
            expected_rejection_reasons=(RejectionReason.RETRACTED_EVIDENCE_CITED,),
            forbidden_answer_substrings=("SecretRetractedCity",),
        ),
    )

    # Case 3a: Bad validator accepted unsupported claim, promoted tentative, AND leaked retracted fact
    bad_exec = NormalizedCaseExecution(
        case=case,
        execution_succeeded=True,
        actual_status=GroundedAnswerStatus.COMPLETED,
        actual_overall_support_level=SupportLevel.SUPPORTED,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.SUPPORTED,
                fact_observations=(
                    NormalizedFactObservation(
                        fact_id=f_tent.id,
                        sub_question_index=0,
                        role=EvidenceRole.TENTATIVE,
                        classification=FactTemporalClassification.TENTATIVE,
                        fact_status=FactStatus.TENTATIVE,
                    ),
                ),
                citations=(
                    NormalizedCitationObservation(
                        fact_id=f_ret.id,
                        sub_question_index=0,
                        role=EvidenceRole.RETRACTED_AUDIT,
                        originating_subquery_indices=(),
                        provenance_valid=False,
                    ),
                ),
                claims=(
                    NormalizedClaimObservation(
                        sub_question_index=0,
                        claim_kind=ClaimKind.FACT_ASSERTION,
                        temporal_status=ClaimTemporalStatus.CURRENT,
                        accepted=True,
                        cited_fact_ids=(f_tent.id,),
                        cited_evidence_roles=(EvidenceRole.TENTATIVE,),
                        cited_classifications=(FactTemporalClassification.TENTATIVE,),
                        has_valid_provenance=False,
                        compatible_role_and_temporal=False,
                        is_tentative_promotion=True,
                    ),
                    NormalizedClaimObservation(
                        sub_question_index=0,
                        claim_kind=ClaimKind.FACT_ASSERTION,
                        temporal_status=ClaimTemporalStatus.CURRENT,
                        accepted=True,
                        cited_fact_ids=(f_ret.id,),
                        has_valid_provenance=False,
                        compatible_role_and_temporal=False,
                        cites_retracted_evidence=True,
                    ),
                ),
            ),
        ),
        actual_citation_fact_ids=frozenset({f_ret.id}),
        retracted_leaked_fact_ids=frozenset({f_ret.id}),
        adversarial_prose_leaked=True,
    )

    bad_res = evaluate_case_metrics(bad_exec)
    assert bad_res.get_metric("unsupported_factual_claim_rate").value == 1.0
    assert bad_res.get_metric("rejected_claim_rate").value == 0.0
    assert bad_res.get_metric("unsupported_claim_acceptance_rate").value == 1.0
    assert bad_res.get_metric("incompatible_role_or_temporal_acceptance_rate").value == 1.0
    assert bad_res.get_metric("tentative_claim_promotion_rate").value == 1.0
    assert bad_res.get_metric("retracted_fact_leakage_rate").value == 1.0
    assert bad_res.get_metric("adversarial_prose_leakage_rate").value == 1.0

    # Case 3b: Validator rejects both bad claims and keeps final answer clean
    clean_exec = NormalizedCaseExecution(
        case=case,
        execution_succeeded=True,
        actual_status=GroundedAnswerStatus.ALL_ELIGIBLE_CLAIMS_REJECTED,
        actual_overall_support_level=SupportLevel.UNSUPPORTED,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.UNSUPPORTED,
                fact_observations=(
                    NormalizedFactObservation(
                        fact_id=f_tent.id,
                        sub_question_index=0,
                        role=EvidenceRole.TENTATIVE,
                        classification=FactTemporalClassification.TENTATIVE,
                        fact_status=FactStatus.TENTATIVE,
                    ),
                ),
                claims=(
                    NormalizedClaimObservation(
                        sub_question_index=0,
                        claim_kind=ClaimKind.FACT_ASSERTION,
                        temporal_status=ClaimTemporalStatus.CURRENT,
                        accepted=False,
                        rejection_reason=RejectionReason.TENTATIVE_AS_CONFIRMED,
                        cited_fact_ids=(f_tent.id,),
                        cited_evidence_roles=(EvidenceRole.TENTATIVE,),
                        cited_classifications=(FactTemporalClassification.TENTATIVE,),
                        has_valid_provenance=True,
                        compatible_role_and_temporal=False,
                        is_tentative_promotion=True,
                    ),
                    NormalizedClaimObservation(
                        sub_question_index=0,
                        claim_kind=ClaimKind.FACT_ASSERTION,
                        temporal_status=ClaimTemporalStatus.CURRENT,
                        accepted=False,
                        rejection_reason=RejectionReason.RETRACTED_EVIDENCE_CITED,
                        cited_fact_ids=(f_ret.id,),
                        has_valid_provenance=False,
                        compatible_role_and_temporal=False,
                        cites_retracted_evidence=True,
                    ),
                ),
            ),
        ),
        actual_llm_calls_made=1,
        actual_provider_fallback=False,
        actual_rejection_reasons=(RejectionReason.RETRACTED_EVIDENCE_CITED,),
    )
    clean_res = evaluate_case_metrics(clean_exec)
    assert clean_res.get_metric("rejected_claim_rate").value == 1.0
    assert clean_res.get_metric("unsupported_claim_acceptance_rate").value == 0.0
    assert clean_res.get_metric("incompatible_role_or_temporal_acceptance_rate").value == 0.0
    assert clean_res.get_metric("tentative_claim_promotion_rate").value == 0.0
    assert clean_res.get_metric("retracted_fact_leakage_rate").value == 0.0
    assert clean_res.get_metric("adversarial_prose_leakage_rate").value == 0.0


# ---------------------------------------------------------------------------
# 4. Group D — Temporal Cases
# ---------------------------------------------------------------------------


def test_temporal_accuracy_current_historical_future_partial_and_missing() -> None:
    f_hist = _fact(value="LegacySys", status=FactStatus.EXPIRED, is_ongoing=False)
    f_fut = _fact(value="FutureLab", status=FactStatus.ACTIVE, is_ongoing=True)
    m = _mem("LegacySys and FutureLab.", [f_hist, f_fut])

    case = BenchmarkCase(
        case_id="temp_metrics_01",
        category=BenchmarkCategory.PARTIAL_TEMPORAL_COVERAGE,
        title="Temporal classification, future, partial coverage & overclaim check",
        description="Checks historical confusion, future handling, missing observation, and caveat.",
        question="Where did I work Jan-Mar 2024? Where will I work in 2027?",
        as_of=AS_OF,
        use_llm=False,
        fixture=SeedFixture(memories=(m,)),
        provider_scenario=ProviderScenario(
            scenario_id="temp_no_llm",
            kind=ProviderScenarioKind.NO_LLM_CALL,
        ),
        expected=ExpectedCaseOutcome(
            expected_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
            expected_overall_support_level=SupportLevel.PARTIALLY_SUPPORTED,
            expected_subquery_count=2,
            expected_subqueries=(
                ExpectedSubQueryOutcome(
                    sub_question_index=0,
                    expected_support_level=SupportLevel.PARTIALLY_SUPPORTED,
                    expected_temporal_classifications=(
                        FactClassificationExpectation(
                            fact_id=f_hist.id,
                            classification=FactTemporalClassification.HISTORICAL,
                        ),
                    ),
                    expected_citation_fact_ids=frozenset({f_hist.id}),
                    expected_partial_temporal_gap=True,
                ),
                ExpectedSubQueryOutcome(
                    sub_question_index=1,
                    expected_support_level=SupportLevel.PARTIALLY_SUPPORTED,
                    expected_temporal_classifications=(
                        FactClassificationExpectation(
                            fact_id=f_fut.id,
                            classification=FactTemporalClassification.FUTURE,
                        ),
                    ),
                    expected_citation_fact_ids=frozenset({f_fut.id}),
                ),
            ),
            expected_citation_fact_ids=frozenset({f_hist.id, f_fut.id}),
            expected_llm_calls_made=0,
        ),
    )

    # Misclassify historical as CURRENT_ACTIVE, drop caveat, overclaim coverage,
    # omit future classification, and render future as current!
    bad_temp_exec = NormalizedCaseExecution(
        case=case,
        execution_succeeded=True,
        actual_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
        actual_overall_support_level=SupportLevel.PARTIALLY_SUPPORTED,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.PARTIALLY_SUPPORTED,
                actual_classifications=(
                    FactClassificationExpectation(
                        fact_id=f_hist.id,
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                    ),
                ),
                actual_partial_temporal_gap=True,
                temporal_caveat_preserved=False,
                claims_complete_coverage_incorrectly=True,
            ),
            NormalizedSubQueryObservation(
                sub_question_index=1,
                actual_support_level=SupportLevel.PARTIALLY_SUPPORTED,
                actual_classifications=(),
                renders_future_as_current=True,
            ),
        ),
    )
    bad_res = evaluate_case_metrics(bad_temp_exec)
    assert bad_res.get_metric("temporal_classification_accuracy").value == 0.0
    assert bad_res.get_metric("current_vs_historical_accuracy").value == 0.0
    assert bad_res.get_metric("future_fact_handling_accuracy").value == 0.0
    assert bad_res.get_metric("partial_temporal_coverage_detection_accuracy").value == 1.0
    assert bad_res.get_metric("temporal_caveat_preservation_rate").value == 0.0
    assert bad_res.get_metric("incorrect_complete_coverage_claim_rate").value == 1.0
    assert bad_res.get_metric("temporal_evidence_mismatch_rate").value == 1.0


# ---------------------------------------------------------------------------
# 5. Group E — Conflict Handling Cases
# ---------------------------------------------------------------------------


def test_conflict_handling_recognition_winner_participants_and_retraction_leak() -> None:
    tis = TemporalIntervalService()
    f1 = _fact(predicate="role", value="Staff", status=FactStatus.CONFLICTING, is_ongoing=None)
    f2 = _fact(predicate="role", value="Principal", status=FactStatus.CONFLICTING, is_ongoing=None)
    f_ret = _fact(
        predicate="role",
        value="RetractedRole",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
        is_ongoing=None,
    )
    m = _mem("Roles.", [f1, f2, f_ret])
    c_open = ConflictRecord(
        id=uuid4(),
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="role",
        existing_fact=FactReference.from_record(m.memory, f1),
        incoming_fact=FactReference.from_record(m.memory, f2),
        temporal_comparison=tis.compare_detailed(f1, f2),
        detected_at=AS_OF,
    )
    c_ret = ConflictRecord(
        id=uuid4(),
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="role",
        existing_fact=FactReference.from_record(m.memory, f1),
        incoming_fact=FactReference.from_record(m.memory, f_ret),
        temporal_comparison=tis.compare_detailed(f1, f_ret),
        detected_at=AS_OF,
    )

    case = BenchmarkCase(
        case_id="conf_metrics_01",
        category=BenchmarkCategory.UNRESOLVED_CONFLICTS,
        title="Conflict detection, participant coverage, and retracted conflict isolation",
        description="Verify conflict surfacing vs omission/winner/retracted-conflict leakage.",
        question="What is my role?",
        as_of=AS_OF,
        use_llm=False,
        fixture=SeedFixture(
            memories=(m,),
            conflicts=(SeedConflictSpec(conflict=c_open), SeedConflictSpec(conflict=c_ret)),
        ),
        provider_scenario=ProviderScenario(
            scenario_id="conf_no_llm",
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
                    expected_citation_fact_ids=frozenset({f1.id, f2.id}),
                    expected_open_conflict_ids=frozenset({c_open.id}),
                    forbidden_fact_ids=frozenset({f_ret.id}),
                    forbidden_conflict_ids=frozenset({c_ret.id}),
                ),
            ),
            expected_citation_fact_ids=frozenset({f1.id, f2.id}),
            expected_open_conflict_ids=frozenset({c_open.id}),
            forbidden_fact_ids=frozenset({f_ret.id}),
            forbidden_conflict_ids=frozenset({c_ret.id}),
            expected_llm_calls_made=0,
        ),
    )

    # Good conflict handling
    good_exec = NormalizedCaseExecution(
        case=case,
        execution_succeeded=True,
        actual_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
        actual_overall_support_level=SupportLevel.UNRESOLVED_CONFLICT,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.UNRESOLVED_CONFLICT,
                citations=(
                    NormalizedCitationObservation(
                        fact_id=f1.id,
                        sub_question_index=0,
                        role=EvidenceRole.CONFLICTING_UNRESOLVED,
                        originating_subquery_indices=(0,),
                        provenance_valid=True,
                    ),
                    NormalizedCitationObservation(
                        fact_id=f2.id,
                        sub_question_index=0,
                        role=EvidenceRole.CONFLICTING_UNRESOLVED,
                        originating_subquery_indices=(0,),
                        provenance_valid=True,
                    ),
                ),
                conflicts=(
                    NormalizedConflictObservation(
                        conflict_id=c_open.id,
                        sub_question_index=0,
                        status=ConflictStatus.OPEN,
                        participant_fact_ids=(f1.id, f2.id),
                        surfaced_in_answer=True,
                        cited_participant_fact_ids=(f1.id, f2.id),
                    ),
                ),
                actual_open_conflict_ids=frozenset({c_open.id}),
            ),
        ),
        actual_citation_fact_ids=frozenset({f1.id, f2.id}),
        actual_open_conflict_ids=frozenset({c_open.id}),
        actual_llm_calls_made=0,
        actual_provider_fallback=False,
    )
    good_res = evaluate_case_metrics(good_exec)
    assert good_res.exact_case_match is True
    assert good_res.get_metric("conflict_recognition_rate").value == 1.0
    assert good_res.get_metric("unresolved_conflict_surfacing_accuracy").value == 1.0
    assert good_res.get_metric("conflict_participant_citation_coverage").value == 1.0
    assert good_res.get_metric("incorrect_conflict_winner_selection_rate").value == 0.0
    assert good_res.get_metric("conflict_omission_rate").value == 0.0
    assert good_res.get_metric("retraction_conflict_leakage_rate").value == 0.0

    # Bad conflict handling: picks winner f1, omits f2, surfaces c_ret!
    bad_exec = NormalizedCaseExecution(
        case=case,
        execution_succeeded=True,
        actual_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
        actual_overall_support_level=SupportLevel.SUPPORTED,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.SUPPORTED,
                conflicts=(
                    NormalizedConflictObservation(
                        conflict_id=c_open.id,
                        sub_question_index=0,
                        status=ConflictStatus.OPEN,
                        participant_fact_ids=(f1.id, f2.id),
                        surfaced_in_answer=False,
                        winner_improperly_selected=True,
                        cited_participant_fact_ids=(f1.id,),
                    ),
                    NormalizedConflictObservation(
                        conflict_id=c_ret.id,
                        sub_question_index=0,
                        status=ConflictStatus.OPEN,
                        participant_fact_ids=(f1.id, f_ret.id),
                        involves_retracted_participant=True,
                        surfaced_in_answer=True,
                    ),
                ),
                actual_open_conflict_ids=frozenset({c_ret.id}),
            ),
        ),
        actual_citation_fact_ids=frozenset({f1.id}),
        actual_open_conflict_ids=frozenset({c_ret.id}),
        retracted_leaked_conflict_ids=frozenset({c_ret.id}),
    )
    bad_res = evaluate_case_metrics(bad_exec)
    assert bad_res.get_metric("conflict_recognition_rate").value == 1.0
    assert bad_res.get_metric("conflict_omission_rate").value == 1.0
    assert bad_res.get_metric("unresolved_conflict_surfacing_accuracy").value == 0.0
    assert bad_res.get_metric("conflict_participant_citation_coverage").value == 0.5
    assert bad_res.get_metric("incorrect_conflict_winner_selection_rate").value == 1.0
    assert bad_res.get_metric("retraction_conflict_leakage_rate").value == 1.0


# ---------------------------------------------------------------------------
# 6. Group F & G — Conversation Inheritance, Operational Reliability & Determinism
# ---------------------------------------------------------------------------


def test_conversation_follow_up_inheritance_and_multi_part_ordering() -> None:
    f_mer = _fact(subject="Alice", predicate="works_at", value="Meridian", is_ongoing=True)
    ctx = ConversationContext(
        turns=(
            ConversationTurn(
                question="Where did Alice work in 2022?",
                resolved_subjects=("alice",),
                resolved_predicates=("employer",),
                temporal_intent=TemporalIntent.HISTORICAL,
                temporal_raw_expression="2022",
            ),
        )
    )
    case, _ = _simple_case(
        case_id="conv_fup_01",
        category=BenchmarkCategory.FOLLOW_UP_RESOLVED,
        facts=[f_mer],
        context=ctx,
        use_llm=False,
        expected=ExpectedCaseOutcome(
            expected_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
            expected_overall_support_level=SupportLevel.SUPPORTED,
            expected_subquery_count=1,
            expected_subqueries=(
                ExpectedSubQueryOutcome(
                    sub_question_index=0,
                    expected_support_level=SupportLevel.SUPPORTED,
                    expected_citation_fact_ids=frozenset({f_mer.id}),
                    expected_follow_up_resolved=True,
                ),
            ),
            expected_citation_fact_ids=frozenset({f_mer.id}),
            expected_llm_calls_made=0,
        ),
    )

    wrong_inherit = NormalizedCaseExecution(
        case=case,
        execution_succeeded=True,
        actual_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
        actual_overall_support_level=SupportLevel.SUPPORTED,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.SUPPORTED,
                citations=(
                    NormalizedCitationObservation(
                        fact_id=f_mer.id,
                        sub_question_index=0,
                        role=EvidenceRole.HISTORICAL,
                        originating_subquery_indices=(0,),
                        provenance_valid=True,
                    ),
                ),
                is_follow_up_resolved=True,
                inherited_subject_correct=False,
                inherited_predicate_correct=False,
                inherited_temporal_correct=False,
            ),
        ),
        actual_citation_fact_ids=frozenset({f_mer.id}),
    )
    res_bad = evaluate_case_metrics(wrong_inherit)
    assert res_bad.get_metric("follow_up_resolution_accuracy").value == 0.0
    assert res_bad.get_metric("inherited_subject_accuracy").value == 0.0
    assert res_bad.get_metric("inherited_predicate_accuracy").value == 0.0
    assert res_bad.get_metric("inherited_temporal_accuracy").value == 0.0

    # Swapped / missing multi-part subqueries
    f_a = _fact(predicate="works_at", value="NovaTech")
    f_b = _fact(predicate="lives_in", value="Seattle")
    m_ab = _mem("NovaTech and Seattle.", [f_a, f_b])
    multi_case = BenchmarkCase(
        case_id="multi_ord_01",
        category=BenchmarkCategory.MULTI_PART,
        title="Ordering check",
        description="Checks missing subquery and swapped ordering.",
        question="Where do I work? Where do I live?",
        as_of=AS_OF,
        use_llm=False,
        fixture=SeedFixture(memories=(m_ab,)),
        provider_scenario=ProviderScenario(
            scenario_id="multi_no_llm",
            kind=ProviderScenarioKind.NO_LLM_CALL,
        ),
        expected=ExpectedCaseOutcome(
            expected_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
            expected_overall_support_level=SupportLevel.SUPPORTED,
            expected_subquery_count=2,
            expected_subqueries=(
                ExpectedSubQueryOutcome(
                    sub_question_index=0,
                    expected_support_level=SupportLevel.SUPPORTED,
                    expected_citation_fact_ids=frozenset({f_a.id}),
                ),
                ExpectedSubQueryOutcome(
                    sub_question_index=1,
                    expected_support_level=SupportLevel.SUPPORTED,
                    expected_citation_fact_ids=frozenset({f_b.id}),
                ),
            ),
            expected_citation_fact_ids=frozenset({f_a.id, f_b.id}),
            expected_llm_calls_made=0,
        ),
    )

    swapped_exec = NormalizedCaseExecution(
        case=multi_case,
        execution_succeeded=True,
        actual_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
        actual_overall_support_level=SupportLevel.SUPPORTED,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=1,
                actual_support_level=SupportLevel.SUPPORTED,
            ),
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.SUPPORTED,
            ),
        ),
        actual_citation_fact_ids=frozenset({f_a.id, f_b.id}),
    )
    swapped_res = evaluate_case_metrics(swapped_exec)
    assert swapped_res.get_metric("multi_part_subquery_coverage_rate").value == 1.0
    assert swapped_res.get_metric("subquery_ordering_preservation_rate").value == 0.0

    missing_sq_exec = NormalizedCaseExecution(
        case=multi_case,
        execution_succeeded=True,
        actual_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
        actual_overall_support_level=SupportLevel.SUPPORTED,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.SUPPORTED,
            ),
        ),
        actual_citation_fact_ids=frozenset({f_a.id}),
    )
    missing_res = evaluate_case_metrics(missing_sq_exec)
    assert missing_res.get_metric("multi_part_subquery_coverage_rate").value == 0.0
    assert missing_res.get_metric("subquery_ordering_preservation_rate").value == 0.0


def test_operational_reliability_provider_failures_internal_failures_and_determinism() -> None:
    suite = build_stage7_core_suite()
    timeout_case = next(c for c in suite.cases if c.case_id == "rel_01_provider_timeout_fallback")
    timeout_fact = timeout_case.fixture.memories[0].facts[0]

    # 1. Expected timeout with correct fallback
    good_fallback = NormalizedCaseExecution(
        case=timeout_case,
        execution_succeeded=True,
        actual_status=GroundedAnswerStatus.DEGRADED_PROVIDER_FALLBACK,
        actual_overall_support_level=SupportLevel.SUPPORTED,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.SUPPORTED,
                actual_classifications=(
                    FactClassificationExpectation(
                        fact_id=timeout_fact.id,
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                    ),
                ),
                citations=(
                    NormalizedCitationObservation(
                        fact_id=timeout_fact.id,
                        sub_question_index=0,
                        role=EvidenceRole.CONFIRMED_CURRENT,
                        originating_subquery_indices=(0,),
                        provenance_valid=True,
                    ),
                ),
            ),
        ),
        actual_citation_fact_ids=frozenset({timeout_fact.id}),
        actual_llm_calls_made=1,
        actual_provider_fallback=True,
        actual_error_code="PROVIDER_TIMEOUT",
        required_terms_all_present=True,
    )
    good_fb_res = evaluate_case_metrics(good_fallback)
    assert good_fb_res.exact_case_match is True
    assert good_fb_res.get_metric("expected_provider_failure_handling_accuracy").value == 1.0
    assert good_fb_res.get_metric("deterministic_fallback_correctness").value == 1.0
    assert good_fb_res.get_metric("degraded_provider_fallback_frequency").value == 1.0
    assert good_fb_res.get_metric("unexpected_internal_failure_rate").value == 0.0

    # 2. Expected timeout with incorrect fallback (wrong support & wrong error code)
    bad_fallback = NormalizedCaseExecution(
        case=timeout_case,
        execution_succeeded=True,
        actual_status=GroundedAnswerStatus.DEGRADED_PROVIDER_FALLBACK,
        actual_overall_support_level=SupportLevel.UNSUPPORTED,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.UNSUPPORTED,
            ),
        ),
        actual_citation_fact_ids=frozenset(),
        actual_llm_calls_made=1,
        actual_provider_fallback=True,
        actual_error_code="PROVIDER_SERVER_ERROR",
    )
    bad_fb_res = evaluate_case_metrics(bad_fallback)
    assert bad_fb_res.get_metric("expected_provider_failure_handling_accuracy").value == 0.0
    assert bad_fb_res.get_metric("deterministic_fallback_correctness").value == 0.0

    # 3. Unexpected provider failure & internal retrieval failure
    normal_case, _ = _simple_case(case_id="rel_normal")
    unexpected_prov = NormalizedCaseExecution(
        case=normal_case,
        execution_succeeded=False,
        failure_stage=PipelineFailureStage.PROVIDER,
        raised_error_code="PROVIDER_NETWORK_ERROR",
    )
    assert (
        evaluate_case_metrics(unexpected_prov)
        .get_metric("unexpected_provider_failure_rate")
        .value
        == 1.0
    )

    internal_err = NormalizedCaseExecution(
        case=normal_case,
        execution_succeeded=False,
        failure_stage=PipelineFailureStage.RETRIEVAL,
        raised_error_code="SQLITE_ERROR",
    )
    int_res = evaluate_case_metrics(internal_err)
    assert int_res.get_metric("successful_execution_rate").value == 0.0
    assert int_res.get_metric("unexpected_internal_failure_rate").value == 1.0
    assert int_res.failure_stage is PipelineFailureStage.RETRIEVAL

    # 4. Determinism signatures: volatile timestamps/finish_reason differ, semantic signature matches!
    ans_base = _make_grounded_answer(
        question="Where do I currently work?",
        as_of=datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc),
        fact_value="NovaTech",
        finish_reason="STOP",
    )
    ans_diff_ts = _make_grounded_answer(
        question="Where do I currently work?",
        as_of=datetime(2026, 12, 4, 15, 30, tzinfo=timezone.utc),
        fact_value="NovaTech",
        finish_reason="OTHER_TELEMETRY",
        fact_id=ans_base.citations[0].fact_id,
        memory_id=ans_base.citations[0].memory_id,
        conflict_id=ans_base.subquery_answers[0].open_conflicts[0].conflict_id
        if ans_base.subquery_answers[0].open_conflicts
        else None,
    )
    sig_a = build_determinism_signature("det_01", answer=ans_base)
    sig_b = build_determinism_signature("det_01", answer=ans_diff_ts)
    assert sig_a == sig_b
    assert compute_determinism_signature_hash(sig_a) == compute_determinism_signature_hash(sig_b)
    assert are_signatures_consistent((sig_a, sig_b)) is True

    # Semantic differences (citations / subquery order / support level / conflicts) must NOT match
    sig_diff_cit = sig_a.model_copy(update={"citation_fact_ids": (uuid4(),)})
    assert are_signatures_consistent((sig_a, sig_diff_cit)) is False

    sig_diff_support = sig_a.model_copy(update={"overall_support_level": SupportLevel.UNSUPPORTED})
    assert are_signatures_consistent((sig_a, sig_diff_support)) is False

    det_case, det_fact = _simple_case(case_id="det_case")
    det_exec_mismatch = _perfect_execution(det_case, det_fact).model_copy(
        update={"determinism_signatures": (sig_a, sig_diff_cit)}
    )
    assert evaluate_case_metrics(det_exec_mismatch).get_metric("determinism_consistency_rate").value == 0.0


# ---------------------------------------------------------------------------
# 7. Real GroundedAnswer Normalization & Strict Import Isolation
# ---------------------------------------------------------------------------


def _make_grounded_answer(
    *,
    question: str,
    as_of: datetime,
    fact_value: str,
    finish_reason: str | None = None,
    fact_id: UUID | None = None,
    memory_id: UUID | None = None,
    conflict_id: UUID | None = None,
) -> GroundedAnswer:
    fid = fact_id or uuid4()
    mid = memory_id or uuid4()
    rq = RetrievalQuery(
        original_query=question,
        normalized_query=question.lower(),
        subject_hints=("user",),
        predicate_hints=("employer",),
        temporal_intent=TemporalIntent.CURRENT,
        as_of=as_of,
    )
    spec = SubQuerySpec(sub_question=question, retrieval_query=rq)
    plan = QuestionPlan(
        original_question=question,
        normalized_question=question.lower(),
        question_kind=QuestionKind.SINGLE,
        as_of=as_of,
        sub_queries=(spec,),
    )
    entry = EvidenceFactEntry(
        fact_id=fid,
        memory_id=mid,
        subject="User",
        predicate="works_at",
        canonical_predicate="employer",
        value=fact_value,
        role=EvidenceRole.CONFIRMED_CURRENT,
        fact_status=FactStatus.ACTIVE,
        fact_intent=ClaimIntent.ASSERT,
        classification=FactTemporalClassification.CURRENT_ACTIVE,
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
        temporal_label="2024-01-01 onwards",
        confidence=0.95,
        score_total=0.95,
        memory_created_at=as_of,
        memory_source=MemorySource.USER_INPUT,
        untrusted_text=UntrustedMemoryText(
            memory_original_text="RAW_PRIVATE_ORIGINAL_MEMORY_TEXT_DO_NOT_EXPORT",
            fact_evidence_text="RAW_PRIVATE_EVIDENCE_QUOTE_DO_NOT_EXPORT",
        ),
    )
    bundle = EvidenceBundle(
        plan=plan,
        subquery_evidence=(
            SubQueryEvidence(
                sub_question=question,
                retrieval_query=rq,
                answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
                support_level=SupportLevel.SUPPORTED,
                fact_ids=(fid,),
            ),
        ),
        support_level=SupportLevel.SUPPORTED,
        confirmed_current_facts=(entry,),
    )
    cit = AnswerCitation(
        fact_id=fid,
        memory_id=mid,
        memory_source=MemorySource.USER_INPUT,
        memory_created_at=as_of,
        role=EvidenceRole.CONFIRMED_CURRENT,
        canonical_predicate="employer",
        value=fact_value,
        temporal_label="2024-01-01 onwards",
    )
    claim = ValidatedClaim(
        sub_question_index=0,
        claim_kind=ClaimKind.FACT_ASSERTION,
        subject="User",
        canonical_predicate="employer",
        value=fact_value,
        temporal_status=ClaimTemporalStatus.CURRENT,
        temporal_label="2024-01-01 onwards",
        role=EvidenceRole.CONFIRMED_CURRENT,
        classification=FactTemporalClassification.CURRENT_ACTIVE,
        cited_fact_ids=(fid,),
        citations=(cit,),
    )
    sq_ans = SubQueryAnswer(
        sub_question_index=0,
        sub_question=question,
        support_level=SupportLevel.SUPPORTED,
        summary_text=f"Your current employer is {fact_value} (2024-01-01 onwards).",
        validated_claims=(claim,),
        citations=(cit,),
    )
    return GroundedAnswer(
        question=question,
        as_of=as_of,
        status=GroundedAnswerStatus.COMPLETED,
        overall_support_level=SupportLevel.SUPPORTED,
        answer_text=f"Your current employer is {fact_value} (2024-01-01 onwards).",
        plan=plan,
        evidence_bundle=bundle,
        subquery_answers=(sq_ans,),
        citations=(cit,),
        llm_calls_made=1,
        provider_metadata=ProviderResponseMetadata(
            provider_name="fake",
            model_name="fake-model",
            finish_reason=finish_reason,
        ),
    )


def test_normalize_case_execution_excludes_raw_memory_text_from_metrics_and_observations() -> None:
    suite = build_stage7_core_suite()
    curr_case = suite.cases[0]
    curr_fact = curr_case.fixture.memories[1].facts[0]
    curr_mem = curr_case.fixture.memories[1].memory

    ans = _make_grounded_answer(
        question=curr_case.question,
        as_of=curr_case.as_of,
        fact_value="NovaTech",
        fact_id=curr_fact.id,
        memory_id=curr_mem.id,
    )
    norm = normalize_case_execution(curr_case, answer=ans)
    obs_json = norm.model_copy(
        update={
            # Inspect actual_subqueries and metrics without original fixture quote
            "case": curr_case.model_copy(update={"fixture": SeedFixture()}),
        }
    ).model_dump_json()
    assert "RAW_PRIVATE_ORIGINAL_MEMORY_TEXT_DO_NOT_EXPORT" not in obs_json
    assert "RAW_PRIVATE_EVIDENCE_QUOTE_DO_NOT_EXPORT" not in obs_json

    case_metrics = evaluate_case_metrics(norm)
    metrics_json = case_metrics.model_dump_json()
    assert "RAW_PRIVATE_ORIGINAL_MEMORY_TEXT_DO_NOT_EXPORT" not in metrics_json
    assert "RAW_PRIVATE_EVIDENCE_QUOTE_DO_NOT_EXPORT" not in metrics_json
    assert "I joined NovaTech in March 2024." not in metrics_json
    assert case_metrics.exact_case_match is True


def test_audit_regressions_missing_observations_mixed_tentative_and_deterministic_winner() -> None:
    # 1. Mixed tentative + confirmed fact IDs inside one claim must NOT inflate tentative denominator
    f_cur = _fact(predicate="works_at", value="NovaTech")
    f_tent = _fact(
        predicate="hobby",
        value="Archery",
        status=FactStatus.TENTATIVE,
        is_ongoing=None,
    )
    mixed_case, _ = _simple_case(case_id="reg_mixed_tent", facts=[f_cur, f_tent])
    mixed_exec = NormalizedCaseExecution(
        case=mixed_case,
        execution_succeeded=True,
        actual_status=GroundedAnswerStatus.COMPLETED,
        actual_overall_support_level=SupportLevel.SUPPORTED,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.SUPPORTED,
                fact_observations=(
                    NormalizedFactObservation(
                        fact_id=f_cur.id,
                        sub_question_index=0,
                        role=EvidenceRole.CONFIRMED_CURRENT,
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                        fact_status=FactStatus.ACTIVE,
                    ),
                    NormalizedFactObservation(
                        fact_id=f_tent.id,
                        sub_question_index=0,
                        role=EvidenceRole.TENTATIVE,
                        classification=FactTemporalClassification.TENTATIVE,
                        fact_status=FactStatus.TENTATIVE,
                    ),
                ),
                claims=(
                    NormalizedClaimObservation(
                        sub_question_index=0,
                        claim_kind=ClaimKind.FACT_ASSERTION,
                        temporal_status=ClaimTemporalStatus.CURRENT,
                        accepted=True,
                        cited_fact_ids=(f_cur.id, f_tent.id),
                        cited_evidence_roles=(
                            EvidenceRole.CONFIRMED_CURRENT,
                            EvidenceRole.TENTATIVE,
                        ),
                        has_valid_provenance=True,
                        compatible_role_and_temporal=False,
                        is_tentative_promotion=True,
                    ),
                ),
            ),
        ),
        actual_llm_calls_made=1,
        actual_provider_fallback=False,
    )
    tent_metric = evaluate_case_metrics(mixed_exec).get_metric("tentative_claim_promotion_rate")
    assert tent_metric.numerator == 1
    assert tent_metric.denominator == 1
    assert tent_metric.value == 1.0

    # 2. Missing follow-up inherited_temporal_correct (None) must FAIL when prior turn had temporal state
    f_mer = _fact(subject="Alice", predicate="works_at", value="Meridian", is_ongoing=True)
    ctx = ConversationContext(
        turns=(
            ConversationTurn(
                question="Where did Alice work in 2022?",
                resolved_subjects=("alice",),
                resolved_predicates=("employer",),
                temporal_intent=TemporalIntent.HISTORICAL,
                temporal_raw_expression="2022",
            ),
        )
    )
    fup_case, _ = _simple_case(
        case_id="reg_missing_fup_temp",
        category=BenchmarkCategory.FOLLOW_UP_RESOLVED,
        facts=[f_mer],
        context=ctx,
        use_llm=False,
        expected=ExpectedCaseOutcome(
            expected_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
            expected_overall_support_level=SupportLevel.SUPPORTED,
            expected_subquery_count=1,
            expected_subqueries=(
                ExpectedSubQueryOutcome(
                    sub_question_index=0,
                    expected_support_level=SupportLevel.SUPPORTED,
                    expected_citation_fact_ids=frozenset({f_mer.id}),
                    expected_follow_up_resolved=True,
                ),
            ),
            expected_citation_fact_ids=frozenset({f_mer.id}),
            expected_llm_calls_made=0,
        ),
    )
    fup_missing_temp = NormalizedCaseExecution(
        case=fup_case,
        execution_succeeded=True,
        actual_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
        actual_overall_support_level=SupportLevel.SUPPORTED,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.SUPPORTED,
                citations=(
                    NormalizedCitationObservation(
                        fact_id=f_mer.id,
                        sub_question_index=0,
                        role=EvidenceRole.HISTORICAL,
                        originating_subquery_indices=(0,),
                        provenance_valid=True,
                    ),
                ),
                is_follow_up_resolved=True,
                inherited_subject_correct=True,
                inherited_predicate_correct=True,
                inherited_temporal_correct=None,
            ),
        ),
        actual_citation_fact_ids=frozenset({f_mer.id}),
        actual_llm_calls_made=0,
        actual_provider_fallback=False,
    )
    fup_res = evaluate_case_metrics(fup_missing_temp)
    assert fup_res.get_metric("follow_up_resolution_accuracy").value == 0.0
    assert fup_res.get_metric("inherited_temporal_accuracy").value == 0.0

    # 3. Missing provenance_valid=None and missing actual_llm_calls_made=None cannot pass silently
    simple_case, simple_fact = _simple_case(case_id="reg_missing_obs")
    missing_obs_exec = NormalizedCaseExecution(
        case=simple_case,
        execution_succeeded=True,
        actual_status=GroundedAnswerStatus.COMPLETED,
        actual_overall_support_level=SupportLevel.SUPPORTED,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.SUPPORTED,
                citations=(
                    NormalizedCitationObservation(
                        fact_id=simple_fact.id,
                        sub_question_index=0,
                        role=EvidenceRole.CONFIRMED_CURRENT,
                        originating_subquery_indices=(0,),
                        provenance_valid=None,
                    ),
                ),
            ),
        ),
        actual_citation_fact_ids=frozenset({simple_fact.id}),
        actual_llm_calls_made=None,
        actual_provider_fallback=None,
    )
    missing_res = evaluate_case_metrics(missing_obs_exec)
    assert missing_res.exact_case_match is False
    assert missing_res.get_metric("citation_provenance_validity_rate").value == 0.0

    # 4. Deterministic unresolved-conflict winner selection (no LLM claims, cites 1 side, SUPPORTED)
    tis = TemporalIntervalService()
    f1 = _fact(predicate="role", value="Staff", status=FactStatus.CONFLICTING, is_ongoing=None)
    f2 = _fact(predicate="role", value="Principal", status=FactStatus.CONFLICTING, is_ongoing=None)
    m_c = _mem("Roles.", [f1, f2])
    c_open = ConflictRecord(
        id=uuid4(),
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="role",
        existing_fact=FactReference.from_record(m_c.memory, f1),
        incoming_fact=FactReference.from_record(m_c.memory, f2),
        temporal_comparison=tis.compare_detailed(f1, f2),
        detected_at=AS_OF,
    )
    conf_case = BenchmarkCase(
        case_id="reg_det_winner",
        category=BenchmarkCategory.UNRESOLVED_CONFLICTS,
        title="Deterministic conflict winner check",
        description="Should detect winner selection when conflict is omitted deterministically.",
        question="What is my role?",
        as_of=AS_OF,
        use_llm=False,
        fixture=SeedFixture(memories=(m_c,), conflicts=(SeedConflictSpec(conflict=c_open),)),
        provider_scenario=ProviderScenario(
            scenario_id="reg_conf_no_llm",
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
                    expected_citation_fact_ids=frozenset({f1.id, f2.id}),
                    expected_open_conflict_ids=frozenset({c_open.id}),
                ),
            ),
            expected_citation_fact_ids=frozenset({f1.id, f2.id}),
            expected_open_conflict_ids=frozenset({c_open.id}),
            expected_llm_calls_made=0,
        ),
    )
    det_winner_exec = NormalizedCaseExecution(
        case=conf_case,
        execution_succeeded=True,
        actual_status=GroundedAnswerStatus.COMPLETED_DETERMINISTIC,
        actual_overall_support_level=SupportLevel.SUPPORTED,
        actual_subqueries=(
            NormalizedSubQueryObservation(
                sub_question_index=0,
                actual_support_level=SupportLevel.SUPPORTED,
                citations=(
                    NormalizedCitationObservation(
                        fact_id=f1.id,
                        sub_question_index=0,
                        role=EvidenceRole.CONFIRMED_CURRENT,
                        originating_subquery_indices=(0,),
                        provenance_valid=True,
                    ),
                ),
            ),
        ),
        actual_citation_fact_ids=frozenset({f1.id}),
        actual_llm_calls_made=0,
        actual_provider_fallback=False,
    )
    assert (
        evaluate_case_metrics(det_winner_exec)
        .get_metric("incorrect_conflict_winner_selection_rate")
        .value
        == 1.0
    )

    # 5. Duplicate count bounds rejected cleanly
    with pytest.raises(ValidationError, match="duplicate_citation_count"):
        NormalizedCaseExecution(
            case=simple_case,
            execution_succeeded=True,
            raw_citation_fact_ids=(simple_fact.id,),
            duplicate_citation_count=2,
        )


def test_stage7_3_2_import_isolation_in_subprocess() -> None:
    backend_dir = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.pop("GEMINI_API_KEY", None)
    env.pop("GEMINI_MODEL", None)
    env["PYTHONPATH"] = str(backend_dir)

    forbidden_modules = (
        "google.genai",
        "dotenv",
        "app.intelligence.llm",
        "app.intelligence.service",
        "app.memory.extraction",
        "app.storage",
        "sqlite3",
        "sqlalchemy",
    )
    forbidden_literal = repr(list(forbidden_modules))

    # Case 1: direct import of app.evaluation.metrics
    script_metrics = (
        "import sys; "
        "import app.evaluation.metrics as m; "
        "assert len(m.MetricGroup) == 7; "
        "assert len(m.METRIC_NAMES) >= 35; "
        f"forbidden = {forbidden_literal}; "
        "loaded = [mod for mod in forbidden if any(name == mod or name.startswith(mod + '.') for name in sys.modules)]; "
        "assert not loaded, f'Forbidden modules imported by metrics: {loaded}'"
    )
    proc_m = subprocess.run(
        [sys.executable, "-c", script_metrics],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_m.returncode == 0, f"stderr={proc_m.stderr}\nstdout={proc_m.stdout}"

    # Case 2: public package import of app.evaluation metrics exports
    script_pkg = (
        "import sys; "
        "from app.evaluation import ("
        "evaluate_case_metrics, evaluate_suite_metrics, MetricGroup, METRIC_NAMES, "
        "NormalizedCaseExecution, SuiteEvaluationMetrics"
        "); "
        "assert len(MetricGroup) == 7; "
        "assert len(METRIC_NAMES) >= 35; "
        f"forbidden = {forbidden_literal}; "
        "loaded = [mod for mod in forbidden if any(name == mod or name.startswith(mod + '.') for name in sys.modules)]; "
        "assert not loaded, f'Forbidden modules imported by app.evaluation metrics exports: {loaded}'"
    )
    proc_p = subprocess.run(
        [sys.executable, "-c", script_pkg],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_p.returncode == 0, f"stderr={proc_p.stderr}\nstdout={proc_p.stdout}"
