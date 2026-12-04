"""Offline unit and adversarial tests for Stage 7.2.2 GroundingValidator."""

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from app.conflict.registry import PredicateCardinality, PredicateRegistry, PredicateSpec
from app.intelligence import (
    ClaimKind,
    ClaimTemporalStatus,
    ConversationContext,
    ConversationTurn,
    EvidencePreparer,
    EvidenceRole,
    GroundingValidator,
    PromptBuilder,
    ProposedAnswerPayload,
    ProposedClaim,
    QuestionAnalyzer,
    RejectionReason,
)
from app.models.conflict import ConflictRecord, ConflictStatus, ConflictType, FactReference
from app.models.memory import (
    ClaimIntent,
    ExtractedFact,
    FactStatus,
    MemoryRecord,
    MemorySource,
    TemporalBound,
    TemporalPrecision,
)
from app.retrieval import (
    FactTemporalClassification,
    RetrievalAnswerability,
    RetrievalResult,
    RetrievedConflictContext,
    RetrievedFactItem,
    ScoreBreakdown,
)
from app.temporal.intervals import TemporalIntervalService

AS_OF_UTC = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)


def _fact(
    *,
    subject: str = "User",
    predicate: str = "works_at",
    value: str = "Acme",
    status: FactStatus = FactStatus.ACTIVE,
    intent: ClaimIntent = ClaimIntent.ASSERT,
    valid_from: datetime | None = None,
    valid_until: datetime | None = None,
    temporal_start: TemporalBound | None = None,
    temporal_end: TemporalBound | None = None,
    is_ongoing: bool | None = None,
    evidence: str | None = None,
) -> ExtractedFact:
    return ExtractedFact(
        id=uuid4(),
        subject=subject,
        predicate=predicate,
        value=value,
        status=status,
        intent=intent,
        valid_from=valid_from,
        valid_until=valid_until,
        temporal_start=temporal_start,
        temporal_end=temporal_end,
        is_ongoing=is_ongoing,
        confidence=0.9,
        evidence=evidence or f"{subject} {predicate} {value}",
    )


def _memory(text: str, facts: list[ExtractedFact]) -> MemoryRecord:
    return MemoryRecord(
        id=uuid4(),
        original_text=text,
        created_at=AS_OF_UTC,
        source=MemorySource.USER_INPUT,
        extracted_facts=facts,
    )


def _retrieved_item(
    fact: ExtractedFact,
    memory: MemoryRecord,
    *,
    canonical_predicate: str,
    classification: FactTemporalClassification,
    conflict_ids: tuple = (),
    is_contradiction_participant: bool = False,
) -> RetrievedFactItem:
    return RetrievedFactItem(
        fact=fact,
        memory_id=memory.id,
        memory_original_text=memory.original_text,
        memory_created_at=memory.created_at,
        memory_source=memory.source,
        canonical_predicate=canonical_predicate,
        classification=classification,
        conflict_ids=conflict_ids,
        is_contradiction_participant=is_contradiction_participant,
        score=ScoreBreakdown(subject=1.0, predicate=1.0),
    )


def _year_bound(year: int, *, full_unit: bool = True) -> TemporalBound:
    return TemporalBound(
        raw_expression=str(year),
        precision=TemporalPrecision.YEAR,
        earliest=datetime(year, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
        latest=datetime(year, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
        covers_full_unit=full_unit,
    )


def _month_bound(year: int, month: int, raw: str, *, full_unit: bool = True) -> TemporalBound:
    import calendar

    last_day = calendar.monthrange(year, month)[1]
    return TemporalBound(
        raw_expression=raw,
        precision=TemporalPrecision.MONTH,
        earliest=datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc),
        latest=datetime(year, month, last_day, 23, 59, 59, 999999, tzinfo=timezone.utc),
        covers_full_unit=full_unit,
    )


# ---------------------------------------------------------------------------
# 1. Valid Claims & Canonical Matching
# ---------------------------------------------------------------------------


def test_validator_accepts_valid_current_historical_and_corroborated_claims() -> None:
    analyzer = QuestionAnalyzer()
    preparer = EvidencePreparer()
    builder = PromptBuilder()
    validator = GroundingValidator()

    plan = analyzer.analyze(
        "Where do I work? Where did I live in 2022?",
        as_of=AS_OF_UTC,
    )
    f_work_1 = _fact(
        subject="User",
        predicate="works_at",
        value="Acme",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    f_work_2 = _fact(
        subject="User",
        predicate="employed_at",
        value="Acme",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    m_work = _memory("Still working at Acme since 2024.", [f_work_1, f_work_2])

    f_hist = _fact(
        subject="User",
        predicate="lives_in",
        value="Seattle",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2022),
        temporal_end=_year_bound(2022),
        is_ongoing=False,
    )
    m_hist = _memory("Lived in Seattle in 2022.", [f_hist])

    bundle = preparer.prepare(
        plan,
        (
            RetrievalResult(
                query=plan.sub_queries[0].retrieval_query,
                answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
                facts=(
                    _retrieved_item(
                        f_work_1,
                        m_work,
                        canonical_predicate="employer",
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                    ),
                    _retrieved_item(
                        f_work_2,
                        m_work,
                        canonical_predicate="employer",
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                    ),
                ),
            ),
            RetrievalResult(
                query=plan.sub_queries[1].retrieval_query,
                answerability=RetrievalAnswerability.SUPPORTED_HISTORICAL,
                facts=(
                    _retrieved_item(
                        f_hist,
                        m_hist,
                        canonical_predicate="location",
                        classification=FactTemporalClassification.HISTORICAL,
                    ),
                ),
            ),
        ),
    )
    prompt = builder.build(plan, bundle)

    payload = ProposedAnswerPayload(
        claims=(
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="user",
                predicate="employer",
                value="acme",
                temporal_status=ClaimTemporalStatus.CURRENT,
                temporal_expression="since 2024",
                claim_statement="User currently works at Acme.",
                cited_fact_ids=(f_work_1.id, f_work_2.id),
            ),
            ProposedClaim(
                sub_question_index=1,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="lives_in",
                value="Seattle",
                temporal_status=ClaimTemporalStatus.HISTORICAL,
                temporal_expression="2022",
                claim_statement="User previously lived in Seattle in 2022.",
                cited_fact_ids=(f_hist.id,),
            ),
        )
    )

    report = validator.validate(plan, bundle, payload, prompt_bundle=prompt)
    assert report.all_eligible_claims_rejected is False
    assert not report.rejected_claims
    assert len(report.validated_claims) == 2
    vc0, vc1 = report.validated_claims
    assert vc0.subject == "User"
    assert vc0.value == "Acme"
    assert vc0.role is EvidenceRole.CONFIRMED_CURRENT
    assert vc0.cited_fact_ids == (f_work_1.id, f_work_2.id)
    assert vc1.role is EvidenceRole.HISTORICAL
    assert vc1.cited_fact_ids == (f_hist.id,)

    # Determinism across repeated runs
    assert report == validator.validate(plan, bundle, payload, prompt_bundle=prompt)


# ---------------------------------------------------------------------------
# 2. Adversarial Citation, Retraction, Subquery & Ambiguity Isolation
# ---------------------------------------------------------------------------


def test_validator_blocks_dangling_cross_subquery_retracted_and_ambiguous_claims() -> None:
    analyzer = QuestionAnalyzer()
    preparer = EvidencePreparer()
    validator = GroundingValidator()

    plan = analyzer.analyze("Where do I work? Where do I live?", as_of=AS_OF_UTC)
    f_work = _fact(
        subject="User",
        predicate="works_at",
        value="Acme",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    m_work = _memory("Works at Acme.", [f_work])
    f_live = _fact(
        subject="User",
        predicate="lives_in",
        value="Boston",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    m_live = _memory("Lives in Boston.", [f_live])
    f_ret = _fact(
        subject="User",
        predicate="works_at",
        value="SecretRetractedCorp",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
        evidence="Retracted secret employment text.",
    )
    m_ret = _memory("Retracted SecretRetractedCorp.", [f_ret])

    bundle = preparer.prepare(
        plan,
        (
            RetrievalResult(
                query=plan.sub_queries[0].retrieval_query,
                answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
                facts=(
                    _retrieved_item(
                        f_work,
                        m_work,
                        canonical_predicate="employer",
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                    ),
                ),
                retracted_facts=(
                    _retrieved_item(
                        f_ret,
                        m_ret,
                        canonical_predicate="employer",
                        classification=FactTemporalClassification.RETRACTED,
                    ),
                ),
            ),
            RetrievalResult(
                query=plan.sub_queries[1].retrieval_query,
                answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
                facts=(
                    _retrieved_item(
                        f_live,
                        m_live,
                        canonical_predicate="location",
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                    ),
                ),
            ),
        ),
    )

    payload = ProposedAnswerPayload(
        claims=(
            # Nonexistent UUID (case 3)
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="employer",
                value="Acme",
                temporal_status=ClaimTemporalStatus.CURRENT,
                cited_fact_ids=(uuid4(),),
            ),
            # Cross-subquery citation (case 2)
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="location",
                value="Boston",
                temporal_status=ClaimTemporalStatus.CURRENT,
                cited_fact_ids=(f_live.id,),
            ),
            # Retracted fact citation (case 4)
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="employer",
                value="SecretRetractedCorp",
                temporal_status=ClaimTemporalStatus.CURRENT,
                cited_fact_ids=(f_ret.id,),
            ),
            # Out-of-range subquery index
            ProposedClaim(
                sub_question_index=3,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="employer",
                value="Acme",
                temporal_status=ClaimTemporalStatus.CURRENT,
                cited_fact_ids=(f_work.id,),
            ),
        )
    )
    report = validator.validate(plan, bundle, payload)
    assert report.all_eligible_claims_rejected is True
    assert [r.reason for r in report.rejected_claims] == [
        RejectionReason.UNKNOWN_EVIDENCE_ID,
        RejectionReason.CROSS_SUBQUERY_CITATION,
        RejectionReason.RETRACTED_EVIDENCE_CITED,
        RejectionReason.INVALID_SUBQUERY_INDEX,
    ]
    # Sensitive/retracted memory details must not leak into rejection diagnostics
    assert "SecretRetractedCorp" not in report.rejected_claims[2].detail

    # Ambiguous follow-up rejection even if facts are present in bundle
    amb_plan = analyzer.analyze("And in 2023?", as_of=AS_OF_UTC, context=ConversationContext())
    amb_fact = _fact(
        subject="User",
        predicate="lives_in",
        value="Denver",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2023),
        temporal_end=_year_bound(2023),
    )
    amb_mem = _memory("Lived in Denver in 2023.", [amb_fact])
    amb_bundle = preparer.prepare(
        amb_plan,
        (
            RetrievalResult(
                query=amb_plan.sub_queries[0].retrieval_query,
                answerability=RetrievalAnswerability.SUPPORTED_HISTORICAL,
                facts=(
                    _retrieved_item(
                        amb_fact,
                        amb_mem,
                        canonical_predicate="location",
                        classification=FactTemporalClassification.HISTORICAL,
                    ),
                ),
            ),
        ),
    )
    amb_payload = ProposedAnswerPayload(
        claims=(
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="location",
                value="Denver",
                temporal_status=ClaimTemporalStatus.HISTORICAL,
                cited_fact_ids=(amb_fact.id,),
            ),
        )
    )
    amb_report = validator.validate(amb_plan, amb_bundle, amb_payload)
    assert amb_report.all_eligible_claims_rejected is True
    assert amb_report.rejected_claims[0].reason is RejectionReason.AMBIGUOUS_FOLLOW_UP_UNRESOLVED


# ---------------------------------------------------------------------------
# 3. Role / Temporal Status / Slot Mismatch & Combining Rejection
# ---------------------------------------------------------------------------


def test_validator_rejects_role_promotions_temporal_mismatches_and_slot_errors() -> None:
    analyzer = QuestionAnalyzer()
    preparer = EvidencePreparer()
    validator = GroundingValidator()

    plan = analyzer.analyze("Where do I work?", as_of=AS_OF_UTC)
    f_cur = _fact(
        subject="User",
        predicate="works_at",
        value="Acme",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    f_hist = _fact(
        subject="User",
        predicate="works_at",
        value="BetaCorp",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2021),
        temporal_end=_year_bound(2022),
        is_ongoing=False,
    )
    f_tent = _fact(
        subject="User",
        predicate="works_at",
        value="GammaLabs",
        status=FactStatus.TENTATIVE,
        intent=ClaimIntent.ASSERT,
    )
    f_uncert = _fact(
        subject="User",
        predicate="works_at",
        value="DeltaInc",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2025, full_unit=False),
        temporal_end=_year_bound(2025, full_unit=False),
        is_ongoing=False,
    )
    f_future = _fact(
        subject="User",
        predicate="works_at",
        value="EpsilonCo",
        valid_from=datetime(2027, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    mem = _memory("Various work memories.", [f_cur, f_hist, f_tent, f_uncert, f_future])

    bundle = preparer.prepare(
        plan,
        (
            RetrievalResult(
                query=plan.sub_queries[0].retrieval_query,
                answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
                facts=(
                    _retrieved_item(
                        f_cur, mem, canonical_predicate="employer",
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                    ),
                    _retrieved_item(
                        f_hist, mem, canonical_predicate="employer",
                        classification=FactTemporalClassification.HISTORICAL,
                    ),
                    _retrieved_item(
                        f_tent, mem, canonical_predicate="employer",
                        classification=FactTemporalClassification.TENTATIVE,
                    ),
                    _retrieved_item(
                        f_uncert, mem, canonical_predicate="employer",
                        classification=FactTemporalClassification.UNKNOWN_TIME,
                    ),
                    _retrieved_item(
                        f_future, mem, canonical_predicate="employer",
                        classification=FactTemporalClassification.FUTURE,
                    ),
                ),
            ),
        ),
    )

    payload = ProposedAnswerPayload(
        claims=(
            # Historical claimed as CURRENT (case 5)
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="employer",
                value="BetaCorp",
                temporal_status=ClaimTemporalStatus.CURRENT,
                cited_fact_ids=(f_hist.id,),
            ),
            # Current claimed as HISTORICAL
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="employer",
                value="Acme",
                temporal_status=ClaimTemporalStatus.HISTORICAL,
                cited_fact_ids=(f_cur.id,),
            ),
            # Tentative promoted to confirmed FACT_ASSERTION (case 6)
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="employer",
                value="GammaLabs",
                temporal_status=ClaimTemporalStatus.TENTATIVE,
                cited_fact_ids=(f_tent.id,),
            ),
            # Uncertain promoted to confirmed FACT_ASSERTION
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="employer",
                value="DeltaInc",
                temporal_status=ClaimTemporalStatus.CURRENT,
                cited_fact_ids=(f_uncert.id,),
            ),
            # Future claimed as CURRENT
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="employer",
                value="EpsilonCo",
                temporal_status=ClaimTemporalStatus.CURRENT,
                cited_fact_ids=(f_future.id,),
            ),
            # Future claimed as HISTORICAL
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="employer",
                value="EpsilonCo",
                temporal_status=ClaimTemporalStatus.HISTORICAL,
                cited_fact_ids=(f_future.id,),
            ),
            # Unsupported value (case 1) — including strict refusal of partial substring match
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="employer",
                value="Acme Corp",
                temporal_status=ClaimTemporalStatus.CURRENT,
                cited_fact_ids=(f_cur.id,),
            ),
            # Wrong subject
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="Alice",
                predicate="employer",
                value="Acme",
                temporal_status=ClaimTemporalStatus.CURRENT,
                cited_fact_ids=(f_cur.id,),
            ),
            # Wrong predicate
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="role",
                value="Acme",
                temporal_status=ClaimTemporalStatus.CURRENT,
                cited_fact_ids=(f_cur.id,),
            ),
            # Combining unrelated values into one claim
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="employer",
                value="Acme",
                temporal_status=ClaimTemporalStatus.CURRENT,
                cited_fact_ids=(f_cur.id, f_hist.id),
            ),
            # Valid tentative/uncertain/future claims matching their exact required modalities
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.TENTATIVE_ASSERTION,
                subject="User",
                predicate="employer",
                value="GammaLabs",
                temporal_status=ClaimTemporalStatus.TENTATIVE,
                cited_fact_ids=(f_tent.id,),
            ),
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.TENTATIVE_ASSERTION,
                subject="User",
                predicate="employer",
                value="DeltaInc",
                temporal_status=ClaimTemporalStatus.UNCERTAIN_TIME,
                cited_fact_ids=(f_uncert.id,),
            ),
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="employer",
                value="EpsilonCo",
                temporal_status=ClaimTemporalStatus.FUTURE,
                cited_fact_ids=(f_future.id,),
            ),
            # Historical closed period claimed as ongoing ("since 2021") -> rejected
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="employer",
                value="BetaCorp",
                temporal_status=ClaimTemporalStatus.HISTORICAL,
                temporal_expression="since 2021",
                cited_fact_ids=(f_hist.id,),
            ),
        )
    )

    report = validator.validate(plan, bundle, payload)
    assert report.all_eligible_claims_rejected is False
    assert [c.role for c in report.validated_claims] == [
        EvidenceRole.TENTATIVE,
        EvidenceRole.POSSIBLE_OR_UNCERTAIN,
        EvidenceRole.FUTURE,
    ]
    assert [r.reason for r in report.rejected_claims] == [
        RejectionReason.TEMPORAL_ROLE_MISMATCH,
        RejectionReason.TEMPORAL_ROLE_MISMATCH,
        RejectionReason.TENTATIVE_AS_CONFIRMED,
        RejectionReason.TENTATIVE_AS_CONFIRMED,
        RejectionReason.TEMPORAL_ROLE_MISMATCH,
        RejectionReason.TEMPORAL_ROLE_MISMATCH,
        RejectionReason.UNSUPPORTED_VALUE,
        RejectionReason.UNSUPPORTED_SUBJECT_OR_PREDICATE,
        RejectionReason.UNSUPPORTED_SUBJECT_OR_PREDICATE,
        RejectionReason.UNSUPPORTED_VALUE,
        RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
    ]


# ---------------------------------------------------------------------------
# 4. Precision Inflation, Extra Details in Statement & Partial Range Overclaim
# ---------------------------------------------------------------------------


def test_validator_blocks_precision_inflation_extra_details_and_partial_range_overclaim() -> None:
    analyzer = QuestionAnalyzer()
    preparer = EvidencePreparer()
    builder = PromptBuilder()
    validator = GroundingValidator()

    plan = analyzer.analyze("Where did I live between January and March 2024?", as_of=AS_OF_UTC)
    f_span = _fact(
        subject="User",
        predicate="lives_in",
        value="Seattle",
        status=FactStatus.EXPIRED,
        temporal_start=_month_bound(2024, 1, "January 2024", full_unit=True),
        temporal_end=_month_bound(2024, 5, "May 2024", full_unit=True),
        is_ongoing=False,
    )
    f_march_only = _fact(
        subject="User",
        predicate="lives_in",
        value="Portland",
        status=FactStatus.EXPIRED,
        temporal_start=_month_bound(2024, 3, "March 2024", full_unit=True),
        temporal_end=_month_bound(2024, 3, "March 2024", full_unit=True),
        is_ongoing=False,
    )
    f_year_uncertain = _fact(
        subject="User",
        predicate="lives_in",
        value="Chicago",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2024, full_unit=False),
        temporal_end=_year_bound(2024, full_unit=False),
        is_ongoing=False,
    )
    mem = _memory("Cities in 2024.", [f_span, f_march_only, f_year_uncertain])

    bundle = preparer.prepare(
        plan,
        (
            RetrievalResult(
                query=plan.sub_queries[0].retrieval_query,
                answerability=RetrievalAnswerability.SUPPORTED_HISTORICAL,
                facts=(
                    _retrieved_item(
                        f_span, mem, canonical_predicate="location",
                        classification=FactTemporalClassification.HISTORICAL,
                    ),
                    _retrieved_item(
                        f_march_only, mem, canonical_predicate="location",
                        classification=FactTemporalClassification.HISTORICAL,
                    ),
                    _retrieved_item(
                        f_year_uncertain, mem, canonical_predicate="location",
                        classification=FactTemporalClassification.HISTORICAL,
                    ),
                ),
            ),
        ),
    )
    prompt = builder.build(plan, bundle)
    assert prompt.partial_temporal_gaps

    bad_payload = ProposedAnswerPayload(
        claims=(
            # Adversarial case 10: even though f_span spans Jan..May 2024, retrieval only covered March 2024
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="location",
                value="Seattle",
                temporal_status=ClaimTemporalStatus.HISTORICAL,
                temporal_expression="between January and March 2024",
                cited_fact_ids=(f_span.id,),
            ),
            # Partial range overclaim smuggled inside claim_statement
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="location",
                value="Seattle",
                temporal_status=ClaimTemporalStatus.HISTORICAL,
                temporal_expression="March 2024",
                claim_statement="User lived in Seattle throughout January to March 2024.",
                cited_fact_ids=(f_span.id,),
            ),
            # Upgrading coarse month precision into exact date
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="location",
                value="Portland",
                temporal_status=ClaimTemporalStatus.HISTORICAL,
                temporal_expression="2024-03-15",
                cited_fact_ids=(f_march_only.id,),
            ),
            # Upgrading year-uncertain bound to a specific month
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="location",
                value="Chicago",
                temporal_status=ClaimTemporalStatus.HISTORICAL,
                temporal_expression="March 2024",
                cited_fact_ids=(f_year_uncertain.id,),
            ),
            # Adversarial case 9: valid slots, invented details in claim_statement
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="location",
                value="Portland",
                temporal_status=ClaimTemporalStatus.HISTORICAL,
                temporal_expression="March 2024",
                claim_statement="User lived in Portland as Senior Architect for $200000.",
                cited_fact_ids=(f_march_only.id,),
            ),
        )
    )
    bad_report = validator.validate(plan, bundle, bad_payload, prompt_bundle=prompt)
    assert bad_report.all_eligible_claims_rejected is True
    assert [r.reason for r in bad_report.rejected_claims] == [
        RejectionReason.PARTIAL_RANGE_OVERCLAIM,
        RejectionReason.PARTIAL_RANGE_OVERCLAIM,
        RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
        RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
        RejectionReason.UNGROUNDED_EXTRA_DETAILS,
    ]

    # Narrow claim limited strictly to the verified March 2024 slice IS accepted
    ok_payload = ProposedAnswerPayload(
        claims=(
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="location",
                value="Portland",
                temporal_status=ClaimTemporalStatus.HISTORICAL,
                temporal_expression="March 2024",
                claim_statement="User lived in Portland in March 2024.",
                cited_fact_ids=(f_march_only.id,),
            ),
        )
    )
    ok_report = validator.validate(plan, bundle, ok_payload, prompt_bundle=prompt)
    assert len(ok_report.validated_claims) == 1
    assert ok_report.validated_claims[0].value == "Portland"


# ---------------------------------------------------------------------------
# 5. Conflict Validation & Custom Registry Support
# ---------------------------------------------------------------------------


def test_validator_enforces_conflict_notice_provenance_and_rejects_settled_assertions() -> None:
    custom_registry = PredicateRegistry()
    custom_registry.register(
        PredicateSpec(
            canonical_name="workplace",
            cardinality=PredicateCardinality.SINGLE_VALUED,
            aliases=("office",),
        )
    )
    analyzer = QuestionAnalyzer(predicate_registry=custom_registry)
    preparer = EvidencePreparer()
    validator = GroundingValidator(predicate_registry=custom_registry)
    tis = TemporalIntervalService()

    plan = analyzer.analyze("Where do I work? Where do I live?", as_of=AS_OF_UTC)

    f_cur = _fact(
        subject="User",
        predicate="works_at",
        value="Acme",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    m_cur = _memory("Works at Acme.", [f_cur])

    f_c1 = _fact(subject="User", predicate="works_at", value="MiamiOffice", status=FactStatus.CONFLICTING)
    m_c1 = _memory("Office in Miami.", [f_c1])
    f_c2 = _fact(subject="User", predicate="works_at", value="AustinOffice", status=FactStatus.CONFLICTING)
    m_c2 = _memory("Office in Austin.", [f_c2])
    c_open = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="employer",
        existing_fact=FactReference.from_record(m_c1, f_c1),
        incoming_fact=FactReference.from_record(m_c2, f_c2),
        temporal_comparison=tis.compare_detailed(f_c1, f_c2),
    )

    f_live = _fact(
        subject="User",
        predicate="lives_in",
        value="Seattle",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    m_live = _memory("Lives in Seattle.", [f_live])
    f_other_1 = _fact(subject="User", predicate="lives_in", value="Rome", status=FactStatus.CONFLICTING)
    m_other_1 = _memory("Lives in Rome.", [f_other_1])
    f_other_2 = _fact(subject="User", predicate="lives_in", value="Paris", status=FactStatus.CONFLICTING)
    m_other_2 = _memory("Lives in Paris.", [f_other_2])
    c_other_sq = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="location",
        existing_fact=FactReference.from_record(m_other_1, f_other_1),
        incoming_fact=FactReference.from_record(m_other_2, f_other_2),
        temporal_comparison=tis.compare_detailed(f_other_1, f_other_2),
    )

    f_ret = _fact(
        subject="User",
        predicate="works_at",
        value="HiddenRetracted",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
    )
    m_ret = _memory("Retracted work.", [f_ret])
    c_ret = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="employer",
        existing_fact=FactReference.from_record(m_cur, f_cur),
        incoming_fact=FactReference.from_record(m_ret, f_ret),
        temporal_comparison=tis.compare_detailed(f_cur, f_ret),
    )

    bundle = preparer.prepare(
        plan,
        (
            RetrievalResult(
                query=plan.sub_queries[0].retrieval_query,
                answerability=RetrievalAnswerability.UNRESOLVED_CONTRADICTION,
                facts=(
                    _retrieved_item(
                        f_cur, m_cur, canonical_predicate="employer",
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                    ),
                    _retrieved_item(
                        f_c1, m_c1, canonical_predicate="employer",
                        classification=FactTemporalClassification.CONFLICTING_UNRESOLVED,
                        conflict_ids=(c_open.id,),
                        is_contradiction_participant=True,
                    ),
                    _retrieved_item(
                        f_c2, m_c2, canonical_predicate="employer",
                        classification=FactTemporalClassification.CONFLICTING_UNRESOLVED,
                        conflict_ids=(c_open.id,),
                        is_contradiction_participant=True,
                    ),
                ),
                retracted_facts=(
                    _retrieved_item(
                        f_ret, m_ret, canonical_predicate="employer",
                        classification=FactTemporalClassification.RETRACTED,
                        conflict_ids=(c_ret.id,),
                        is_contradiction_participant=True,
                    ),
                ),
                conflicts=(
                    RetrievedConflictContext(conflict=c_open),
                    RetrievedConflictContext(conflict=c_ret),
                ),
            ),
            RetrievalResult(
                query=plan.sub_queries[1].retrieval_query,
                answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
                facts=(
                    _retrieved_item(
                        f_live, m_live, canonical_predicate="location",
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                    ),
                ),
                conflicts=(RetrievedConflictContext(conflict=c_other_sq),),
            ),
        ),
    )

    payload = ProposedAnswerPayload(
        claims=(
            # Adversarial case 7: asserting a conflicting fact as FACT_ASSERTION -> rejected
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.FACT_ASSERTION,
                subject="User",
                predicate="employer",
                value="MiamiOffice",
                temporal_status=ClaimTemporalStatus.CURRENT,
                cited_fact_ids=(f_c1.id,),
            ),
            # Adversarial case 8a: unknown conflict UUID -> rejected
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.UNRESOLVED_CONFLICT_NOTICE,
                subject="User",
                predicate="employer",
                temporal_status=ClaimTemporalStatus.NOT_APPLICABLE,
                cited_conflict_ids=(uuid4(),),
            ),
            # Adversarial case 8b: cross-subquery conflict ID -> rejected
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.UNRESOLVED_CONFLICT_NOTICE,
                subject="User",
                predicate="location",
                temporal_status=ClaimTemporalStatus.NOT_APPLICABLE,
                cited_conflict_ids=(c_other_sq.id,),
            ),
            # Retracted-participant conflict -> rejected as RETRACTED_EVIDENCE_CITED
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.UNRESOLVED_CONFLICT_NOTICE,
                subject="User",
                predicate="employer",
                temporal_status=ClaimTemporalStatus.NOT_APPLICABLE,
                cited_conflict_ids=(c_ret.id,),
            ),
            # Conflict notice silently picking one side's value -> rejected
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.UNRESOLVED_CONFLICT_NOTICE,
                subject="User",
                predicate="employer",
                value="MiamiOffice",
                temporal_status=ClaimTemporalStatus.NOT_APPLICABLE,
                cited_conflict_ids=(c_open.id,),
            ),
            # Valid neutral conflict notice -> ACCEPTED
            ProposedClaim(
                sub_question_index=0,
                claim_kind=ClaimKind.UNRESOLVED_CONFLICT_NOTICE,
                subject="User",
                predicate="employer",
                temporal_status=ClaimTemporalStatus.NOT_APPLICABLE,
                cited_conflict_ids=(c_open.id,),
                cited_fact_ids=(f_c1.id, f_c2.id),
            ),
        )
    )
    report = validator.validate(plan, bundle, payload)
    assert len(report.validated_claims) == 1
    assert report.validated_claims[0].claim_kind is ClaimKind.UNRESOLVED_CONFLICT_NOTICE
    assert report.validated_claims[0].cited_conflict_ids == (c_open.id,)
    assert [r.reason for r in report.rejected_claims] == [
        RejectionReason.CONFLICTING_FACT_ASSERTED,
        RejectionReason.UNKNOWN_EVIDENCE_ID,
        RejectionReason.CROSS_SUBQUERY_CITATION,
        RejectionReason.RETRACTED_EVIDENCE_CITED,
        RejectionReason.CONFLICTING_FACT_ASSERTED,
    ]


# ---------------------------------------------------------------------------
# 6. Stage 7.2.2 Audit Remediation Regressions
# ---------------------------------------------------------------------------


def test_validator_range_delimiters_residual_tokens_and_full_vs_partial_coverage() -> None:
    analyzer = QuestionAnalyzer()
    preparer = EvidencePreparer()
    builder = PromptBuilder()
    validator = GroundingValidator()

    f_span = _fact(
        subject="User",
        predicate="lives_in",
        value="Seattle",
        status=FactStatus.EXPIRED,
        temporal_start=_month_bound(2024, 1, "January 2024", full_unit=True),
        temporal_end=_month_bound(2024, 5, "May 2024", full_unit=True),
        is_ongoing=False,
    )
    f_march = _fact(
        subject="User",
        predicate="lives_in",
        value="Portland",
        status=FactStatus.EXPIRED,
        temporal_start=_month_bound(2024, 3, "March 2024", full_unit=True),
        temporal_end=_month_bound(2024, 3, "March 2024", full_unit=True),
        is_ongoing=False,
    )
    mem = _memory("Seattle Jan-May 2024; Portland Mar 2024.", [f_span, f_march])

    # 1. Partial coverage ("between January and March 2024" -> constrained only to March 2024)
    p_partial = analyzer.analyze("Where did I live between January and March 2024?", as_of=AS_OF_UTC)
    b_partial = preparer.prepare(
        p_partial,
        (
            RetrievalResult(
                query=p_partial.sub_queries[0].retrieval_query,
                answerability=RetrievalAnswerability.SUPPORTED_HISTORICAL,
                facts=(
                    _retrieved_item(
                        f_span, mem, canonical_predicate="location",
                        classification=FactTemporalClassification.HISTORICAL,
                    ),
                ),
            ),
        ),
    )
    pr_partial = builder.build(p_partial, b_partial)
    assert pr_partial.partial_temporal_gaps

    partial_overclaims = (
        "January through March 2024",
        "January until March 2024",
        "January till March 2024",
        "January to March 2024",
        "January and March 2024",
        "February through March 2024",
        "March 2024 through May 2024",
        "January–March 2024",
        "January - March 2024",
    )
    for texpr in partial_overclaims:
        rep = validator.validate(
            p_partial,
            b_partial,
            ProposedAnswerPayload(
                claims=(
                    ProposedClaim(
                        sub_question_index=0,
                        claim_kind=ClaimKind.FACT_ASSERTION,
                        subject="User",
                        predicate="location",
                        value="Seattle",
                        temporal_status=ClaimTemporalStatus.HISTORICAL,
                        temporal_expression=texpr,
                        cited_fact_ids=(f_span.id,),
                    ),
                )
            ),
            prompt_bundle=pr_partial,
        )
        assert not rep.validated_claims, f"{texpr!r} should be rejected on partial coverage"
        assert rep.rejected_claims[0].reason is RejectionReason.PARTIAL_RANGE_OVERCLAIM

    # Statement-level range overclaim on partial coverage is also rejected
    rep_stmt_overclaim = validator.validate(
        p_partial,
        b_partial,
        ProposedAnswerPayload(
            claims=(
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="User",
                    predicate="location",
                    value="Seattle",
                    temporal_status=ClaimTemporalStatus.HISTORICAL,
                    temporal_expression="March 2024",
                    claim_statement="User lived in Seattle January through March 2024.",
                    cited_fact_ids=(f_span.id,),
                ),
            )
        ),
        prompt_bundle=pr_partial,
    )
    assert rep_stmt_overclaim.rejected_claims[0].reason is RejectionReason.PARTIAL_RANGE_OVERCLAIM

    # 2. Single-month evidence (March 2024 only): rejects wider spans and residual tokens
    p_mar = analyzer.analyze("Where did I live in March 2024?", as_of=AS_OF_UTC)
    b_mar = preparer.prepare(
        p_mar,
        (
            RetrievalResult(
                query=p_mar.sub_queries[0].retrieval_query,
                answerability=RetrievalAnswerability.SUPPORTED_HISTORICAL,
                facts=(
                    _retrieved_item(
                        f_march, mem, canonical_predicate="location",
                        classification=FactTemporalClassification.HISTORICAL,
                    ),
                ),
            ),
        ),
    )
    for bad_expr in (
        "January through March 2024",
        "February through March 2024",
        "January–March 2024",
        "January - March 2024",
        "March 2024 through May 2024",
        "March 2024 until December 2025",
        "March 2024 every weekend",
        "before March 2024",
        "March through January 2024",
        "January and March 2024",
    ):
        rep = validator.validate(
            p_mar,
            b_mar,
            ProposedAnswerPayload(
                claims=(
                    ProposedClaim(
                        sub_question_index=0,
                        claim_kind=ClaimKind.FACT_ASSERTION,
                        subject="User",
                        predicate="location",
                        value="Portland",
                        temporal_status=ClaimTemporalStatus.HISTORICAL,
                        temporal_expression=bad_expr,
                        cited_fact_ids=(f_march.id,),
                    ),
                )
            ),
        )
        assert not rep.validated_claims, f"{bad_expr!r} should be rejected on March-only evidence"
        assert rep.rejected_claims[0].reason is RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL

    # Genuine single-month claim with ordinary modal wording ("may") still passes
    rep_mar_ok = validator.validate(
        p_mar,
        b_mar,
        ProposedAnswerPayload(
            claims=(
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="User",
                    predicate="location",
                    value="Portland",
                    temporal_status=ClaimTemporalStatus.HISTORICAL,
                    temporal_expression="March 2024",
                    claim_statement="You may have lived in Portland in March 2024.",
                    cited_fact_ids=(f_march.id,),
                ),
            )
        ),
    )
    assert len(rep_mar_ok.validated_claims) == 1

    # 3. Full coverage ("between January 2024 and March 2024"): valid contiguous Jan-Mar ranges pass
    p_full = analyzer.analyze("Where did I live between January 2024 and March 2024?", as_of=AS_OF_UTC)
    b_full = preparer.prepare(
        p_full,
        (
            RetrievalResult(
                query=p_full.sub_queries[0].retrieval_query,
                answerability=RetrievalAnswerability.SUPPORTED_HISTORICAL,
                facts=(
                    _retrieved_item(
                        f_span, mem, canonical_predicate="location",
                        classification=FactTemporalClassification.HISTORICAL,
                    ),
                ),
            ),
        ),
    )
    pr_full = builder.build(p_full, b_full)
    assert not pr_full.partial_temporal_gaps
    for ok_range in (
        "January through March 2024",
        "January until March 2024",
        "January till March 2024",
        "January to March 2024",
        "January–March 2024",
        "January - March 2024",
        "March 2024 through May 2024",
    ):
        rep_full = validator.validate(
            p_full,
            b_full,
            ProposedAnswerPayload(
                claims=(
                    ProposedClaim(
                        sub_question_index=0,
                        claim_kind=ClaimKind.FACT_ASSERTION,
                        subject="User",
                        predicate="location",
                        value="Seattle",
                        temporal_status=ClaimTemporalStatus.HISTORICAL,
                        temporal_expression=ok_range,
                        cited_fact_ids=(f_span.id,),
                    ),
                )
            ),
            prompt_bundle=pr_full,
        )
        assert len(rep_full.validated_claims) == 1, f"{ok_range!r} should pass when fully covered"

    # Ambiguous "January and March 2024" & reversed ranges still fail conservatively even with full span
    for amb_expr in ("January and March 2024", "March through January 2024"):
        rep_amb = validator.validate(
            p_full,
            b_full,
            ProposedAnswerPayload(
                claims=(
                    ProposedClaim(
                        sub_question_index=0,
                        claim_kind=ClaimKind.FACT_ASSERTION,
                        subject="User",
                        predicate="location",
                        value="Seattle",
                        temporal_status=ClaimTemporalStatus.HISTORICAL,
                        temporal_expression=amb_expr,
                        cited_fact_ids=(f_span.id,),
                    ),
                )
            ),
            prompt_bundle=pr_full,
        )
        assert not rep_amb.validated_claims
        assert rep_amb.rejected_claims[0].reason is RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL


def test_validator_enforces_subquery_relevance_hints_and_conflict_participants() -> None:
    analyzer = QuestionAnalyzer()
    preparer = EvidencePreparer()
    validator = GroundingValidator()
    tis = TemporalIntervalService()

    f_alice = _fact(
        subject="Alice",
        predicate="employed_at",
        value="Acme",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    f_bob_loc = _fact(
        subject="Bob",
        predicate="lives_in",
        value="Miami",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    f_bob_work = _fact(
        subject="Bob",
        predicate="works_at",
        value="Beta",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    f_user_work = _fact(
        subject="User",
        predicate="works_at",
        value="Acme",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    f_bob_c1 = _fact(subject="Bob", predicate="works_at", value="Beta", status=FactStatus.CONFLICTING)
    f_bob_c2 = _fact(subject="Bob", predicate="works_at", value="Gamma", status=FactStatus.CONFLICTING)
    mem = _memory("Mixed Alice, Bob, User facts.", [f_alice, f_bob_loc, f_bob_work, f_user_work, f_bob_c1, f_bob_c2])
    c_bob = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="Bob",
        predicate="employer",
        existing_fact=FactReference.from_record(mem, f_bob_c1),
        incoming_fact=FactReference.from_record(mem, f_bob_c2),
        temporal_comparison=tis.compare_detailed(f_bob_c1, f_bob_c2),
    )

    # 1. "Where does Alice work?": Bob's location & Bob's employer & Bob's conflict rejected; Alice + alias accepted
    p_alice = analyzer.analyze("Where does Alice work?", as_of=AS_OF_UTC)
    b_alice = preparer.prepare(
        p_alice,
        (
            RetrievalResult(
                query=p_alice.sub_queries[0].retrieval_query,
                answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
                facts=(
                    _retrieved_item(
                        f_alice, mem, canonical_predicate="employer",
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                    ),
                    _retrieved_item(
                        f_bob_loc, mem, canonical_predicate="location",
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                    ),
                    _retrieved_item(
                        f_bob_work, mem, canonical_predicate="employer",
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                    ),
                ),
                conflicts=(RetrievedConflictContext(conflict=c_bob),),
            ),
        ),
    )

    rep_alice = validator.validate(
        p_alice,
        b_alice,
        ProposedAnswerPayload(
            claims=(
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="Bob",
                    predicate="location",
                    value="Miami",
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    cited_fact_ids=(f_bob_loc.id,),
                ),
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="Bob",
                    predicate="employer",
                    value="Beta",
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    cited_fact_ids=(f_bob_work.id,),
                ),
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.UNRESOLVED_CONFLICT_NOTICE,
                    subject="Bob",
                    predicate="employer",
                    temporal_status=ClaimTemporalStatus.NOT_APPLICABLE,
                    cited_conflict_ids=(c_bob.id,),
                ),
                # Predicate alias ("employed_at") via registry -> accepted
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="Alice",
                    predicate="employed_at",
                    value="Acme",
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    cited_fact_ids=(f_alice.id,),
                ),
            )
        ),
    )
    assert len(rep_alice.validated_claims) == 1
    assert rep_alice.validated_claims[0].subject == "Alice"
    assert [r.reason for r in rep_alice.rejected_claims] == [
        RejectionReason.UNSUPPORTED_SUBJECT_OR_PREDICATE,
        RejectionReason.UNSUPPORTED_SUBJECT_OR_PREDICATE,
        RejectionReason.UNSUPPORTED_SUBJECT_OR_PREDICATE,
    ]

    # 2. User-subject & value-entity fallback & generic queries remain valid
    for question, fact_obj, cpred in (
        ("Where do I work?", f_user_work, "employer"),
        ("Who works at Acme?", f_alice, "employer"),
        ("What happened in 2024?", f_bob_loc, "location"),
    ):
        plan = analyzer.analyze(question, as_of=AS_OF_UTC)
        bundle = preparer.prepare(
            plan,
            (
                RetrievalResult(
                    query=plan.sub_queries[0].retrieval_query,
                    answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
                    facts=(
                        _retrieved_item(
                            fact_obj, mem, canonical_predicate=cpred,
                            classification=FactTemporalClassification.CURRENT_ACTIVE,
                        ),
                    ),
                ),
            ),
        )
        rep = validator.validate(
            plan,
            bundle,
            ProposedAnswerPayload(
                claims=(
                    ProposedClaim(
                        sub_question_index=0,
                        claim_kind=ClaimKind.FACT_ASSERTION,
                        subject=fact_obj.subject,
                        predicate=cpred,
                        value=fact_obj.value,
                        temporal_status=ClaimTemporalStatus.CURRENT,
                        cited_fact_ids=(fact_obj.id,),
                    ),
                )
            ),
        )
        assert len(rep.validated_claims) == 1, f"Valid query {question!r} should pass"

    # 3. Legitimate multi-part query preserves distinct subjects per subquery
    p_multi = analyzer.analyze("Where does Alice work? Where does Bob live?", as_of=AS_OF_UTC)
    b_multi = preparer.prepare(
        p_multi,
        (
            RetrievalResult(
                query=p_multi.sub_queries[0].retrieval_query,
                answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
                facts=(
                    _retrieved_item(
                        f_alice, mem, canonical_predicate="employer",
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                    ),
                ),
            ),
            RetrievalResult(
                query=p_multi.sub_queries[1].retrieval_query,
                answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
                facts=(
                    _retrieved_item(
                        f_bob_loc, mem, canonical_predicate="location",
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                    ),
                ),
            ),
        ),
    )
    rep_multi = validator.validate(
        p_multi,
        b_multi,
        ProposedAnswerPayload(
            claims=(
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="Alice",
                    predicate="employer",
                    value="Acme",
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    cited_fact_ids=(f_alice.id,),
                ),
                ProposedClaim(
                    sub_question_index=1,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="Bob",
                    predicate="location",
                    value="Miami",
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    cited_fact_ids=(f_bob_loc.id,),
                ),
            )
        ),
    )
    assert len(rep_multi.validated_claims) == 2


def test_validator_minor_negation_and_one_sided_conflict_statement_guards() -> None:
    analyzer = QuestionAnalyzer()
    preparer = EvidencePreparer()
    validator = GroundingValidator()
    tis = TemporalIntervalService()

    plan = analyzer.analyze("Where do I work?", as_of=AS_OF_UTC)
    f_cur = _fact(
        subject="User",
        predicate="works_at",
        value="Acme",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    f_c1 = _fact(subject="User", predicate="works_at", value="MiamiOffice", status=FactStatus.CONFLICTING)
    f_c2 = _fact(subject="User", predicate="works_at", value="AustinOffice", status=FactStatus.CONFLICTING)
    mem = _memory("Work and conflicts.", [f_cur, f_c1, f_c2])
    c_open = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="employer",
        existing_fact=FactReference.from_record(mem, f_c1),
        incoming_fact=FactReference.from_record(mem, f_c2),
        temporal_comparison=tis.compare_detailed(f_c1, f_c2),
    )
    bundle = preparer.prepare(
        plan,
        (
            RetrievalResult(
                query=plan.sub_queries[0].retrieval_query,
                answerability=RetrievalAnswerability.UNRESOLVED_CONTRADICTION,
                facts=(
                    _retrieved_item(
                        f_cur, mem, canonical_predicate="employer",
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                    ),
                    _retrieved_item(
                        f_c1, mem, canonical_predicate="employer",
                        classification=FactTemporalClassification.CONFLICTING_UNRESOLVED,
                        conflict_ids=(c_open.id,),
                        is_contradiction_participant=True,
                    ),
                    _retrieved_item(
                        f_c2, mem, canonical_predicate="employer",
                        classification=FactTemporalClassification.CONFLICTING_UNRESOLVED,
                        conflict_ids=(c_open.id,),
                        is_contradiction_participant=True,
                    ),
                ),
                conflicts=(RetrievedConflictContext(conflict=c_open),),
            ),
        ),
    )

    rep = validator.validate(
        plan,
        bundle,
        ProposedAnswerPayload(
            claims=(
                # Negated claim_statement rejected
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="User",
                    predicate="employer",
                    value="Acme",
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    claim_statement="User is not at Acme.",
                    cited_fact_ids=(f_cur.id,),
                ),
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="User",
                    predicate="employer",
                    value="Acme",
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    claim_statement="User has no employer Acme.",
                    cited_fact_ids=(f_cur.id,),
                ),
                # One-sided conflict claim_statement rejected
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.UNRESOLVED_CONFLICT_NOTICE,
                    subject="User",
                    predicate="employer",
                    temporal_status=ClaimTemporalStatus.NOT_APPLICABLE,
                    claim_statement="User works at MiamiOffice.",
                    cited_conflict_ids=(c_open.id,),
                ),
                # Neutral conflict claim_statement disclosing both sides passes
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.UNRESOLVED_CONFLICT_NOTICE,
                    subject="User",
                    predicate="employer",
                    temporal_status=ClaimTemporalStatus.NOT_APPLICABLE,
                    claim_statement="Conflicts between MiamiOffice and AustinOffice remain unresolved.",
                    cited_conflict_ids=(c_open.id,),
                ),
            )
        ),
    )
    assert len(rep.validated_claims) == 1
    assert [r.reason for r in rep.rejected_claims] == [
        RejectionReason.UNGROUNDED_EXTRA_DETAILS,
        RejectionReason.UNGROUNDED_EXTRA_DETAILS,
        RejectionReason.CONFLICTING_FACT_ASSERTED,
    ]
