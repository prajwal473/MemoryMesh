"""Offline integration tests for Stage 7.2.3 MemoryIntelligenceService."""

import calendar
from collections.abc import Callable
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from typing import Any
from uuid import uuid4

import pytest

from app.conflict.registry import PredicateCardinality, PredicateRegistry, PredicateSpec
from app.core.config import StorageConfig
from app.intelligence import (
    AnswerGenerationRequest,
    AnswerProviderAuthError,
    AnswerProviderConfigError,
    AnswerProviderNetworkError,
    AnswerProviderRateLimitError,
    AnswerProviderResponseError,
    AnswerProviderServerError,
    AnswerProviderTimeoutError,
    ClaimKind,
    ClaimTemporalStatus,
    ConversationContext,
    ConversationTurn,
    GroundedAnswerStatus,
    GroundingValidator,
    MemoryIntelligenceService,
    ProposedAnswerPayload,
    ProposedClaim,
    RejectionReason,
    RetrievalServiceProtocol,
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
    TemporalBound,
    TemporalPrecision,
)
from app.retrieval import (
    FactTemporalClassification,
    MemoryRetrievalService,
    RetrievalAnswerability,
    RetrievalQuery,
    RetrievalResult,
    RetrievedConflictContext,
    RetrievedFactItem,
    ScoreBreakdown,
)
from app.storage.unit_of_work import SQLiteDatabase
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
        confidence=0.95,
        evidence=evidence or f"{subject} {predicate} {value}",
    )


def _memory(
    text: str,
    facts: list[ExtractedFact],
    *,
    created_at: datetime = AS_OF_UTC,
) -> MemoryRecord:
    return MemoryRecord(
        id=uuid4(),
        original_text=text,
        created_at=created_at,
        source=MemorySource.USER_INPUT,
        extraction_status=ExtractionStatus.COMPLETED,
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


def _month_bound(year: int, month: int, raw: str) -> TemporalBound:
    last_day = calendar.monthrange(year, month)[1]
    return TemporalBound(
        raw_expression=raw,
        precision=TemporalPrecision.MONTH,
        earliest=datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc),
        latest=datetime(year, month, last_day, 23, 59, 59, 999999, tzinfo=timezone.utc),
        covers_full_unit=True,
    )


class _FakeRetrievalService:
    """Deterministic fake satisfying RetrievalServiceProtocol using real RetrievalQuery keys."""

    def __init__(
        self,
        responder: Callable[[RetrievalQuery], RetrievalResult],
    ) -> None:
        self._responder = responder
        self.queries: list[RetrievalQuery] = []

    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        self.queries.append(query)
        return self._responder(query)


class _FakeAnswerGenerator:
    """Offline fake AnswerGeneratorProtocol recording requests and returning responses or errors."""

    provider_name = "fake_gemini"
    model_name = "gemini-fake"

    def __init__(
        self,
        *,
        handler: Callable[[AnswerGenerationRequest], Any] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._handler = handler
        self._error = error
        self.requests: list[AnswerGenerationRequest] = []

    def generate(self, request: AnswerGenerationRequest) -> ProposedAnswerPayload:
        self.requests.append(request)
        if self._error is not None:
            raise self._error
        assert self._handler is not None
        return self._handler(request)


class _SpyFactory:
    def __init__(self, target: Any) -> None:
        self._target = target
        self.calls = 0

    def __call__(self) -> Any:
        self.calls += 1
        return self._target


class _SpyValidator(GroundingValidator):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.calls = 0

    def validate(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return super().validate(*args, **kwargs)


# ---------------------------------------------------------------------------
# 1. Core End-to-End Paths: Current, Historical, Multi-Part & Follow-Ups
# ---------------------------------------------------------------------------


def test_service_current_historical_and_resolved_follow_up_with_validator_spy() -> None:
    f_cur = _fact(
        subject="User",
        predicate="works_at",
        value="Acme",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
        evidence="SENTINEL_RAW_FACT_EVIDENCE",
    )
    m_cur = _memory("SENTINEL_UNTRUSTED_MEMORY_PROSE: Works at Acme.", [f_cur])

    f_hist = _fact(
        subject="Alice",
        predicate="works_at",
        value="OldCorp",
        status=FactStatus.EXPIRED,
        temporal_start=_month_bound(2022, 1, "January 2022"),
        temporal_end=_month_bound(2022, 12, "December 2022"),
        is_ongoing=False,
    )
    m_hist = _memory("Alice worked at OldCorp in 2022.", [f_hist])

    def _retrieve(q: RetrievalQuery) -> RetrievalResult:
        if "alice" in q.subject_hints:
            return RetrievalResult(
                query=q,
                answerability=RetrievalAnswerability.SUPPORTED_HISTORICAL,
                facts=(
                    _retrieved_item(
                        f_hist, m_hist, canonical_predicate="employer",
                        classification=FactTemporalClassification.HISTORICAL,
                    ),
                ),
            )
        return RetrievalResult(
            query=q,
            answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
            facts=(
                _retrieved_item(
                    f_cur, m_cur, canonical_predicate="employer",
                    classification=FactTemporalClassification.CURRENT_ACTIVE,
                ),
            ),
        )

    fake_retrieval: RetrievalServiceProtocol = _FakeRetrievalService(_retrieve)
    fake_gen = _FakeAnswerGenerator(
        handler=lambda req: ProposedAnswerPayload(
            claims=(
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="User",
                    predicate="employer",
                    value="Acme",
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    claim_statement="User currently works at Acme.",
                    cited_fact_ids=(f_cur.id,),
                ),
            )
        )
    )
    gen_factory = _SpyFactory(fake_gen)
    spy_validator = _SpyValidator()

    service = MemoryIntelligenceService(
        retrieval_service=fake_retrieval,
        answer_generator_factory=gen_factory,
        grounding_validator=spy_validator,
    )

    # Current question
    ans_cur = service.answer_question("Where do I currently work?", as_of=AS_OF_UTC)
    assert ans_cur.status is GroundedAnswerStatus.COMPLETED
    assert ans_cur.overall_support_level is SupportLevel.SUPPORTED
    assert ans_cur.llm_calls_made == 1
    assert gen_factory.calls == 1
    assert spy_validator.calls == 1
    assert "Acme" in ans_cur.answer_text
    assert "SENTINEL_UNTRUSTED_MEMORY_PROSE" not in ans_cur.answer_text
    assert "SENTINEL_RAW_FACT_EVIDENCE" not in ans_cur.answer_text
    assert ans_cur.answer_text != "User currently works at Acme."
    assert [c.fact_id for c in ans_cur.citations] == [f_cur.id]

    # Resolved follow-up reusing ConversationContext
    ctx = ConversationContext(
        turns=(
            ConversationTurn(
                question="Where does Alice work?",
                resolved_subjects=("alice",),
                resolved_predicates=("employer",),
            ),
        )
    )
    fake_hist_gen = _FakeAnswerGenerator(
        handler=lambda req: ProposedAnswerPayload(
            claims=(
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="Alice",
                    predicate="employer",
                    value="OldCorp",
                    temporal_status=ClaimTemporalStatus.HISTORICAL,
                    cited_fact_ids=(f_hist.id,),
                ),
            )
        )
    )
    hist_service = MemoryIntelligenceService(
        retrieval_service=fake_retrieval,
        answer_generator=fake_hist_gen,
    )
    ans_fup = hist_service.answer_question("And in 2022?", context=ctx, as_of=AS_OF_UTC)
    assert ans_fup.status is GroundedAnswerStatus.COMPLETED
    assert ans_fup.plan.sub_queries[0].is_follow_up_resolved is True
    assert "follow_up_resolved_hints" in fake_hist_gen.requests[0].prompt.user_payload_json
    assert "OldCorp" in ans_fup.answer_text
    assert [c.fact_id for c in ans_fup.citations] == [f_hist.id]


# ---------------------------------------------------------------------------
# 2. Deterministic Early Exits, Lazy Gemini Non-Init, Mixed & Retraction Isolation
# ---------------------------------------------------------------------------


def test_service_deterministic_paths_never_initialize_gemini() -> None:
    f_cur = _fact(
        subject="User",
        predicate="works_at",
        value="Acme",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    m_cur = _memory("Works at Acme.", [f_cur])
    f_tent = _fact(subject="User", predicate="hobby", value="Sailing", status=FactStatus.TENTATIVE)
    m_tent = _memory("Might sail.", [f_tent])

    def _retrieve(q: RetrievalQuery) -> RetrievalResult:
        if "hobby" in q.predicate_hints:
            return RetrievalResult(
                query=q,
                answerability=RetrievalAnswerability.INSUFFICIENT_EVIDENCE,
                facts=(
                    _retrieved_item(
                        f_tent, m_tent, canonical_predicate="hobby",
                        classification=FactTemporalClassification.TENTATIVE,
                    ),
                ),
            )
        if "employer" in q.predicate_hints:
            return RetrievalResult(
                query=q,
                answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
                facts=(
                    _retrieved_item(
                        f_cur, m_cur, canonical_predicate="employer",
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                    ),
                ),
            )
        return RetrievalResult(
            query=q,
            answerability=RetrievalAnswerability.INSUFFICIENT_EVIDENCE,
        )

    fake_retrieval = _FakeRetrievalService(_retrieve)
    bomb_factory = _SpyFactory(
        _FakeAnswerGenerator(error=RuntimeError("Factory must NOT be called"))
    )
    service = MemoryIntelligenceService(
        retrieval_service=fake_retrieval,
        answer_generator_factory=bomb_factory,
    )

    # Empty evidence
    ans_empty = service.answer_question("What is my favorite color?", as_of=AS_OF_UTC)
    assert ans_empty.status is GroundedAnswerStatus.COMPLETED_DETERMINISTIC
    assert ans_empty.overall_support_level is SupportLevel.UNSUPPORTED
    assert ans_empty.llm_calls_made == 0
    assert bomb_factory.calls == 0

    # No eligible subqueries (tentative-only)
    ans_tent = service.answer_question("What are my hobbies?", as_of=AS_OF_UTC)
    assert ans_tent.status is GroundedAnswerStatus.COMPLETED_DETERMINISTIC
    assert ans_tent.overall_support_level is SupportLevel.PARTIALLY_SUPPORTED
    assert ans_tent.llm_calls_made == 0
    assert bomb_factory.calls == 0

    # Ambiguous follow-up
    ans_amb = service.answer_question("And in 2023?", as_of=AS_OF_UTC)
    assert ans_amb.status is GroundedAnswerStatus.COMPLETED_DETERMINISTIC
    assert ans_amb.overall_support_level is SupportLevel.UNSUPPORTED
    assert ans_amb.plan.is_ambiguous_follow_up is True
    assert ans_amb.llm_calls_made == 0
    assert bomb_factory.calls == 0

    # Explicit use_llm=False even when confirmed evidence exists
    ans_no_llm = service.answer_question("Where do I work?", use_llm=False, as_of=AS_OF_UTC)
    assert ans_no_llm.status is GroundedAnswerStatus.COMPLETED_DETERMINISTIC
    assert ans_no_llm.overall_support_level is SupportLevel.SUPPORTED
    assert "Acme" in ans_no_llm.answer_text
    assert ans_no_llm.llm_calls_made == 0
    assert bomb_factory.calls == 0


def test_service_mixed_subqueries_conflicts_retraction_and_partial_coverage() -> None:
    tis = TemporalIntervalService()
    f_cur = _fact(
        subject="User",
        predicate="works_at",
        value="Acme",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    m_cur = _memory("Works at Acme.", [f_cur])

    f_mar = _fact(
        subject="User",
        predicate="lives_in",
        value="Portland",
        status=FactStatus.EXPIRED,
        temporal_start=_month_bound(2024, 3, "March 2024"),
        temporal_end=_month_bound(2024, 3, "March 2024"),
        is_ongoing=False,
    )
    m_mar = _memory("Portland March 2024.", [f_mar])

    f_c1 = _fact(subject="User", predicate="role", value="Staff", status=FactStatus.CONFLICTING)
    f_c2 = _fact(subject="User", predicate="role", value="Principal", status=FactStatus.CONFLICTING)
    m_conf = _memory("Conflicting roles.", [f_c1, f_c2])
    c_open = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="role",
        existing_fact=FactReference.from_record(m_conf, f_c1),
        incoming_fact=FactReference.from_record(m_conf, f_c2),
        temporal_comparison=tis.compare_detailed(f_c1, f_c2),
    )

    f_ret = _fact(
        subject="User",
        predicate="works_at",
        value="SecretRetractedCorp",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
        evidence="Retracted secret.",
    )
    m_ret = _memory("Retracted SecretRetractedCorp.", [f_ret])
    c_ret = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="employer",
        existing_fact=FactReference.from_record(m_cur, f_cur),
        incoming_fact=FactReference.from_record(m_ret, f_ret),
        temporal_comparison=tis.compare_detailed(f_cur, f_ret),
    )

    def _retrieve(q: RetrievalQuery) -> RetrievalResult:
        if "employer" in q.predicate_hints:
            return RetrievalResult(
                query=q,
                answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
                facts=(
                    _retrieved_item(
                        f_cur, m_cur, canonical_predicate="employer",
                        classification=FactTemporalClassification.CURRENT_ACTIVE,
                        conflict_ids=(c_ret.id,),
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
                conflicts=(RetrievedConflictContext(conflict=c_ret),),
            )
        if "location" in q.predicate_hints:
            return RetrievalResult(
                query=q,
                answerability=RetrievalAnswerability.SUPPORTED_HISTORICAL,
                facts=(
                    _retrieved_item(
                        f_mar, m_mar, canonical_predicate="location",
                        classification=FactTemporalClassification.HISTORICAL,
                    ),
                ),
            )
        return RetrievalResult(
            query=q,
            answerability=RetrievalAnswerability.UNRESOLVED_CONTRADICTION,
            facts=(
                _retrieved_item(
                    f_c1, m_conf, canonical_predicate="role",
                    classification=FactTemporalClassification.CONFLICTING_UNRESOLVED,
                    conflict_ids=(c_open.id,),
                    is_contradiction_participant=True,
                ),
                _retrieved_item(
                    f_c2, m_conf, canonical_predicate="role",
                    classification=FactTemporalClassification.CONFLICTING_UNRESOLVED,
                    conflict_ids=(c_open.id,),
                    is_contradiction_participant=True,
                ),
            ),
            conflicts=(RetrievedConflictContext(conflict=c_open),),
        )

    fake_retrieval = _FakeRetrievalService(_retrieve)

    # Multi-part: sq0 eligible (work), sq1 eligible with partial range (Jan-Mar 2024), sq2 deterministic conflict (role)
    fake_gen = _FakeAnswerGenerator(
        handler=lambda req: ProposedAnswerPayload(
            claims=(
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="User",
                    predicate="employer",
                    value="Acme",
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    cited_fact_ids=(f_cur.id,),
                ),
                ProposedClaim(
                    sub_question_index=1,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="User",
                    predicate="location",
                    value="Portland",
                    temporal_status=ClaimTemporalStatus.HISTORICAL,
                    temporal_expression="March 2024",
                    cited_fact_ids=(f_mar.id,),
                ),
            )
        )
    )
    service = MemoryIntelligenceService(
        retrieval_service=fake_retrieval,
        answer_generator=fake_gen,
    )
    ans = service.answer_question(
        "Where do I work? Where did I live between January and March 2024? What is my role?",
        as_of=AS_OF_UTC,
    )
    assert ans.status is GroundedAnswerStatus.COMPLETED
    # Only eligible subqueries 0 and 1 enter prompt; deterministic conflict subquery 2 is excluded from LLM prompt
    assert fake_gen.requests[0].prompt.eligible_subquery_indices == (0, 1)
    assert "SecretRetractedCorp" not in fake_gen.requests[0].prompt.user_payload_json
    assert str(c_ret.id) not in fake_gen.requests[0].prompt.user_payload_json

    sq0, sq1, sq2 = ans.subquery_answers
    assert sq0.support_level is SupportLevel.SUPPORTED
    assert sq0.open_conflicts == ()
    assert sq1.support_level is SupportLevel.PARTIALLY_SUPPORTED
    assert sq1.partial_temporal_gap is not None
    assert "Temporal coverage caveat" in sq1.summary_text
    assert sq2.support_level is SupportLevel.UNRESOLVED_CONFLICT
    assert [c.conflict_id for c in sq2.open_conflicts] == [c_open.id]
    assert "SecretRetractedCorp" not in ans.answer_text
    assert {c.fact_id for c in ans.citations} == {f_cur.id, f_mar.id, f_c1.id, f_c2.id}

    # Validator non-bypass check: all claims rejected (incl. overclaim) -> ALL_ELIGIBLE_CLAIMS_REJECTED
    bad_gen = _FakeAnswerGenerator(
        handler=lambda req: ProposedAnswerPayload(
            claims=(
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="User",
                    predicate="employer",
                    value="HallucinatedCo",
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    cited_fact_ids=(f_cur.id,),
                ),
                ProposedClaim(
                    sub_question_index=1,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="User",
                    predicate="location",
                    value="Portland",
                    temporal_status=ClaimTemporalStatus.HISTORICAL,
                    temporal_expression="January through March 2024",
                    cited_fact_ids=(f_mar.id,),
                ),
            )
        )
    )
    bad_service = MemoryIntelligenceService(
        retrieval_service=fake_retrieval,
        answer_generator=bad_gen,
    )
    bad_ans = bad_service.answer_question(
        "Where do I work? Where did I live between January and March 2024?",
        as_of=AS_OF_UTC,
    )
    assert bad_ans.status is GroundedAnswerStatus.ALL_ELIGIBLE_CLAIMS_REJECTED
    assert bad_ans.overall_support_level is SupportLevel.UNSUPPORTED
    assert [r.reason for r in bad_ans.rejected_claims] == [
        RejectionReason.UNSUPPORTED_VALUE,
        RejectionReason.PARTIAL_RANGE_OVERCLAIM,
    ]
    assert "HallucinatedCo" not in bad_ans.answer_text


# ---------------------------------------------------------------------------
# 3. Provider Errors, Malformed Outputs, Exception Boundaries & Registry DI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "expected_code"),
    [
        (AnswerProviderTimeoutError("AIzaSySecret1234567890 timed out"), "PROVIDER_TIMEOUT"),
        (AnswerProviderAuthError("invalid key custom-secret"), "PROVIDER_AUTH_ERROR"),
        (AnswerProviderConfigError("missing GEMINI_MODEL"), "PROVIDER_CONFIG_ERROR"),
        (AnswerProviderRateLimitError("429 quota exceeded"), "PROVIDER_RATE_LIMIT"),
        (AnswerProviderServerError("503 unavailable"), "PROVIDER_SERVER_ERROR"),
        (AnswerProviderNetworkError("connection reset"), "PROVIDER_NETWORK_ERROR"),
        (AnswerProviderResponseError("bad json payload"), "PROVIDER_RESPONSE_ERROR"),
    ],
)
def test_service_provider_failure_fallback_maps_safe_error_codes(
    error: Exception,
    expected_code: str,
) -> None:
    f_cur = _fact(
        subject="User",
        predicate="works_at",
        value="Acme",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    m_cur = _memory("Works at Acme.", [f_cur])
    fake_ret = _FakeRetrievalService(
        lambda q: RetrievalResult(
            query=q,
            answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
            facts=(
                _retrieved_item(
                    f_cur, m_cur, canonical_predicate="employer",
                    classification=FactTemporalClassification.CURRENT_ACTIVE,
                ),
            ),
        )
    )
    service = MemoryIntelligenceService(
        retrieval_service=fake_ret,
        answer_generator=_FakeAnswerGenerator(error=error),
    )

    ans = service.answer_question("Where do I work?", as_of=AS_OF_UTC)
    assert ans.status is GroundedAnswerStatus.DEGRADED_PROVIDER_FALLBACK
    assert ans.overall_support_level is SupportLevel.SUPPORTED
    assert ans.llm_calls_made == 1
    assert ans.provider_metadata is not None
    assert ans.provider_metadata.used_fallback is True
    assert ans.provider_metadata.error_code == expected_code
    assert "AIzaSySecret1234567890" not in ans.answer_text
    assert "custom-secret" not in ans.answer_text
    assert all("AIzaSy" not in w and "custom-secret" not in w for w in ans.warnings)
    assert "Acme" in ans.answer_text
    assert [c.fact_id for c in ans.citations] == [f_cur.id]


def test_service_wrong_provider_return_type_fallback_and_non_swallowed_errors() -> None:
    f_cur = _fact(
        subject="User",
        predicate="works_at",
        value="Acme",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    m_cur = _memory("Works at Acme.", [f_cur])
    fake_ret = _FakeRetrievalService(
        lambda q: RetrievalResult(
            query=q,
            answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
            facts=(
                _retrieved_item(
                    f_cur, m_cur, canonical_predicate="employer",
                    classification=FactTemporalClassification.CURRENT_ACTIVE,
                ),
            ),
        )
    )

    # Wrong return type -> treated as AnswerProviderResponseError fallback
    bad_type_service = MemoryIntelligenceService(
        retrieval_service=fake_ret,
        answer_generator=_FakeAnswerGenerator(handler=lambda req: {"claims": []}),
    )
    ans = bad_type_service.answer_question("Where do I work?", as_of=AS_OF_UTC)
    assert ans.status is GroundedAnswerStatus.DEGRADED_PROVIDER_FALLBACK
    assert ans.provider_metadata is not None
    assert ans.provider_metadata.error_code == "PROVIDER_RESPONSE_ERROR"

    # fallback_on_provider_error=False propagates typed AnswerProviderTimeoutError
    timeout_service = MemoryIntelligenceService(
        retrieval_service=fake_ret,
        answer_generator=_FakeAnswerGenerator(error=AnswerProviderTimeoutError("timed out")),
    )
    with pytest.raises(AnswerProviderTimeoutError):
        timeout_service.answer_question(
            "Where do I work?",
            as_of=AS_OF_UTC,
            fallback_on_provider_error=False,
        )

    # Empty question & invalid context propagate cleanly without being swallowed
    with pytest.raises(ValueError):
        timeout_service.answer_question("   ")
    with pytest.raises(TypeError):
        timeout_service.answer_question("Where do I work?", context="bad-context")  # type: ignore[arg-type]

    # Retrieval failure must NOT be caught by provider fallback
    broken_ret_service = MemoryIntelligenceService(
        retrieval_service=_FakeRetrievalService(
            lambda q: (_ for _ in ()).throw(RuntimeError("DB down"))
        ),
        answer_generator=_FakeAnswerGenerator(handler=lambda req: ProposedAnswerPayload()),
    )
    with pytest.raises(RuntimeError, match="DB down"):
        broken_ret_service.answer_question("Where do I work?", as_of=AS_OF_UTC)


def test_service_custom_predicate_registry_and_zero_db_writes(tmp_path: Path) -> None:
    custom_registry = PredicateRegistry()
    custom_registry.register(
        PredicateSpec(
            canonical_name="workplace",
            cardinality=PredicateCardinality.SINGLE_VALUED,
            aliases=("headquarters",),
        )
    )

    db_path = tmp_path / "readonly_verify.db"
    db = SQLiteDatabase(StorageConfig(database_path=db_path))
    db.initialize()

    f_wp = _fact(
        subject="User",
        predicate="headquarters",
        value="Zurich",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    mem = _memory("User headquarters is Zurich.", [f_wp])
    with db.unit_of_work() as uow:
        uow.memories.add(mem)
        uow.commit()

    def _snapshot_counts() -> dict[str, int]:
        with sqlite3.connect(db_path) as conn:
            return {
                tbl: conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                for tbl in ("memories", "facts", "conflicts", "resolution_decisions", "fact_status_history")
            }

    before_counts = _snapshot_counts()
    retrieval = MemoryRetrievalService(database=db, predicate_registry=custom_registry)
    fake_gen = _FakeAnswerGenerator(
        handler=lambda req: ProposedAnswerPayload(
            claims=(
                ProposedClaim(
                    sub_question_index=0,
                    claim_kind=ClaimKind.FACT_ASSERTION,
                    subject="User",
                    predicate="workplace",
                    value="Zurich",
                    temporal_status=ClaimTemporalStatus.CURRENT,
                    cited_fact_ids=(f_wp.id,),
                ),
            )
        )
    )
    service = MemoryIntelligenceService(
        retrieval_service=retrieval,
        answer_generator=fake_gen,
        predicate_registry=custom_registry,
    )

    ans = service.answer_question("What is my headquarters?", as_of=AS_OF_UTC)
    assert ans.status is GroundedAnswerStatus.COMPLETED
    assert ans.overall_support_level is SupportLevel.SUPPORTED
    assert "Zurich" in ans.answer_text
    assert [c.fact_id for c in ans.citations] == [f_wp.id]
    assert _snapshot_counts() == before_counts


def test_stage7_2_3_import_isolation_in_subprocess() -> None:
    backend_dir = str(Path(__file__).resolve().parents[1])
    env = os.environ.copy()
    env.pop("GEMINI_API_KEY", None)
    env.pop("GEMINI_MODEL", None)
    env["PYTHONPATH"] = backend_dir

    script = (
        "import sys; "
        "from app.intelligence import MemoryIntelligenceService, RetrievalServiceProtocol; "
        "svc = MemoryIntelligenceService(); "
        "forbidden = ['app.memory.extraction', 'google.genai', 'dotenv', 'sqlite3', 'sqlalchemy']; "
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
