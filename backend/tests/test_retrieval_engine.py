"""Comprehensive Stage 6.2 tests for candidate retrieval, classification, ranking, and engine."""

from collections.abc import Iterable
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from uuid import UUID, uuid4

import pytest

from app.core.config import StorageConfig
from app.models.conflict import (
    ConflictRecord,
    ConflictStatus,
    ConflictType,
    FactReference,
    ResolutionAction,
    ResolutionActor,
    ResolutionDecision,
)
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
from app.pipeline.orchestrator import FactExtractorProtocol
from app.retrieval import (
    FactTemporalClassification,
    MemoryRetrievalService,
    RetrievalAnswerability,
    RetrievalQuery,
    SQLiteCandidateRetriever,
    TemporalIntent,
    parse_retrieval_query,
)
from app.services.memory_service import PersistentMemoryService
from app.storage.unit_of_work import SQLiteDatabase, SQLiteUnitOfWork
from app.temporal.intervals import TemporalIntervalService


AS_OF_2026 = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)


def _init_db(tmp_path: Path, name: str = "retrieval.sqlite3") -> SQLiteDatabase:
    db = SQLiteDatabase(StorageConfig(database_path=tmp_path / name))
    db.initialize()
    return db


def _fact(
    *,
    subject: str = "User",
    predicate: str = "works_at",
    value: str = "Acme Corp",
    status: FactStatus = FactStatus.ACTIVE,
    intent: ClaimIntent = ClaimIntent.ASSERT,
    valid_from: datetime | None = None,
    valid_until: datetime | None = None,
    temporal_start: TemporalBound | None = None,
    temporal_end: TemporalBound | None = None,
    is_ongoing: bool | None = None,
    confidence: float = 0.9,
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
        confidence=confidence,
        evidence=evidence or f"{subject} {predicate} {value}",
    )


def _memory(
    text: str,
    facts: Iterable[ExtractedFact],
    *,
    created_at: datetime = AS_OF_2026,
) -> MemoryRecord:
    return MemoryRecord(
        id=uuid4(),
        original_text=text,
        created_at=created_at,
        source=MemorySource.USER_INPUT,
        extraction_status=ExtractionStatus.COMPLETED,
        extracted_facts=list(facts),
    )


def _persist(
    db: SQLiteDatabase,
    *,
    memories: Iterable[MemoryRecord] = (),
    conflicts: Iterable[ConflictRecord] = (),
) -> None:
    with db.unit_of_work() as uow:
        for memory in memories:
            uow.memories.add(memory)
        for conflict in conflicts:
            uow.conflicts.add(conflict)
        uow.commit()


def _compare(left: ExtractedFact, right: ExtractedFact):
    return TemporalIntervalService().compare_detailed(left, right)


def test_structured_subject_retrieval_isolates_subjects(tmp_path: Path) -> None:
    db = _init_db(tmp_path)
    user_fact = _fact(
        subject="User",
        predicate="works_at",
        value="UserCo",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    alice_fact = _fact(
        subject="Alice",
        predicate="works_at",
        value="AliceLabs",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    _persist(
        db,
        memories=[
            _memory("I work at UserCo.", [user_fact]),
            _memory("Alice works at AliceLabs.", [alice_fact]),
        ],
    )

    service = MemoryRetrievalService(database=db)

    res_alice = service.retrieve_text("Where does Alice work?", as_of=AS_OF_2026)
    assert res_alice.answerability is RetrievalAnswerability.SUPPORTED_CURRENT
    assert [item.fact.value for item in res_alice.facts] == ["AliceLabs"]

    res_user = service.retrieve_text("Where do I work?", as_of=AS_OF_2026)
    assert res_user.answerability is RetrievalAnswerability.SUPPORTED_CURRENT
    assert [item.fact.value for item in res_user.facts] == ["UserCo"]


def test_predicate_alias_retrieval_finds_aliased_persisted_predicates(
    tmp_path: Path,
) -> None:
    db = _init_db(tmp_path)
    alias_work = _fact(
        subject="User",
        predicate="employed_at",
        value="CloudScale",
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    alias_live = _fact(
        subject="User",
        predicate="resides_in",
        value="Austin",
        valid_from=datetime(2025, 2, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    alias_role = _fact(
        subject="User",
        predicate="job_title",
        value="Staff Engineer",
        valid_from=datetime(2025, 3, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    _persist(
        db,
        memories=[
            _memory(
                "Employed at CloudScale, residing in Austin as Staff Engineer.",
                [alias_work, alias_live, alias_role],
            )
        ],
    )

    service = MemoryRetrievalService(database=db)

    r_work = service.retrieve_text("Where do I work?", as_of=AS_OF_2026)
    assert [i.fact.value for i in r_work.facts] == ["CloudScale"]
    assert r_work.facts[0].canonical_predicate == "employer"
    assert r_work.facts[0].score.predicate == 1.0

    r_live = service.retrieve_text("Where do I currently live?", as_of=AS_OF_2026)
    assert [i.fact.value for i in r_live.facts] == ["Austin"]
    assert r_live.facts[0].canonical_predicate == "location"

    r_role = service.retrieve_text("What is my current role?", as_of=AS_OF_2026)
    assert [i.fact.value for i in r_role.facts] == ["Staff Engineer"]
    assert r_role.facts[0].canonical_predicate == "role"


def test_lexical_fallback_matches_unregistered_predicate_and_open_text(
    tmp_path: Path,
) -> None:
    db = _init_db(tmp_path)
    passport_fact = _fact(
        subject="User",
        predicate="passport_policy",
        value="Six months remaining",
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
        evidence="Passport expiration policy requires six months validity.",
    )
    vendor_fact = _fact(
        subject="Kubernetes",
        predicate="deployment_cluster",
        value="us-east-prod",
        valid_from=datetime(2025, 6, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    _persist(
        db,
        memories=[
            _memory("Passport expiration policy check.", [passport_fact]),
            _memory("Kubernetes cluster in us-east-prod.", [vendor_fact]),
        ],
    )

    service = MemoryRetrievalService(database=db)

    r_passport = service.retrieve_text(
        "What is my passport expiration policy?", as_of=AS_OF_2026
    )
    assert [i.fact.value for i in r_passport.facts] == ["Six months remaining"]
    assert r_passport.facts[0].score.lexical > 0.0

    r_cluster = service.retrieve_text("us-east cluster kubernetes", as_of=AS_OF_2026)
    assert len(r_cluster.facts) == 1
    assert r_cluster.facts[0].fact.value == "us-east-prod"


def test_deterministic_ranking_ignores_created_at_and_repeats_identically(
    tmp_path: Path,
) -> None:
    db = _init_db(tmp_path)
    # Earlier created_at has LATER valid_from so valid-time recency wins cleanly.
    f_recent_valid = _fact(
        subject="User",
        predicate="skill",
        value="Rust",
        valid_from=datetime(2025, 6, 1, tzinfo=timezone.utc),
        is_ongoing=True,
        confidence=0.80,
    )
    f_older_valid = _fact(
        subject="User",
        predicate="skill",
        value="Python",
        valid_from=datetime(2021, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
        confidence=0.80,
    )
    _persist(
        db,
        memories=[
            _memory(
                "Older valid Python with newer created_at",
                [f_older_valid],
                created_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
            ),
            _memory(
                "Recent valid Rust with older created_at",
                [f_recent_valid],
                created_at=datetime(2022, 1, 1, tzinfo=timezone.utc),
            ),
        ],
    )

    service = MemoryRetrievalService(database=db)
    r1 = service.retrieve_text("What skills do I have?", as_of=AS_OF_2026)
    r2 = service.retrieve_text("What skills do I have?", as_of=AS_OF_2026)

    assert [i.fact.value for i in r1.facts] == ["Rust", "Python"]
    assert [i.fact.id for i in r1.facts] == [i.fact.id for i in r2.facts]


def test_weighted_score_correctness_and_lexical_never_overrides_uncertainty_or_conflict(
    tmp_path: Path,
) -> None:
    db = _init_db(tmp_path)

    # Current definite active fact WITHOUT lexical match to "aurora" value word;
    # query mentions "work" which matches uncertain/conflicting evidence lexically.
    definite_current = _fact(
        subject="User",
        predicate="works_at",
        value="Globex",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
        confidence=0.95,
        evidence="Globex engineering team member",
    )
    unknown_time_high_lex = _fact(
        subject="User",
        predicate="works_at",
        value="WorkHub",
        valid_from=None,
        is_ongoing=None,
        confidence=1.0,
        evidence="User work at WorkHub",
    )
    conflicting_high_lex = _fact(
        subject="User",
        predicate="works_at",
        value="WorkFlow",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
        confidence=1.0,
        evidence="User work at WorkFlow",
    )
    _persist(
        db,
        memories=[
            _memory("Globex staff engineer.", [definite_current]),
            _memory("Work at WorkHub note.", [unknown_time_high_lex]),
            _memory("Work at WorkFlow note.", [conflicting_high_lex]),
        ],
    )

    service = MemoryRetrievalService(database=db)
    res = service.retrieve_text("Where do I currently work?", as_of=AS_OF_2026)

    by_val = {i.fact.value: i for i in res.facts}
    expected_globex_score = round(
        0.25 * by_val["Globex"].score.subject
        + 0.25 * by_val["Globex"].score.predicate
        + 0.20 * by_val["Globex"].score.lexical
        + 0.20 * by_val["Globex"].score.temporal
        + 0.06 * by_val["Globex"].score.status
        + 0.04 * by_val["Globex"].score.conflict,
        9,
    )
    assert by_val["Globex"].score.total_score == pytest.approx(expected_globex_score)
    assert by_val["WorkHub"].score.lexical > by_val["Globex"].score.lexical
    assert by_val["WorkFlow"].score.lexical > by_val["Globex"].score.lexical
    assert res.facts[0].fact.value == "Globex"


def test_confidence_is_secondary_tie_breaker_only(tmp_path: Path) -> None:
    db = _init_db(tmp_path)
    low_conf = _fact(
        subject="User",
        predicate="skill",
        value="Docker",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
        confidence=0.30,
        evidence="Skill Docker",
    )
    high_conf = _fact(
        subject="User",
        predicate="skill",
        value="Go",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
        confidence=0.98,
        evidence="Skill Go",
    )
    _persist(db, memories=[_memory("Skills: Docker and Go.", [low_conf, high_conf])])

    service = MemoryRetrievalService(database=db)
    res = service.retrieve_text("What skills do I have?", as_of=AS_OF_2026)

    assert len(res.facts) == 2
    assert res.facts[0].score.total_score == pytest.approx(res.facts[1].score.total_score)
    assert res.facts[0].fact.value == "Go"
    assert res.facts[1].fact.value == "Docker"


def test_current_definite_and_possible_support_and_future_exclusion(
    tmp_path: Path,
) -> None:
    # 1. Future-only -> excluded on CURRENT -> INSUFFICIENT_EVIDENCE
    db_future = _init_db(tmp_path, "future.sqlite3")
    f_future = _fact(
        subject="User",
        predicate="works_at",
        value="FutureCorp",
        valid_from=datetime(2027, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    _persist(db_future, memories=[_memory("Starting FutureCorp in 2027.", [f_future])])
    svc_future = MemoryRetrievalService(database=db_future)
    r_future = svc_future.retrieve_text("Where do I currently work?", as_of=AS_OF_2026)
    assert r_future.facts == ()
    assert r_future.answerability is RetrievalAnswerability.INSUFFICIENT_EVIDENCE

    # 2. Coarse start in 2026 with is_ongoing=True -> CURRENT_POSSIBLE -> POSSIBLE_CURRENT
    db_poss = _init_db(tmp_path, "poss.sqlite3")
    f_coarse = _fact(
        subject="User",
        predicate="works_at",
        value="MidYearCo",
        temporal_start=TemporalBound(
            raw_expression="2026",
            precision=TemporalPrecision.YEAR,
            earliest=datetime(2026, 1, 1, tzinfo=timezone.utc),
            latest=datetime(2026, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
            covers_full_unit=False,
        ),
        is_ongoing=True,
    )
    _persist(db_poss, memories=[_memory("Started MidYearCo in 2026.", [f_coarse])])
    svc_poss = MemoryRetrievalService(database=db_poss)
    r_poss = svc_poss.retrieve_text("Where do I currently work?", as_of=AS_OF_2026)
    assert r_poss.answerability is RetrievalAnswerability.POSSIBLE_CURRENT
    assert r_poss.facts[0].classification is FactTemporalClassification.CURRENT_POSSIBLE

    # 3. Definite current support -> SUPPORTED_CURRENT
    db_def = _init_db(tmp_path, "def.sqlite3")
    f_def = _fact(
        subject="User",
        predicate="works_at",
        value="NowCorp",
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    _persist(db_def, memories=[_memory("Working at NowCorp.", [f_def])])
    r_def = MemoryRetrievalService(database=db_def).retrieve_text(
        "Where do I currently work?", as_of=AS_OF_2026
    )
    assert r_def.answerability is RetrievalAnswerability.SUPPORTED_CURRENT
    assert r_def.facts[0].classification is FactTemporalClassification.CURRENT_ACTIVE


def test_active_but_ended_fact_classified_historical_not_current(tmp_path: Path) -> None:
    db = _init_db(tmp_path)
    ended_still_active_status = _fact(
        subject="User",
        predicate="works_at",
        value="PastCorp",
        status=FactStatus.ACTIVE,
        valid_from=datetime(2020, 1, 1, tzinfo=timezone.utc),
        valid_until=datetime(2023, 1, 1, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    _persist(db, memories=[_memory("Worked at PastCorp 2020-2023.", [ended_still_active_status])])

    service = MemoryRetrievalService(database=db)
    res_current = service.retrieve_text("Where do I currently work?", as_of=AS_OF_2026)

    assert len(res_current.facts) == 1
    assert res_current.facts[0].classification is FactTemporalClassification.HISTORICAL
    assert res_current.answerability is RetrievalAnswerability.INSUFFICIENT_EVIDENCE

    res_hist = service.retrieve_text("Where did I work previously?", as_of=AS_OF_2026)
    assert res_hist.answerability is RetrievalAnswerability.SUPPORTED_HISTORICAL
    assert res_hist.facts[0].classification is FactTemporalClassification.HISTORICAL


def test_unknown_bounds_and_explicit_ongoing_without_start_rules(tmp_path: Path) -> None:
    db_unk = _init_db(tmp_path, "unk.sqlite3")
    f_unk = _fact(
        subject="User",
        predicate="lives_in",
        value="Denver",
        status=FactStatus.ACTIVE,
        valid_from=None,
        valid_until=None,
        is_ongoing=None,
    )
    _persist(db_unk, memories=[_memory("I live in Denver.", [f_unk])])

    r_unk = MemoryRetrievalService(database=db_unk).retrieve_text(
        "Where do I currently live?", as_of=AS_OF_2026
    )
    assert len(r_unk.facts) == 1
    assert r_unk.facts[0].classification is FactTemporalClassification.UNKNOWN_TIME
    assert r_unk.answerability is RetrievalAnswerability.INSUFFICIENT_EVIDENCE

    db_ongoing = _init_db(tmp_path, "ongoing.sqlite3")
    f_ongoing_no_start = _fact(
        subject="User",
        predicate="lives_in",
        value="Portland",
        status=FactStatus.ACTIVE,
        valid_from=None,
        valid_until=None,
        is_ongoing=True,
    )
    _persist(db_ongoing, memories=[_memory("Still living in Portland.", [f_ongoing_no_start])])

    r_ongoing = MemoryRetrievalService(database=db_ongoing).retrieve_text(
        "Where do I currently live?", as_of=AS_OF_2026
    )
    assert len(r_ongoing.facts) == 1
    assert r_ongoing.facts[0].classification is FactTemporalClassification.CURRENT_POSSIBLE
    assert r_ongoing.answerability is RetrievalAnswerability.POSSIBLE_CURRENT
    assert any(w.code == "ongoing_without_start_bound" for w in r_ongoing.warnings)


def test_open_contradiction_and_conflicting_with_unspecified_is_ongoing(
    tmp_path: Path,
) -> None:
    db = _init_db(tmp_path)
    f_boston = _fact(
        subject="User",
        predicate="lives_in",
        value="Boston",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
    )
    f_seattle = _fact(
        subject="User",
        predicate="lives_in",
        value="Seattle",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
    )
    m_b = _memory("I live in Boston.", [f_boston])
    m_s = _memory("I live in Seattle.", [f_seattle])
    conflict = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="lives_in",
        existing_fact=FactReference.from_record(m_b, f_boston),
        incoming_fact=FactReference.from_record(m_s, f_seattle),
        temporal_comparison=_compare(f_boston, f_seattle),
    )
    _persist(db, memories=[m_b, m_s], conflicts=[conflict])

    res = MemoryRetrievalService(database=db).retrieve_text(
        "Where do I currently live?", as_of=AS_OF_2026
    )
    assert res.answerability is RetrievalAnswerability.UNRESOLVED_CONTRADICTION
    assert {i.fact.value for i in res.facts} == {"Boston", "Seattle"}
    assert all(
        i.classification is FactTemporalClassification.CONFLICTING_UNRESOLVED
        and i.is_contradiction_participant
        for i in res.facts
    )
    assert [c.conflict.id for c in res.conflicts] == [conflict.id]


def test_retracted_leakage_prevention_and_open_conflict_with_retracted_evidence(
    tmp_path: Path,
) -> None:
    # 1. Plain retracted fact never enters confirmed facts
    db_plain = _init_db(tmp_path, "retracted_plain.sqlite3")
    f_ret = _fact(
        subject="User",
        predicate="works_at",
        value="SecretCo",
        status=FactStatus.RETRACTED,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    _persist(db_plain, memories=[_memory("Wait, SecretCo was wrong.", [f_ret])])

    svc_plain = MemoryRetrievalService(database=db_plain)
    r_no_audit = svc_plain.retrieve_text("Where do I work?", as_of=AS_OF_2026)
    assert r_no_audit.facts == ()
    assert r_no_audit.retracted_facts == ()
    assert r_no_audit.answerability is RetrievalAnswerability.INSUFFICIENT_EVIDENCE

    r_audit = svc_plain.retrieve_text(
        "Where do I work?", as_of=AS_OF_2026, include_retracted_audit=True
    )
    assert r_audit.facts == ()
    assert [i.fact.value for i in r_audit.retracted_facts] == ["SecretCo"]
    assert r_audit.answerability is RetrievalAnswerability.INSUFFICIENT_EVIDENCE

    # 2. OPEN conflict where one participant became RETRACTED and survivor is CONFLICTING:
    # survivor stays CONFLICTING_UNRESOLVED, retracted stays only in retracted_facts,
    # answerability = UNRESOLVED_CONTRADICTION.
    db_one = _init_db(tmp_path, "open_retracted_one.sqlite3")
    f_retracted_side = _fact(
        subject="User",
        predicate="lives_in",
        value="Miami",
        status=FactStatus.RETRACTED,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    f_surviving = _fact(
        subject="User",
        predicate="lives_in",
        value="Chicago",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
    )
    m_ret = _memory("Living in Miami.", [f_retracted_side])
    m_surv = _memory("Living in Chicago.", [f_surviving])
    c_open = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="lives_in",
        existing_fact=FactReference.from_record(m_ret, f_retracted_side),
        incoming_fact=FactReference.from_record(m_surv, f_surviving),
        temporal_comparison=_compare(f_retracted_side, f_surviving),
    )
    _persist(db_one, memories=[m_ret, m_surv], conflicts=[c_open])

    r_one = MemoryRetrievalService(database=db_one).retrieve_text(
        "Where do I currently live?", as_of=AS_OF_2026
    )
    assert r_one.answerability is RetrievalAnswerability.UNRESOLVED_CONTRADICTION
    assert [i.fact.value for i in r_one.facts] == ["Chicago"]
    assert (
        r_one.facts[0].classification
        is FactTemporalClassification.CONFLICTING_UNRESOLVED
    )
    assert [i.fact.value for i in r_one.retracted_facts] == ["Miami"]

    # 3. OPEN conflict where BOTH sides are retracted -> confirmed facts empty,
    # yet OPEN conflict precedence still yields UNRESOLVED_CONTRADICTION.
    db_both = _init_db(tmp_path, "open_retracted_both.sqlite3")
    r_a = _fact(
        subject="User",
        predicate="lives_in",
        value="Rome",
        status=FactStatus.RETRACTED,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    r_b = _fact(
        subject="User",
        predicate="lives_in",
        value="Milan",
        status=FactStatus.RETRACTED,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    m_ra = _memory("Rome retracted.", [r_a])
    m_rb = _memory("Milan retracted.", [r_b])
    c_both = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="lives_in",
        existing_fact=FactReference.from_record(m_ra, r_a),
        incoming_fact=FactReference.from_record(m_rb, r_b),
        temporal_comparison=_compare(r_a, r_b),
    )
    _persist(db_both, memories=[m_ra, m_rb], conflicts=[c_both])

    r_both = MemoryRetrievalService(database=db_both).retrieve_text(
        "Where do I currently live?", as_of=AS_OF_2026
    )
    assert r_both.facts == ()
    assert {i.fact.value for i in r_both.retracted_facts} == {"Rome", "Milan"}
    assert r_both.answerability is RetrievalAnswerability.UNRESOLVED_CONTRADICTION


def test_atomic_contradiction_expansion_with_limit_one_and_shared_endpoint_dedup(
    tmp_path: Path,
) -> None:
    db = _init_db(tmp_path)
    hub = _fact(
        subject="User",
        predicate="lives_in",
        value="HubCity",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
        confidence=0.99,
    )
    alt_one = _fact(
        subject="User",
        predicate="lives_in",
        value="AltOne",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
        confidence=0.50,
    )
    alt_two = _fact(
        subject="User",
        predicate="lives_in",
        value="AltTwo",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
        confidence=0.40,
    )
    m_hub = _memory("Live in HubCity.", [hub])
    m_one = _memory("Live in AltOne.", [alt_one])
    m_two = _memory("Live in AltTwo.", [alt_two])

    c1 = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="lives_in",
        existing_fact=FactReference.from_record(m_hub, hub),
        incoming_fact=FactReference.from_record(m_one, alt_one),
        temporal_comparison=_compare(hub, alt_one),
    )
    c2 = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="lives_in",
        existing_fact=FactReference.from_record(m_hub, hub),
        incoming_fact=FactReference.from_record(m_two, alt_two),
        temporal_comparison=_compare(hub, alt_two),
    )
    _persist(db, memories=[m_hub, m_one, m_two], conflicts=[c1, c2])

    res = MemoryRetrievalService(database=db).retrieve_text(
        "Where do I currently live?", as_of=AS_OF_2026, limit=1
    )

    # Atomic expansion exceeds limit=1 to include all contradicting endpoints cleanly,
    # deduplicating the shared hub fact and both conflicts.
    assert len(res.facts) == 3
    assert {i.fact.value for i in res.facts} == {"HubCity", "AltOne", "AltTwo"}
    hub_item = next(i for i in res.facts if i.fact.id == hub.id)
    assert set(hub_item.conflict_ids) == {c1.id, c2.id}
    assert {c.conflict.id for c in res.conflicts} == {c1.id, c2.id}
    assert res.answerability is RetrievalAnswerability.UNRESOLVED_CONTRADICTION


def test_resolved_superseded_and_expired_historical_retrieval_and_decision_rules(
    tmp_path: Path,
) -> None:
    db = _init_db(tmp_path)
    f_old = _fact(
        subject="User",
        predicate="works_at",
        value="OldCo",
        status=FactStatus.SUPERSEDED,
        valid_from=datetime(2020, 1, 1, tzinfo=timezone.utc),
        valid_until=datetime(2023, 1, 1, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    f_new = _fact(
        subject="User",
        predicate="works_at",
        value="NewCo",
        status=FactStatus.ACTIVE,
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    m_old = _memory("Worked at OldCo 2020-2023.", [f_old])
    m_new = _memory("Working at NewCo since 2024.", [f_new])
    c_sup = ConflictRecord(
        conflict_type=ConflictType.UPDATE,
        status=ConflictStatus.AUTO_RESOLVED,
        subject="User",
        predicate="works_at",
        existing_fact=FactReference.from_record(m_old, f_old),
        incoming_fact=FactReference.from_record(m_new, f_new),
        temporal_comparison=_compare(f_old, f_new),
        decision=ResolutionDecision(
            action=ResolutionAction.SUPERSEDE_EXISTING,
            decided_by=ResolutionActor.SYSTEM,
            winning_fact_id=f_new.id,
            affected_fact_ids=(f_old.id,),
            rationale="Superseded old employer.",
        ),
    )
    _persist(db, memories=[m_old, m_new], conflicts=[c_sup])

    svc = MemoryRetrievalService(database=db)
    r_2022 = svc.retrieve_text("Where did I work in 2022?", as_of=AS_OF_2026)

    assert r_2022.answerability is RetrievalAnswerability.SUPPORTED_HISTORICAL
    assert [i.fact.value for i in r_2022.facts] == ["OldCo"]
    assert r_2022.facts[0].classification is FactTemporalClassification.HISTORICAL
    assert r_2022.facts[0].is_resolved_loser is True
    assert r_2022.conflicts[0].conflict.decision is not None
    assert (
        r_2022.conflicts[0].conflict.decision.action
        is ResolutionAction.SUPERSEDE_EXISTING
    )

    r_cur = svc.retrieve_text("Where do I currently work?", as_of=AS_OF_2026)
    assert r_cur.answerability is RetrievalAnswerability.SUPPORTED_CURRENT
    assert r_cur.facts[0].fact.value == "NewCo"
    assert r_cur.facts[0].is_resolved_loser is False


def test_keep_both_and_merge_duplicate_preserve_both_facts_and_evidence(
    tmp_path: Path,
) -> None:
    db_kb = _init_db(tmp_path, "keep_both.sqlite3")
    kb_a = _fact(
        subject="User",
        predicate="lives_in",
        value="Paris",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    kb_b = _fact(
        subject="User",
        predicate="lives_in",
        value="London",
        valid_from=datetime(2024, 6, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    mk_a = _memory("I split time in Paris.", [kb_a])
    mk_b = _memory("I also split time in London.", [kb_b])
    c_kb = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.MANUALLY_RESOLVED,
        subject="User",
        predicate="lives_in",
        existing_fact=FactReference.from_record(mk_a, kb_a),
        incoming_fact=FactReference.from_record(mk_b, kb_b),
        temporal_comparison=_compare(kb_a, kb_b),
        decision=ResolutionDecision(
            action=ResolutionAction.KEEP_BOTH,
            decided_by=ResolutionActor.USER,
            winning_fact_id=None,
            affected_fact_ids=(kb_a.id, kb_b.id),
            rationale="Split residence between two cities.",
        ),
    )
    _persist(db_kb, memories=[mk_a, mk_b], conflicts=[c_kb])

    r_kb = MemoryRetrievalService(database=db_kb).retrieve_text(
        "Where do I currently live?", as_of=AS_OF_2026
    )
    assert r_kb.answerability is RetrievalAnswerability.SUPPORTED_CURRENT
    assert {i.fact.value for i in r_kb.facts} == {"Paris", "London"}
    assert all(not i.is_resolved_loser for i in r_kb.facts)

    # MERGE_DUPLICATE preserves both original evidence records and marks neither as loser.
    db_dup = _init_db(tmp_path, "merge_dup.sqlite3")
    d_a = _fact(
        subject="User",
        predicate="works_at",
        value="Acme",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
        evidence="Joined Acme in 2024",
    )
    d_b = _fact(
        subject="User",
        predicate="employer",
        value="Acme",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
        evidence="Confirmed employer is Acme",
    )
    md_a = _memory("Note 1: Joined Acme in 2024.", [d_a])
    md_b = _memory("Note 2: Confirmed employer is Acme.", [d_b])
    c_dup = ConflictRecord(
        conflict_type=ConflictType.DUPLICATE,
        status=ConflictStatus.AUTO_RESOLVED,
        subject="User",
        predicate="employer",
        existing_fact=FactReference.from_record(md_a, d_a),
        incoming_fact=FactReference.from_record(md_b, d_b),
        temporal_comparison=_compare(d_a, d_b),
        decision=ResolutionDecision(
            action=ResolutionAction.MERGE_DUPLICATE,
            decided_by=ResolutionActor.SYSTEM,
            winning_fact_id=d_a.id,
            affected_fact_ids=(d_a.id, d_b.id),
            rationale="Merged duplicates keeping both evidences.",
        ),
    )
    _persist(db_dup, memories=[md_a, md_b], conflicts=[c_dup])

    r_dup = MemoryRetrievalService(database=db_dup).retrieve_text(
        "Where do I currently work?", as_of=AS_OF_2026
    )
    assert len(r_dup.facts) == 2
    assert {i.memory_original_text for i in r_dup.facts} == {
        "Note 1: Joined Acme in 2024.",
        "Note 2: Confirmed employer is Acme.",
    }
    assert all(not i.is_resolved_loser for i in r_dup.facts)
    assert r_dup.answerability is RetrievalAnswerability.SUPPORTED_CURRENT


def test_tentative_facts_and_irrelevant_open_conflicts_do_not_corrupt_answerability(
    tmp_path: Path,
) -> None:
    db = _init_db(tmp_path)
    tentative_work = _fact(
        subject="User",
        predicate="works_at",
        value="MaybeCorp",
        status=FactStatus.TENTATIVE,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    live_current = _fact(
        subject="User",
        predicate="lives_in",
        value="Seattle",
        status=FactStatus.ACTIVE,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    unrelated_a = _fact(
        subject="Alice",
        predicate="works_at",
        value="AlphaCo",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
    )
    unrelated_b = _fact(
        subject="Alice",
        predicate="works_at",
        value="BetaCo",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
    )
    m_u = _memory("MaybeCorp and Seattle.", [tentative_work, live_current])
    m_a1 = _memory("Alice at AlphaCo.", [unrelated_a])
    m_a2 = _memory("Alice at BetaCo.", [unrelated_b])
    c_alice = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="Alice",
        predicate="works_at",
        existing_fact=FactReference.from_record(m_a1, unrelated_a),
        incoming_fact=FactReference.from_record(m_a2, unrelated_b),
        temporal_comparison=_compare(unrelated_a, unrelated_b),
    )
    _persist(db, memories=[m_u, m_a1, m_a2], conflicts=[c_alice])

    svc = MemoryRetrievalService(database=db)

    r_tent = svc.retrieve_text("Where do I currently work?", as_of=AS_OF_2026)
    assert len(r_tent.facts) == 1
    assert r_tent.facts[0].classification is FactTemporalClassification.TENTATIVE
    assert r_tent.answerability is RetrievalAnswerability.INSUFFICIENT_EVIDENCE

    r_live = svc.retrieve_text("Where do I currently live?", as_of=AS_OF_2026)
    assert r_live.answerability is RetrievalAnswerability.SUPPORTED_CURRENT
    assert r_live.conflicts == ()


def test_expire_existing_and_no_action_decision_rules(tmp_path: Path) -> None:
    db = _init_db(tmp_path)
    # 1. EXPIRE_EXISTING (Jan 2020 .. Dec 2021, EXPIRED status):
    # - before end boundary (as_of=June 2021) -> CURRENT_ACTIVE / SUPPORTED_CURRENT
    # - after end boundary (as_of=Dec 2026) -> HISTORICAL / not current support
    # - remains resolved loser (is_resolved_loser=True) and historically retrievable.
    f_exp = _fact(
        subject="User",
        predicate="works_at",
        value="ExpiredCorp",
        status=FactStatus.EXPIRED,
        valid_from=datetime(2020, 1, 1, tzinfo=timezone.utc),
        valid_until=datetime(2021, 12, 31, 23, 59, 59, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    f_term = _fact(
        subject="User",
        predicate="works_at",
        value="ExpiredCorp",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
        valid_until=datetime(2021, 12, 31, 23, 59, 59, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    m_exp = _memory("Joined ExpiredCorp in Jan 2020.", [f_exp])
    m_term = _memory("Left ExpiredCorp in Dec 2021.", [f_term])
    c_exp = ConflictRecord(
        conflict_type=ConflictType.TERMINATION,
        status=ConflictStatus.AUTO_RESOLVED,
        subject="User",
        predicate="works_at",
        existing_fact=FactReference.from_record(m_exp, f_exp),
        incoming_fact=FactReference.from_record(m_term, f_term),
        temporal_comparison=_compare(f_exp, f_term),
        decision=ResolutionDecision(
            action=ResolutionAction.EXPIRE_EXISTING,
            decided_by=ResolutionActor.SYSTEM,
            winning_fact_id=None,
            affected_fact_ids=(f_exp.id,),
            rationale="Expired ended role.",
        ),
    )

    # 2. EXPIRE_EXISTING with coarse start (overlap certainty POSSIBLE before end)
    # and stale ACTIVE live status on bounded interval.
    f_coarse_exp = _fact(
        subject="Bob",
        predicate="works_at",
        value="CoarseExpiredCorp",
        status=FactStatus.ACTIVE,
        temporal_start=TemporalBound(
            raw_expression="2021",
            precision=TemporalPrecision.YEAR,
            earliest=datetime(2021, 1, 1, tzinfo=timezone.utc),
            latest=datetime(2021, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
            covers_full_unit=False,
        ),
        temporal_end=TemporalBound(
            raw_expression="2021-12",
            precision=TemporalPrecision.MONTH,
            earliest=datetime(2021, 12, 1, tzinfo=timezone.utc),
            latest=datetime(2021, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
            covers_full_unit=False,
        ),
        is_ongoing=False,
    )
    f_coarse_term = _fact(
        subject="Bob",
        predicate="works_at",
        value="CoarseExpiredCorp",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
        valid_until=datetime(2021, 12, 31, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    m_cb = _memory("Bob joined CoarseExpiredCorp in 2021.", [f_coarse_exp])
    m_ct = _memory("Bob left CoarseExpiredCorp in Dec 2021.", [f_coarse_term])
    c_coarse = ConflictRecord(
        conflict_type=ConflictType.TERMINATION,
        status=ConflictStatus.AUTO_RESOLVED,
        subject="Bob",
        predicate="works_at",
        existing_fact=FactReference.from_record(m_cb, f_coarse_exp),
        incoming_fact=FactReference.from_record(m_ct, f_coarse_term),
        temporal_comparison=_compare(f_coarse_exp, f_coarse_term),
        decision=ResolutionDecision(
            action=ResolutionAction.EXPIRE_EXISTING,
            decided_by=ResolutionActor.SYSTEM,
            winning_fact_id=None,
            affected_fact_ids=(f_coarse_exp.id,),
            rationale="Expired coarse-start ended role.",
        ),
    )

    # 3. EXPIRE_EXISTING where existing fact's live status remains ACTIVE
    # after its Dec 2021 end boundary: must be HISTORICAL after end, never current.
    f_stale_active = _fact(
        subject="Alice",
        predicate="works_at",
        value="LegacyActiveCorp",
        status=FactStatus.ACTIVE,
        valid_from=datetime(2020, 1, 1, tzinfo=timezone.utc),
        valid_until=datetime(2021, 12, 31, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    f_stale_term = _fact(
        subject="Alice",
        predicate="works_at",
        value="LegacyActiveCorp",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
        valid_until=datetime(2021, 12, 31, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    m_sa = _memory("Alice worked at LegacyActiveCorp.", [f_stale_active])
    m_st = _memory("Alice ended LegacyActiveCorp.", [f_stale_term])
    c_stale = ConflictRecord(
        conflict_type=ConflictType.TERMINATION,
        status=ConflictStatus.AUTO_RESOLVED,
        subject="Alice",
        predicate="works_at",
        existing_fact=FactReference.from_record(m_sa, f_stale_active),
        incoming_fact=FactReference.from_record(m_st, f_stale_term),
        temporal_comparison=_compare(f_stale_active, f_stale_term),
        decision=ResolutionDecision(
            action=ResolutionAction.EXPIRE_EXISTING,
            decided_by=ResolutionActor.SYSTEM,
            winning_fact_id=None,
            affected_fact_ids=(f_stale_active.id,),
            rationale="Expired ended role.",
        ),
    )

    # 4. DISMISSED / NO_ACTION: neither endpoint is treated as winner or loser
    f_dis_a = _fact(
        subject="User",
        predicate="lives_in",
        value="Toronto",
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    f_dis_b = _fact(
        subject="User",
        predicate="lives_in",
        value="Ottawa",
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    m_da = _memory("Staying in Toronto.", [f_dis_a])
    m_db = _memory("Staying in Ottawa.", [f_dis_b])
    c_dis = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.DISMISSED,
        subject="User",
        predicate="lives_in",
        existing_fact=FactReference.from_record(m_da, f_dis_a),
        incoming_fact=FactReference.from_record(m_db, f_dis_b),
        temporal_comparison=_compare(f_dis_a, f_dis_b),
        decision=ResolutionDecision(
            action=ResolutionAction.NO_ACTION,
            decided_by=ResolutionActor.USER,
            winning_fact_id=None,
            affected_fact_ids=(),
            rationale="False alarm dismissal.",
        ),
    )
    _persist(
        db,
        memories=[m_exp, m_term, m_cb, m_ct, m_sa, m_st, m_da, m_db],
        conflicts=[c_exp, c_coarse, c_stale, c_dis],
    )

    svc = MemoryRetrievalService(database=db)
    june_2021 = datetime(2021, 6, 15, tzinfo=timezone.utc)

    # as_of BEFORE end boundary (June 2021) -> current support (CURRENT_ACTIVE + is_resolved_loser)
    r_mid = svc.retrieve_text("Where do I currently work?", as_of=june_2021)
    assert r_mid.answerability is RetrievalAnswerability.SUPPORTED_CURRENT
    mid_exp = next(i for i in r_mid.facts if i.fact.id == f_exp.id)
    assert mid_exp.classification is FactTemporalClassification.CURRENT_ACTIVE
    assert mid_exp.is_resolved_loser is True

    # Coarse start overlapping June 2021 -> CURRENT_POSSIBLE / POSSIBLE_CURRENT
    r_coarse_mid = svc.retrieve_text("Where does Bob currently work?", as_of=june_2021)
    assert r_coarse_mid.answerability is RetrievalAnswerability.POSSIBLE_CURRENT
    coarse_mid_item = next(
        i for i in r_coarse_mid.facts if i.fact.id == f_coarse_exp.id
    )
    assert coarse_mid_item.classification is FactTemporalClassification.CURRENT_POSSIBLE
    assert coarse_mid_item.is_resolved_loser is True

    # as_of AFTER end boundary (Dec 2026) -> HISTORICAL, NOT current support
    r_cur_user = svc.retrieve_text("Where do I currently work?", as_of=AS_OF_2026)
    assert r_cur_user.answerability is RetrievalAnswerability.INSUFFICIENT_EVIDENCE
    exp_cur_item = next(i for i in r_cur_user.facts if i.fact.id == f_exp.id)
    assert exp_cur_item.classification is FactTemporalClassification.HISTORICAL
    assert exp_cur_item.is_resolved_loser is True

    # Matching historical window (2020) -> retrieved as HISTORICAL / SUPPORTED_HISTORICAL
    r_hist = svc.retrieve_text("Where did I work in 2020?", as_of=AS_OF_2026)
    assert r_hist.answerability is RetrievalAnswerability.SUPPORTED_HISTORICAL
    exp_hist = next(i for i in r_hist.facts if i.fact.id == f_exp.id)
    assert exp_hist.classification is FactTemporalClassification.HISTORICAL
    assert exp_hist.is_resolved_loser is True

    # Disjoint historical window (2022) -> excluded by valid-time interval
    r_2022 = svc.retrieve_text("Where did I work in 2022?", as_of=AS_OF_2026)
    assert r_2022.facts == ()
    assert r_2022.answerability is RetrievalAnswerability.INSUFFICIENT_EVIDENCE

    # Alice stale ACTIVE status after Dec 2021 end -> HISTORICAL, not current support,
    # and current BEFORE end -> CURRENT_ACTIVE + is_resolved_loser=True.
    r_alice_mid = svc.retrieve_text("Where does Alice currently work?", as_of=june_2021)
    assert r_alice_mid.answerability is RetrievalAnswerability.SUPPORTED_CURRENT
    alice_mid_item = next(
        i for i in r_alice_mid.facts if i.fact.id == f_stale_active.id
    )
    assert alice_mid_item.classification is FactTemporalClassification.CURRENT_ACTIVE
    assert alice_mid_item.is_resolved_loser is True

    r_alice_post = svc.retrieve_text("Where does Alice currently work?", as_of=AS_OF_2026)
    assert r_alice_post.answerability is RetrievalAnswerability.INSUFFICIENT_EVIDENCE
    alice_post_item = next(
        i for i in r_alice_post.facts if i.fact.id == f_stale_active.id
    )
    assert alice_post_item.classification is FactTemporalClassification.HISTORICAL
    assert alice_post_item.is_resolved_loser is True

    r_dis = svc.retrieve_text("Where do I currently live?", as_of=AS_OF_2026)
    assert r_dis.answerability is RetrievalAnswerability.SUPPORTED_CURRENT
    assert all(not i.is_resolved_loser for i in r_dis.facts)


def test_retrieval_does_not_mutate_persistent_state_or_open_write_tx(
    tmp_path: Path,
) -> None:
    db = _init_db(tmp_path)

    class _StubExtractor(FactExtractorProtocol):
        def extract_facts(self, memory_record: MemoryRecord) -> list[ExtractedFact]:
            facts = [
                _fact(
                    subject="User",
                    predicate="works_at",
                    value="StableCo",
                    valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
                    is_ongoing=True,
                )
            ]
            memory_record.extracted_facts = facts
            memory_record.extraction_status = ExtractionStatus.COMPLETED
            return facts

    pm = PersistentMemoryService(database=db, extraction_service=_StubExtractor())
    pm.process_text("I work at StableCo.")

    write_tx_flags: list[bool] = []

    class _SpyUoW(SQLiteUnitOfWork):
        def _begin_write(self) -> None:
            write_tx_flags.append(True)
            super()._begin_write()

    with sqlite3.connect(db.config.database_path) as raw_conn:
        before_data_version = raw_conn.execute("PRAGMA data_version").fetchone()[0]
        before_counts = tuple(
            raw_conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            for tbl in ("memories", "facts", "conflicts", "fact_status_history")
        )

    svc = MemoryRetrievalService(
        retriever=SQLiteCandidateRetriever(
            unit_of_work_factory=lambda: _SpyUoW(db.config)
        )
    )
    res = svc.retrieve_text("Where do I currently work?", as_of=AS_OF_2026)
    assert res.answerability is RetrievalAnswerability.SUPPORTED_CURRENT
    assert write_tx_flags == []

    with sqlite3.connect(db.config.database_path) as raw_conn:
        after_data_version = raw_conn.execute("PRAGMA data_version").fetchone()[0]
        after_counts = tuple(
            raw_conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            for tbl in ("memories", "facts", "conflicts", "fact_status_history")
        )

    assert after_counts == before_counts
    assert after_data_version == before_data_version


def test_retrieval_engine_import_isolation_in_subprocess(tmp_path: Path) -> None:
    backend_dir = str(Path(__file__).resolve().parents[1])
    db_path = tmp_path / "isolated.sqlite3"
    env = os.environ.copy()
    env.pop("GEMINI_API_KEY", None)
    env["PYTHONPATH"] = backend_dir

    script = (
        "import sys; "
        "from pathlib import Path; "
        "from app.core.config import StorageConfig; "
        "from app.storage.unit_of_work import SQLiteDatabase; "
        "from app.retrieval import MemoryRetrievalService; "
        "db = SQLiteDatabase(StorageConfig(database_path=Path(r'"
        + str(db_path)
        + "'))); "
        "db.initialize(); "
        "res = MemoryRetrievalService(database=db).retrieve_text('Where do I work?'); "
        "forbidden = ['app.memory.extraction', 'google.genai', 'dotenv']; "
        "loaded = [m for m in forbidden if any(name == m or name.startswith(m + '.') for name in sys.modules)]; "
        "assert not loaded, f'Unexpected modules loaded: {loaded}'; "
        "assert res.facts == ()"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
