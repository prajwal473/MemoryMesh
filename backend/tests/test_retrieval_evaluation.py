"""Stage 6.3 deterministic retrieval evaluation harness, benchmark suite, and invariant tests."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
from typing import Any
from uuid import UUID, uuid4

import pytest

from app.conflict.detector import normalize_subject_key
from app.conflict.registry import PredicateRegistry, normalize_predicate_key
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
from app.retrieval import (
    CandidateBundle,
    FactTemporalClassification,
    MemoryRetrievalService,
    RetrievalAnswerability,
    RetrievalQuery,
    RetrievalResult,
    RetrievedCandidateFact,
    parse_retrieval_query,
)
from app.storage.unit_of_work import SQLiteDatabase, SQLiteUnitOfWork
from app.temporal.intervals import TemporalIntervalService


AS_OF_2026 = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
AS_OF_MID_2021 = datetime(2021, 6, 15, 12, 0, tzinfo=timezone.utc)


def _fact(
    *,
    subject: str,
    predicate: str,
    value: str,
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


# ---------------------------------------------------------------------------
# Deterministic Evaluation Harness & Metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkCase:
    """Single inspectable benchmark scenario with explicit expected outcomes."""

    scenario_id: str
    query_text: str
    as_of: datetime
    expected_answerability: RetrievalAnswerability
    expected_confirmed_ids: frozenset[UUID] = frozenset()
    expected_retracted_ids: frozenset[UUID] = frozenset()
    expected_classifications: dict[UUID, FactTemporalClassification] = field(
        default_factory=dict
    )
    expected_open_conflict_ids: frozenset[UUID] = frozenset()
    expected_conflict_ids: frozenset[UUID] = frozenset()
    forbidden_confirmed_ids: frozenset[UUID] = frozenset()
    forbidden_conflict_ids: frozenset[UUID] = frozenset()
    limit: int = 10
    include_retracted_audit: bool = False


@dataclass(frozen=True)
class CaseEvaluationResult:
    """Per-case measured retrieval metrics and pass/fail diagnostic."""

    scenario_id: str
    passed: bool
    precision_at_k: float
    recall_at_k: float
    classifications_correct: int
    classifications_total: int
    contradiction_expected: bool
    contradiction_surfaced: bool
    retracted_leaked: int
    retracted_expected: int
    expected_conflicts_preserved: int
    expected_conflicts_total: int
    deterministic_ranking: bool
    failure_reasons: tuple[str, ...]


@dataclass(frozen=True)
class EvaluationReport:
    """Aggregated deterministic evaluation metrics across a benchmark suite."""

    total_queries: int
    mean_precision_at_k: float
    mean_recall_at_k: float
    temporal_classification_accuracy: float
    classifications_correct: int
    classifications_total: int
    contradiction_surfacing_rate: float
    contradictions_surfaced: int
    contradiction_cases_total: int
    retraction_leakage_rate: float
    retracted_leaked_total: int
    retracted_expected_total: int
    relevant_conflict_preservation: float
    conflicts_preserved_total: int
    conflicts_expected_total: int
    ranking_determinism_rate: float
    deterministic_queries: int
    failed_scenarios: tuple[str, ...]
    case_results: tuple[CaseEvaluationResult, ...]

    def format_report(self) -> str:
        lines = [
            "=== MemoryMesh Stage 6.3 Retrieval Evaluation Report ===",
            f"Benchmark Queries               : {self.total_queries}",
            f"Mean Precision@K                : {self.mean_precision_at_k:.4f}",
            f"Mean Recall@K                   : {self.mean_recall_at_k:.4f}",
            (
                f"Temporal Classification Accuracy: {self.temporal_classification_accuracy:.4f} "
                f"({self.classifications_correct}/{self.classifications_total})"
            ),
            (
                f"Contradiction Surfacing Rate    : {self.contradiction_surfacing_rate:.4f} "
                f"({self.contradictions_surfaced}/{self.contradiction_cases_total})"
            ),
            (
                f"Retraction Leakage Rate         : {self.retraction_leakage_rate:.4f} "
                f"({self.retracted_leaked_total}/{self.retracted_expected_total})"
            ),
            (
                f"Relevant Conflict Preservation  : {self.relevant_conflict_preservation:.4f} "
                f"({self.conflicts_preserved_total}/{self.conflicts_expected_total})"
            ),
            (
                f"Ranking Determinism Consistency : {self.ranking_determinism_rate:.4f} "
                f"({self.deterministic_queries}/{self.total_queries})"
            ),
            (
                "Failed Scenarios                : "
                + (", ".join(self.failed_scenarios) if self.failed_scenarios else "None")
            ),
        ]
        for cr in self.case_results:
            status = "PASS" if cr.passed else "FAIL"
            detail = "; ".join(cr.failure_reasons) if cr.failure_reasons else "ok"
            lines.append(
                f"  [{status}] {cr.scenario_id:<36} "
                f"P@K={cr.precision_at_k:.2f} R@K={cr.recall_at_k:.2f} ({detail})"
            )
        return "\n".join(lines)


def _ranking_signature(
    result: RetrievalResult,
) -> tuple[Any, ...]:
    return (
        result.answerability,
        tuple(
            (
                item.fact.id,
                item.classification,
                round(item.score.total_score, 9),
                item.is_resolved_loser,
                item.is_contradiction_participant,
            )
            for item in result.facts
        ),
        tuple((c.conflict.id, c.conflict.status) for c in result.conflicts),
    )


def evaluate_case(
    service: MemoryRetrievalService,
    case: BenchmarkCase,
    *,
    repeat_runs: int = 3,
) -> CaseEvaluationResult:
    """Execute one benchmark query cleanly, measure metrics, and check invariants."""
    runs = [
        service.retrieve_text(
            case.query_text,
            as_of=case.as_of,
            limit=case.limit,
            include_retracted_audit=case.include_retracted_audit,
        )
        for _ in range(repeat_runs)
    ]
    primary = runs[0]
    first_sig = _ranking_signature(primary)
    deterministic = all(_ranking_signature(r) == first_sig for r in runs[1:])

    top_k_items = primary.facts[: case.limit]
    top_k_ids = {item.fact.id for item in top_k_items}
    all_confirmed_ids = {item.fact.id for item in primary.facts}
    expected_ids = set(case.expected_confirmed_ids)

    # Precision@K: 1.0 when both top-K retrieved and expected are empty; 0.0 when one is empty.
    if top_k_items:
        precision_at_k = len(top_k_ids & expected_ids) / len(top_k_items)
    else:
        precision_at_k = 1.0 if not expected_ids else 0.0

    # Recall@K: 1.0 when expected set is empty and nothing spurious was returned at K.
    if expected_ids:
        recall_at_k = len(top_k_ids & expected_ids) / len(expected_ids)
    else:
        recall_at_k = 1.0 if not top_k_items else 0.0

    by_id = {item.fact.id: item for item in primary.facts}
    cls_correct = 0
    cls_total = len(case.expected_classifications)
    failures: list[str] = []

    if primary.answerability is not case.expected_answerability:
        failures.append(
            f"answerability {primary.answerability.value} != {case.expected_answerability.value}"
        )

    for fid, expected_cls in case.expected_classifications.items():
        item = by_id.get(fid)
        if item is not None and item.classification is expected_cls:
            cls_correct += 1
        else:
            actual_cls = None if item is None else item.classification.value
            failures.append(
                f"classification[{fid}]={actual_cls} != {expected_cls.value}"
            )

    returned_conflict_ids = {ctx.conflict.id for ctx in primary.conflicts}
    returned_open_ids = {
        ctx.conflict.id
        for ctx in primary.conflicts
        if ctx.conflict.status is ConflictStatus.OPEN
    }

    contradiction_expected = (
        case.expected_answerability is RetrievalAnswerability.UNRESOLVED_CONTRADICTION
    )
    contradiction_surfaced = False
    if contradiction_expected:
        contradiction_surfaced = (
            primary.answerability is RetrievalAnswerability.UNRESOLVED_CONTRADICTION
            and case.expected_open_conflict_ids.issubset(returned_open_ids)
        )
        if not contradiction_surfaced:
            failures.append("expected OPEN contradiction not surfaced")

    leaked_expected_retracted = all_confirmed_ids & case.expected_retracted_ids
    retracted_leaked = len(leaked_expected_retracted)
    retracted_expected = len(case.expected_retracted_ids)
    if retracted_leaked:
        failures.append(
            f"retracted_leaked={sorted(str(x) for x in leaked_expected_retracted)}"
        )
    if case.include_retracted_audit and case.expected_retracted_ids:
        audit_ids = {item.fact.id for item in primary.retracted_facts}
        missing_audit = case.expected_retracted_ids - audit_ids
        if missing_audit:
            failures.append(
                f"missing_audit_retracted={sorted(str(x) for x in missing_audit)}"
            )

    expected_conflicts = set(case.expected_conflict_ids)
    preserved_conflicts = len(expected_conflicts & returned_conflict_ids)
    if preserved_conflicts != len(expected_conflicts):
        missing = expected_conflicts - returned_conflict_ids
        failures.append(f"missing_conflicts={sorted(str(m) for m in missing)}")

    forbidden_confirmed_hits = all_confirmed_ids & case.forbidden_confirmed_ids
    if forbidden_confirmed_hits:
        failures.append(
            f"forbidden_confirmed={sorted(str(x) for x in forbidden_confirmed_hits)}"
        )

    forbidden_conflict_hits = returned_conflict_ids & case.forbidden_conflict_ids
    if forbidden_conflict_hits:
        failures.append(
            f"forbidden_conflicts={sorted(str(x) for x in forbidden_conflict_hits)}"
        )

    if not deterministic:
        failures.append("non-deterministic repeated retrieval")
    if precision_at_k < 1.0 or recall_at_k < 1.0:
        failures.append(f"P@K={precision_at_k:.2f}, R@K={recall_at_k:.2f}")

    return CaseEvaluationResult(
        scenario_id=case.scenario_id,
        passed=not failures,
        precision_at_k=precision_at_k,
        recall_at_k=recall_at_k,
        classifications_correct=cls_correct,
        classifications_total=cls_total,
        contradiction_expected=contradiction_expected,
        contradiction_surfaced=contradiction_surfaced,
        retracted_leaked=retracted_leaked,
        retracted_expected=retracted_expected,
        expected_conflicts_preserved=preserved_conflicts,
        expected_conflicts_total=len(expected_conflicts),
        deterministic_ranking=deterministic,
        failure_reasons=tuple(failures),
    )


def evaluate_suite(
    service: MemoryRetrievalService,
    cases: Iterable[BenchmarkCase],
    *,
    repeat_runs: int = 3,
) -> EvaluationReport:
    """Evaluate all benchmark cases and aggregate deterministic metrics."""
    case_results = tuple(
        evaluate_case(service, case, repeat_runs=repeat_runs) for case in cases
    )
    total_queries = len(case_results)

    mean_p = (
        sum(c.precision_at_k for c in case_results) / total_queries
        if total_queries
        else 1.0
    )
    mean_r = (
        sum(c.recall_at_k for c in case_results) / total_queries
        if total_queries
        else 1.0
    )

    cls_correct = sum(c.classifications_correct for c in case_results)
    cls_total = sum(c.classifications_total for c in case_results)
    cls_acc = cls_correct / cls_total if cls_total else 1.0

    contra_cases = [c for c in case_results if c.contradiction_expected]
    contra_surfaced = sum(1 for c in contra_cases if c.contradiction_surfaced)
    contra_rate = contra_surfaced / len(contra_cases) if contra_cases else 1.0

    retracted_leaked = sum(c.retracted_leaked for c in case_results)
    retracted_expected = sum(c.retracted_expected for c in case_results)
    retraction_leakage = (
        retracted_leaked / retracted_expected if retracted_expected else 0.0
    )

    conf_preserved = sum(c.expected_conflicts_preserved for c in case_results)
    conf_expected = sum(c.expected_conflicts_total for c in case_results)
    conflict_preservation = conf_preserved / conf_expected if conf_expected else 1.0

    det_queries = sum(1 for c in case_results if c.deterministic_ranking)
    det_rate = det_queries / total_queries if total_queries else 1.0

    failed = tuple(c.scenario_id for c in case_results if not c.passed)

    return EvaluationReport(
        total_queries=total_queries,
        mean_precision_at_k=mean_p,
        mean_recall_at_k=mean_r,
        temporal_classification_accuracy=cls_acc,
        classifications_correct=cls_correct,
        classifications_total=cls_total,
        contradiction_surfacing_rate=contra_rate,
        contradictions_surfaced=contra_surfaced,
        contradiction_cases_total=len(contra_cases),
        retraction_leakage_rate=retraction_leakage,
        retracted_leaked_total=retracted_leaked,
        retracted_expected_total=retracted_expected,
        relevant_conflict_preservation=conflict_preservation,
        conflicts_preserved_total=conf_preserved,
        conflicts_expected_total=conf_expected,
        ranking_determinism_rate=det_rate,
        deterministic_queries=det_queries,
        failed_scenarios=failed,
        case_results=case_results,
    )


# ---------------------------------------------------------------------------
# 15-Scenario Benchmark Dataset Construction
# ---------------------------------------------------------------------------


def _build_benchmark_suite(
    tmp_path: Path,
) -> tuple[MemoryRetrievalService, tuple[BenchmarkCase, ...]]:
    db = SQLiteDatabase(StorageConfig(database_path=tmp_path / "benchmark.sqlite3"))
    db.initialize()

    memories: list[MemoryRecord] = []
    conflicts: list[ConflictRecord] = []
    cases: list[BenchmarkCase] = []

    # 1 & 2. User current employment vs previous employment
    f_user_prev = _fact(
        subject="User",
        predicate="works_at",
        value="LegacySys",
        status=FactStatus.EXPIRED,
        valid_from=datetime(2019, 1, 1, tzinfo=timezone.utc),
        valid_until=datetime(2022, 6, 30, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    f_user_curr = _fact(
        subject="User",
        predicate="works_at",
        value="NovaTech",
        status=FactStatus.ACTIVE,
        valid_from=datetime(2024, 3, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    memories.extend(
        [
            _memory("I worked at LegacySys 2019-2022.", [f_user_prev]),
            _memory("I joined NovaTech in March 2024.", [f_user_curr]),
        ]
    )
    cases.append(
        BenchmarkCase(
            scenario_id="01_current_employment",
            query_text="Where do I currently work?",
            as_of=AS_OF_2026,
            expected_answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
            expected_confirmed_ids=frozenset({f_user_curr.id}),
            expected_classifications={
                f_user_curr.id: FactTemporalClassification.CURRENT_ACTIVE
            },
            limit=1,
        )
    )
    cases.append(
        BenchmarkCase(
            scenario_id="02_previous_employment",
            query_text="Where did I work previously?",
            as_of=AS_OF_2026,
            expected_answerability=RetrievalAnswerability.SUPPORTED_HISTORICAL,
            expected_confirmed_ids=frozenset({f_user_prev.id}),
            expected_classifications={
                f_user_prev.id: FactTemporalClassification.HISTORICAL
            },
            forbidden_confirmed_ids=frozenset({f_user_curr.id}),
        )
    )

    # 3. Historical location retrieval
    f_user_loc_hist = _fact(
        subject="User",
        predicate="lives_in",
        value="Chicago",
        status=FactStatus.SUPERSEDED,
        valid_from=datetime(2021, 1, 1, tzinfo=timezone.utc),
        valid_until=datetime(2023, 8, 31, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    f_user_loc_curr = _fact(
        subject="User",
        predicate="lives_in",
        value="Boston",
        status=FactStatus.ACTIVE,
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    memories.extend(
        [
            _memory("I lived in Chicago from 2021 to 2023.", [f_user_loc_hist]),
            _memory("I moved to Boston in 2024.", [f_user_loc_curr]),
        ]
    )
    cases.append(
        BenchmarkCase(
            scenario_id="03_historical_location",
            query_text="Where did I live in 2022?",
            as_of=AS_OF_2026,
            expected_answerability=RetrievalAnswerability.SUPPORTED_HISTORICAL,
            expected_confirmed_ids=frozenset({f_user_loc_hist.id}),
            expected_classifications={
                f_user_loc_hist.id: FactTemporalClassification.HISTORICAL
            },
            forbidden_confirmed_ids=frozenset({f_user_loc_curr.id}),
        )
    )

    # 4. Future-starting facts
    f_alice_future = _fact(
        subject="Alice",
        predicate="works_at",
        value="HorizonLab",
        status=FactStatus.ACTIVE,
        valid_from=datetime(2027, 2, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    memories.append(_memory("Alice starts at HorizonLab in Feb 2027.", [f_alice_future]))
    cases.append(
        BenchmarkCase(
            scenario_id="04_future_starting_fact",
            query_text="Where does Alice currently work?",
            as_of=AS_OF_2026,
            expected_answerability=RetrievalAnswerability.INSUFFICIENT_EVIDENCE,
            expected_confirmed_ids=frozenset(),
            forbidden_confirmed_ids=frozenset({f_alice_future.id}),
        )
    )

    # 5. Coarse month/year temporal precision
    f_bob_coarse = _fact(
        subject="Bob",
        predicate="lives_in",
        value="Seattle",
        status=FactStatus.ACTIVE,
        temporal_start=TemporalBound(
            raw_expression="2026",
            precision=TemporalPrecision.YEAR,
            earliest=datetime(2026, 1, 1, tzinfo=timezone.utc),
            latest=datetime(2026, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
            covers_full_unit=False,
        ),
        is_ongoing=True,
    )
    memories.append(_memory("Bob moved to Seattle sometime in 2026.", [f_bob_coarse]))
    cases.append(
        BenchmarkCase(
            scenario_id="05_coarse_year_precision",
            query_text="Where does Bob currently live?",
            as_of=AS_OF_2026,
            expected_answerability=RetrievalAnswerability.POSSIBLE_CURRENT,
            expected_confirmed_ids=frozenset({f_bob_coarse.id}),
            expected_classifications={
                f_bob_coarse.id: FactTemporalClassification.CURRENT_POSSIBLE
            },
        )
    )

    # 6. Active-but-ended facts
    f_carol_ended_active = _fact(
        subject="Carol",
        predicate="works_at",
        value="OldBank",
        status=FactStatus.ACTIVE,
        valid_from=datetime(2020, 1, 1, tzinfo=timezone.utc),
        valid_until=datetime(2022, 12, 31, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    memories.append(_memory("Carol worked at OldBank 2020-2022.", [f_carol_ended_active]))
    cases.append(
        BenchmarkCase(
            scenario_id="06_active_but_ended_fact",
            query_text="Where does Carol currently work?",
            as_of=AS_OF_2026,
            expected_answerability=RetrievalAnswerability.INSUFFICIENT_EVIDENCE,
            expected_confirmed_ids=frozenset({f_carol_ended_active.id}),
            expected_classifications={
                f_carol_ended_active.id: FactTemporalClassification.HISTORICAL
            },
        )
    )

    # 7. Explicit ongoing facts with unknown start
    f_dave_ongoing = _fact(
        subject="Dave",
        predicate="lives_in",
        value="Austin",
        status=FactStatus.ACTIVE,
        valid_from=None,
        valid_until=None,
        is_ongoing=True,
    )
    memories.append(_memory("Dave still lives in Austin.", [f_dave_ongoing]))
    cases.append(
        BenchmarkCase(
            scenario_id="07_explicit_ongoing_unknown_start",
            query_text="Where does Dave currently live?",
            as_of=AS_OF_2026,
            expected_answerability=RetrievalAnswerability.POSSIBLE_CURRENT,
            expected_confirmed_ids=frozenset({f_dave_ongoing.id}),
            expected_classifications={
                f_dave_ongoing.id: FactTemporalClassification.CURRENT_POSSIBLE
            },
        )
    )

    # 8. Conflicting current assertions (including unspecified is_ongoing)
    f_eve_miami = _fact(
        subject="Eve",
        predicate="lives_in",
        value="Miami",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
    )
    f_eve_denver = _fact(
        subject="Eve",
        predicate="lives_in",
        value="Denver",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
    )
    m_eve_a = _memory("Eve lives in Miami.", [f_eve_miami])
    m_eve_b = _memory("Eve lives in Denver.", [f_eve_denver])
    c_eve_open = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="Eve",
        predicate="lives_in",
        existing_fact=FactReference.from_record(m_eve_a, f_eve_miami),
        incoming_fact=FactReference.from_record(m_eve_b, f_eve_denver),
        temporal_comparison=_compare(f_eve_miami, f_eve_denver),
    )
    memories.extend([m_eve_a, m_eve_b])
    conflicts.append(c_eve_open)
    cases.append(
        BenchmarkCase(
            scenario_id="08_conflicting_current_assertions",
            query_text="Where does Eve currently live?",
            as_of=AS_OF_2026,
            expected_answerability=RetrievalAnswerability.UNRESOLVED_CONTRADICTION,
            expected_confirmed_ids=frozenset({f_eve_miami.id, f_eve_denver.id}),
            expected_classifications={
                f_eve_miami.id: FactTemporalClassification.CONFLICTING_UNRESOLVED,
                f_eve_denver.id: FactTemporalClassification.CONFLICTING_UNRESOLVED,
            },
            expected_open_conflict_ids=frozenset({c_eve_open.id}),
            expected_conflict_ids=frozenset({c_eve_open.id}),
        )
    )

    # 9. Retraction followed by reassertion
    f_frank_retracted = _fact(
        subject="Frank",
        predicate="works_at",
        value="WrongCorp",
        status=FactStatus.RETRACTED,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    f_frank_reasserted = _fact(
        subject="Frank",
        predicate="works_at",
        value="TrueCorp",
        status=FactStatus.ACTIVE,
        valid_from=datetime(2025, 2, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    memories.extend(
        [
            _memory("Frank wrong claim: WrongCorp.", [f_frank_retracted]),
            _memory("Actually Frank works at TrueCorp.", [f_frank_reasserted]),
        ]
    )
    cases.append(
        BenchmarkCase(
            scenario_id="09_retraction_then_reassertion",
            query_text="Where does Frank currently work?",
            as_of=AS_OF_2026,
            expected_answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
            expected_confirmed_ids=frozenset({f_frank_reasserted.id}),
            expected_retracted_ids=frozenset({f_frank_retracted.id}),
            expected_classifications={
                f_frank_reasserted.id: FactTemporalClassification.CURRENT_ACTIVE
            },
            forbidden_confirmed_ids=frozenset({f_frank_retracted.id}),
            include_retracted_audit=True,
        )
    )

    # 10. Multi-valued preferences or skills
    f_grace_py = _fact(
        subject="Grace",
        predicate="skill",
        value="Python",
        valid_from=datetime(2023, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    f_grace_sql = _fact(
        subject="Grace",
        predicate="skills",
        value="SQL",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    memories.append(_memory("Grace knows Python and SQL.", [f_grace_py, f_grace_sql]))
    cases.append(
        BenchmarkCase(
            scenario_id="10_multi_valued_skills",
            query_text="What skills does Grace have?",
            as_of=AS_OF_2026,
            expected_answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
            expected_confirmed_ids=frozenset({f_grace_py.id, f_grace_sql.id}),
            expected_classifications={
                f_grace_py.id: FactTemporalClassification.CURRENT_ACTIVE,
                f_grace_sql.id: FactTemporalClassification.CURRENT_ACTIVE,
            },
        )
    )

    # 11. Duplicate memories (MERGE_DUPLICATE preserves both records cleanly)
    f_henry_a = _fact(
        subject="Henry",
        predicate="works_at",
        value="Acme",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
        evidence="Henry joined Acme in Jan 2024",
    )
    f_henry_b = _fact(
        subject="Henry",
        predicate="employer",
        value="Acme",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
        evidence="Henry employer is Acme",
    )
    m_ha = _memory("Record A: Henry joined Acme in Jan 2024.", [f_henry_a])
    m_hb = _memory("Record B: Henry employer is Acme.", [f_henry_b])
    c_henry_dup = ConflictRecord(
        conflict_type=ConflictType.DUPLICATE,
        status=ConflictStatus.AUTO_RESOLVED,
        subject="Henry",
        predicate="employer",
        existing_fact=FactReference.from_record(m_ha, f_henry_a),
        incoming_fact=FactReference.from_record(m_hb, f_henry_b),
        temporal_comparison=_compare(f_henry_a, f_henry_b),
        decision=ResolutionDecision(
            action=ResolutionAction.MERGE_DUPLICATE,
            decided_by=ResolutionActor.SYSTEM,
            winning_fact_id=f_henry_a.id,
            affected_fact_ids=(f_henry_a.id, f_henry_b.id),
            rationale="Duplicate employment merged keeping both evidences.",
        ),
    )
    memories.extend([m_ha, m_hb])
    conflicts.append(c_henry_dup)
    cases.append(
        BenchmarkCase(
            scenario_id="11_duplicate_memories",
            query_text="Where does Henry currently work?",
            as_of=AS_OF_2026,
            expected_answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
            expected_confirmed_ids=frozenset({f_henry_a.id, f_henry_b.id}),
            expected_classifications={
                f_henry_a.id: FactTemporalClassification.CURRENT_ACTIVE,
                f_henry_b.id: FactTemporalClassification.CURRENT_ACTIVE,
            },
            expected_conflict_ids=frozenset({c_henry_dup.id}),
        )
    )

    # 12. Irrelevant conflicts must not contaminate answerability
    f_iris_work = _fact(
        subject="Iris",
        predicate="works_at",
        value="ClearCo",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    f_iris_loc_a = _fact(
        subject="Iris",
        predicate="lives_in",
        value="NYC",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
    )
    f_iris_loc_b = _fact(
        subject="Iris",
        predicate="lives_in",
        value="LA",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
    )
    m_iw = _memory("Iris works at ClearCo.", [f_iris_work])
    m_ila = _memory("Iris lives in NYC.", [f_iris_loc_a])
    m_ilb = _memory("Iris lives in LA.", [f_iris_loc_b])
    c_iris_unrelated = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="Iris",
        predicate="lives_in",
        existing_fact=FactReference.from_record(m_ila, f_iris_loc_a),
        incoming_fact=FactReference.from_record(m_ilb, f_iris_loc_b),
        temporal_comparison=_compare(f_iris_loc_a, f_iris_loc_b),
    )
    memories.extend([m_iw, m_ila, m_ilb])
    conflicts.append(c_iris_unrelated)
    cases.append(
        BenchmarkCase(
            scenario_id="12_irrelevant_conflict_isolated",
            query_text="Where does Iris currently work?",
            as_of=AS_OF_2026,
            expected_answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
            expected_confirmed_ids=frozenset({f_iris_work.id}),
            expected_classifications={
                f_iris_work.id: FactTemporalClassification.CURRENT_ACTIVE
            },
            forbidden_conflict_ids=frozenset({c_iris_unrelated.id, c_eve_open.id}),
        )
    )

    # 13. Superseded facts remain historically retrievable
    f_jack_old = _fact(
        subject="Jack",
        predicate="works_at",
        value="EarlyCo",
        status=FactStatus.SUPERSEDED,
        valid_from=datetime(2018, 1, 1, tzinfo=timezone.utc),
        valid_until=datetime(2020, 12, 31, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    f_jack_new = _fact(
        subject="Jack",
        predicate="works_at",
        value="LateCo",
        status=FactStatus.ACTIVE,
        valid_from=datetime(2022, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    m_jo = _memory("Jack worked at EarlyCo 2018-2020.", [f_jack_old])
    m_jn = _memory("Jack works at LateCo since 2022.", [f_jack_new])
    c_jack_sup = ConflictRecord(
        conflict_type=ConflictType.UPDATE,
        status=ConflictStatus.AUTO_RESOLVED,
        subject="Jack",
        predicate="works_at",
        existing_fact=FactReference.from_record(m_jo, f_jack_old),
        incoming_fact=FactReference.from_record(m_jn, f_jack_new),
        temporal_comparison=_compare(f_jack_old, f_jack_new),
        decision=ResolutionDecision(
            action=ResolutionAction.SUPERSEDE_EXISTING,
            decided_by=ResolutionActor.SYSTEM,
            winning_fact_id=f_jack_new.id,
            affected_fact_ids=(f_jack_old.id,),
            rationale="Superseded historical role.",
        ),
    )
    memories.extend([m_jo, m_jn])
    conflicts.append(c_jack_sup)
    cases.append(
        BenchmarkCase(
            scenario_id="13_superseded_historical_retrieval",
            query_text="Where did Jack work in 2019?",
            as_of=AS_OF_2026,
            expected_answerability=RetrievalAnswerability.SUPPORTED_HISTORICAL,
            expected_confirmed_ids=frozenset({f_jack_old.id}),
            expected_classifications={
                f_jack_old.id: FactTemporalClassification.HISTORICAL
            },
            expected_conflict_ids=frozenset({c_jack_sup.id}),
            forbidden_confirmed_ids=frozenset({f_jack_new.id}),
        )
    )

    # 14. EXPIRE_EXISTING queried before and after expiration
    f_kara_exp = _fact(
        subject="Kara",
        predicate="works_at",
        value="TermCo",
        status=FactStatus.EXPIRED,
        valid_from=datetime(2020, 1, 1, tzinfo=timezone.utc),
        valid_until=datetime(2021, 12, 31, 23, 59, 59, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    f_kara_term = _fact(
        subject="Kara",
        predicate="works_at",
        value="TermCo",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
        valid_until=datetime(2021, 12, 31, 23, 59, 59, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    m_ke = _memory("Kara joined TermCo Jan 2020.", [f_kara_exp])
    m_kt = _memory("Kara left TermCo Dec 2021.", [f_kara_term])
    c_kara_exp = ConflictRecord(
        conflict_type=ConflictType.TERMINATION,
        status=ConflictStatus.AUTO_RESOLVED,
        subject="Kara",
        predicate="works_at",
        existing_fact=FactReference.from_record(m_ke, f_kara_exp),
        incoming_fact=FactReference.from_record(m_kt, f_kara_term),
        temporal_comparison=_compare(f_kara_exp, f_kara_term),
        decision=ResolutionDecision(
            action=ResolutionAction.EXPIRE_EXISTING,
            decided_by=ResolutionActor.SYSTEM,
            winning_fact_id=None,
            affected_fact_ids=(f_kara_exp.id,),
            rationale="Expired TermCo employment.",
        ),
    )
    memories.extend([m_ke, m_kt])
    conflicts.append(c_kara_exp)
    cases.append(
        BenchmarkCase(
            scenario_id="14a_expire_existing_before_end",
            query_text="Where does Kara currently work?",
            as_of=AS_OF_MID_2021,
            expected_answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
            expected_confirmed_ids=frozenset({f_kara_exp.id}),
            expected_classifications={
                f_kara_exp.id: FactTemporalClassification.CURRENT_ACTIVE
            },
            expected_conflict_ids=frozenset({c_kara_exp.id}),
            limit=1,
        )
    )
    cases.append(
        BenchmarkCase(
            scenario_id="14b_expire_existing_after_end",
            query_text="Where does Kara currently work?",
            as_of=AS_OF_2026,
            expected_answerability=RetrievalAnswerability.INSUFFICIENT_EVIDENCE,
            expected_confirmed_ids=frozenset({f_kara_exp.id, f_kara_term.id}),
            expected_classifications={
                f_kara_exp.id: FactTemporalClassification.HISTORICAL,
                f_kara_term.id: FactTemporalClassification.HISTORICAL,
            },
            expected_conflict_ids=frozenset({c_kara_exp.id}),
        )
    )

    # 15. Tentative facts cannot independently support an answer
    f_liam_tentative = _fact(
        subject="Liam",
        predicate="works_at",
        value="UnsureCo",
        status=FactStatus.TENTATIVE,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    memories.append(_memory("Liam might work at UnsureCo.", [f_liam_tentative]))
    cases.append(
        BenchmarkCase(
            scenario_id="15_tentative_fact_insufficient",
            query_text="Where does Liam currently work?",
            as_of=AS_OF_2026,
            expected_answerability=RetrievalAnswerability.INSUFFICIENT_EVIDENCE,
            expected_confirmed_ids=frozenset({f_liam_tentative.id}),
            expected_classifications={
                f_liam_tentative.id: FactTemporalClassification.TENTATIVE
            },
        )
    )

    _persist(db, memories=memories, conflicts=conflicts)
    return MemoryRetrievalService(database=db), tuple(cases)


# ---------------------------------------------------------------------------
# Benchmark Suite Test & Report Verification
# ---------------------------------------------------------------------------


def test_stage6_3_benchmark_suite_and_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    service, cases = _build_benchmark_suite(tmp_path)
    assert len(cases) == 16  # 15 benchmark scenarios (scenario 14 splits 14a/14b)

    report = evaluate_suite(service, cases, repeat_runs=3)
    formatted = report.format_report()
    with capsys.disabled():
        print("\n" + formatted)

    assert report.failed_scenarios == ()
    assert report.total_queries == 16
    assert report.mean_precision_at_k == pytest.approx(1.0)
    assert report.mean_recall_at_k == pytest.approx(1.0)
    assert report.temporal_classification_accuracy == pytest.approx(1.0)
    assert report.contradiction_surfacing_rate == pytest.approx(1.0)
    assert report.retraction_leakage_rate == 0.0
    assert report.retracted_leaked_total == 0
    assert report.retracted_expected_total == 1
    assert report.relevant_conflict_preservation == pytest.approx(1.0)
    assert report.ranking_determinism_rate == pytest.approx(1.0)
    assert "Mean Precision@K" in formatted
    assert "Retraction Leakage Rate" in formatted
    assert "(0/1)" in formatted


def test_evaluation_metrics_handle_zero_denominators_cleanly(tmp_path: Path) -> None:
    db = SQLiteDatabase(StorageConfig(database_path=tmp_path / "empty.sqlite3"))
    db.initialize()
    service = MemoryRetrievalService(database=db)

    # Empty DB, non-contradiction case -> contradiction denominator 0,
    # expected retracted 0, expected conflicts 0, expected confirmed 0.
    empty_case = BenchmarkCase(
        scenario_id="empty_zero_denominators",
        query_text="Where do I work?",
        as_of=AS_OF_2026,
        expected_answerability=RetrievalAnswerability.INSUFFICIENT_EVIDENCE,
    )
    report_empty = evaluate_suite(service, [empty_case], repeat_runs=2)
    assert report_empty.mean_precision_at_k == 1.0
    assert report_empty.mean_recall_at_k == 1.0
    assert report_empty.temporal_classification_accuracy == 1.0
    assert report_empty.contradiction_surfacing_rate == 1.0
    assert report_empty.retracted_expected_total == 0
    assert report_empty.retracted_leaked_total == 0
    assert report_empty.retraction_leakage_rate == 0.0
    assert report_empty.relevant_conflict_preservation == 1.0
    assert report_empty.ranking_determinism_rate == 1.0

    # Zero-case suite
    report_zero = evaluate_suite(service, (), repeat_runs=2)
    assert report_zero.total_queries == 0
    assert report_zero.retracted_expected_total == 0
    assert report_zero.retraction_leakage_rate == 0.0
    assert report_zero.failed_scenarios == ()


def test_retraction_leakage_metric_detects_retracted_id_in_confirmed_facts_and_audit_isolation(
    tmp_path: Path,
) -> None:
    """Metric must flag any expected retracted fact ID appearing in confirmed facts."""
    db = SQLiteDatabase(StorageConfig(database_path=tmp_path / "retraction_metric.sqlite3"))
    db.initialize()

    retracted_fact = _fact(
        subject="User",
        predicate="works_at",
        value="WithdrawnCo",
        status=FactStatus.RETRACTED,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    active_fact = _fact(
        subject="User",
        predicate="works_at",
        value="ConfirmedCo",
        status=FactStatus.ACTIVE,
        valid_from=datetime(2025, 2, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    _persist(
        db,
        memories=[
            _memory("Retracted WithdrawnCo.", [retracted_fact]),
            _memory("Confirmed ConfirmedCo.", [active_fact]),
        ],
    )

    real_svc = MemoryRetrievalService(database=db)
    audit_case = BenchmarkCase(
        scenario_id="real_audit_check",
        query_text="Where do I currently work?",
        as_of=AS_OF_2026,
        expected_answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
        expected_confirmed_ids=frozenset({active_fact.id}),
        expected_retracted_ids=frozenset({retracted_fact.id}),
        expected_classifications={
            active_fact.id: FactTemporalClassification.CURRENT_ACTIVE
        },
        forbidden_confirmed_ids=frozenset({retracted_fact.id}),
        include_retracted_audit=True,
    )

    # Real retrieval keeps retracted_fact in retracted_facts only (0/1 leaked).
    real_res = real_svc.retrieve_text(
        audit_case.query_text,
        as_of=AS_OF_2026,
        include_retracted_audit=True,
    )
    assert [i.fact.id for i in real_res.facts] == [active_fact.id]
    assert [i.fact.id for i in real_res.retracted_facts] == [retracted_fact.id]

    clean_report = evaluate_suite(real_svc, [audit_case], repeat_runs=2)
    assert clean_report.retracted_leaked_total == 0
    assert clean_report.retracted_expected_total == 1
    assert clean_report.retraction_leakage_rate == 0.0
    assert clean_report.failed_scenarios == ()

    # Simulated buggy retriever that places the retracted fact ID inside confirmed facts.
    from app.retrieval.models import RetrievalResult as _RetrievalResult
    from app.retrieval.models import RetrievedFactItem as _RetrievedFactItem
    from app.retrieval.models import ScoreBreakdown as _ScoreBreakdown

    leaked_fact_as_active = retracted_fact.model_copy(
        update={"status": FactStatus.ACTIVE}
    )
    leaked_item = _RetrievedFactItem(
        fact=leaked_fact_as_active,
        memory_id=uuid4(),
        memory_original_text="Retracted WithdrawnCo.",
        memory_created_at=AS_OF_2026,
        memory_source=MemorySource.USER_INPUT,
        canonical_predicate="employer",
        classification=FactTemporalClassification.CURRENT_ACTIVE,
        score=_ScoreBreakdown(
            subject=1.0,
            predicate=1.0,
            lexical=0.0,
            temporal=1.0,
            status=1.0,
            conflict=1.0,
            confidence_tie_breaker=0.9,
        ),
    )
    good_item = real_res.facts[0]

    class _LeakyService:
        def retrieve_text(
            self,
            query_text: str,
            *,
            as_of: datetime | None = None,
            limit: int = 10,
            include_retracted_audit: bool = False,
        ) -> _RetrievalResult:
            parsed = parse_retrieval_query(
                query_text,
                as_of=as_of,
                limit=limit,
                include_retracted_audit=include_retracted_audit,
            )
            return _RetrievalResult(
                query=parsed,
                answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
                facts=(good_item, leaked_item),
            )

    leaky_report = evaluate_suite(_LeakyService(), [audit_case], repeat_runs=2)  # type: ignore[arg-type]
    assert leaky_report.retracted_leaked_total == 1
    assert leaky_report.retracted_expected_total == 1
    assert leaky_report.retraction_leakage_rate == pytest.approx(1.0)
    assert leaky_report.failed_scenarios == ("real_audit_check",)
    assert "(1/1)" in leaky_report.format_report()


# ---------------------------------------------------------------------------
# Architectural Invariant & Regression Tests
# ---------------------------------------------------------------------------


def test_named_subject_lexical_token_does_not_leak_unrelated_open_conflicts(
    tmp_path: Path,
) -> None:
    """Regression test: querying '<Name> work' must not pull '<Name> lives_in' OPEN conflicts."""
    db = SQLiteDatabase(StorageConfig(database_path=tmp_path / "subject_pred_isolation.sqlite3"))
    db.initialize()

    f_work = _fact(
        subject="Iris",
        predicate="works_at",
        value="ClearCo",
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
    )
    f_loc_a = _fact(
        subject="Iris",
        predicate="lives_in",
        value="NYC",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
    )
    f_loc_b = _fact(
        subject="Iris",
        predicate="lives_in",
        value="LA",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
    )
    m_w = _memory("Iris works at ClearCo.", [f_work])
    m_a = _memory("Iris lives in NYC.", [f_loc_a])
    m_b = _memory("Iris lives in LA.", [f_loc_b])
    c_loc = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="Iris",
        predicate="lives_in",
        existing_fact=FactReference.from_record(m_a, f_loc_a),
        incoming_fact=FactReference.from_record(m_b, f_loc_b),
        temporal_comparison=_compare(f_loc_a, f_loc_b),
    )
    _persist(db, memories=[m_w, m_a, m_b], conflicts=[c_loc])

    res = MemoryRetrievalService(database=db).retrieve_text(
        "Where does Iris currently work?", as_of=AS_OF_2026
    )
    assert res.answerability is RetrievalAnswerability.SUPPORTED_CURRENT
    assert [i.fact.id for i in res.facts] == [f_work.id]
    assert res.conflicts == ()


def test_disjoint_open_conflict_with_empty_seeds_does_not_contaminate_historical_query(
    tmp_path: Path,
) -> None:
    """Regression test: 2025 OPEN conflict must not pollute an empty 2020 POINT_OR_RANGE query."""
    db = SQLiteDatabase(StorageConfig(database_path=tmp_path / "disjoint_open.sqlite3"))
    db.initialize()

    f_2025_a = _fact(
        subject="User",
        predicate="lives_in",
        value="Boston",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
    )
    f_2025_b = _fact(
        subject="User",
        predicate="lives_in",
        value="Seattle",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
    )
    m_a = _memory("Moved to Boston in 2025.", [f_2025_a])
    m_b = _memory("Moved to Seattle in 2025.", [f_2025_b])
    c_2025 = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="lives_in",
        existing_fact=FactReference.from_record(m_a, f_2025_a),
        incoming_fact=FactReference.from_record(m_b, f_2025_b),
        temporal_comparison=_compare(f_2025_a, f_2025_b),
    )
    _persist(db, memories=[m_a, m_b], conflicts=[c_2025])

    svc = MemoryRetrievalService(database=db)
    res_2020 = svc.retrieve_text("Where did I live in 2020?", as_of=AS_OF_2026)

    assert res_2020.facts == ()
    assert res_2020.conflicts == ()
    assert res_2020.answerability is RetrievalAnswerability.INSUFFICIENT_EVIDENCE


def test_ranking_is_invariant_to_candidate_order_and_created_at() -> None:
    """Permuting retriever candidate order or inverting created_at cannot change ranking."""
    f1 = _fact(
        subject="User",
        predicate="skill",
        value="Rust",
        valid_from=datetime(2025, 6, 1, tzinfo=timezone.utc),
        is_ongoing=True,
        confidence=0.80,
    )
    f2 = _fact(
        subject="User",
        predicate="skill",
        value="Python",
        valid_from=datetime(2021, 1, 1, tzinfo=timezone.utc),
        is_ongoing=True,
        confidence=0.80,
    )
    f3 = _fact(
        subject="User",
        predicate="skill",
        value="Go",
        valid_from=datetime(2025, 6, 1, tzinfo=timezone.utc),
        is_ongoing=True,
        confidence=0.95,
    )

    m_old_ts = _memory(
        "Older created_at memory.",
        [f1],
        created_at=datetime(2020, 1, 1, tzinfo=timezone.utc),
    )
    m_mid_ts = _memory(
        "Newer created_at for older valid fact.",
        [f2],
        created_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
    )
    m_hi_conf = _memory(
        "High confidence same valid start.",
        [f3],
        created_at=datetime(2021, 5, 1, tzinfo=timezone.utc),
    )
    all_pairs = [(m_old_ts, f1), (m_mid_ts, f2), (m_hi_conf, f3)]

    class _PermutedRetriever:
        def __init__(self, pairs: list[tuple[MemoryRecord, ExtractedFact]]) -> None:
            self._pairs = pairs

        def retrieve_candidates(
            self,
            query: RetrievalQuery,
            *,
            predicate_registry: PredicateRegistry,
        ) -> CandidateBundle:
            candidates = tuple(
                RetrievedCandidateFact(
                    fact=fact,
                    memory=mem,
                    canonical_predicate=predicate_registry.canonicalize(fact.predicate),
                    predicate_norm=normalize_predicate_key(fact.predicate),
                    subject_norm=normalize_subject_key(fact.subject),
                )
                for mem, fact in self._pairs
            )
            return CandidateBundle(
                candidates=candidates,
                conflicts_by_fact_id={},
                all_facts_by_id={c.fact.id: c for c in candidates},
                total_facts_inspected=len(candidates),
            )

    query = parse_retrieval_query("What skills do I have?", as_of=AS_OF_2026)
    baseline = MemoryRetrievalService(
        retriever=_PermutedRetriever(all_pairs)
    ).retrieve(query)

    # Higher confidence breaks tie between f3 (Go, 0.95) and f1 (Rust, 0.80),
    # while more recent valid_from puts f1 ahead of f2 (Python) despite older created_at.
    assert [i.fact.value for i in baseline.facts] == ["Go", "Rust", "Python"]
    assert baseline.facts[0].score.total_score == pytest.approx(
        baseline.facts[1].score.total_score
    )

    rng = random.Random(42)
    for _ in range(5):
        shuffled = list(all_pairs)
        rng.shuffle(shuffled)
        res = MemoryRetrievalService(retriever=_PermutedRetriever(shuffled)).retrieve(
            query
        )
        assert [i.fact.id for i in res.facts] == [i.fact.id for i in baseline.facts]


def test_temporal_precision_atomic_expansion_dedup_and_no_writes(
    tmp_path: Path,
) -> None:
    db = SQLiteDatabase(StorageConfig(database_path=tmp_path / "invariants.sqlite3"))
    db.initialize()

    # Coarse year bound + retracted item + two OPEN conflicts sharing a hub
    f_hub = _fact(
        subject="User",
        predicate="lives_in",
        value="HubCity",
        status=FactStatus.CONFLICTING,
        temporal_start=TemporalBound(
            raw_expression="2025",
            precision=TemporalPrecision.YEAR,
            earliest=datetime(2025, 1, 1, tzinfo=timezone.utc),
            latest=datetime(2025, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
            covers_full_unit=False,
        ),
        is_ongoing=None,
    )
    f_alt = _fact(
        subject="User",
        predicate="lives_in",
        value="AltCity",
        status=FactStatus.CONFLICTING,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=None,
    )
    f_ret = _fact(
        subject="User",
        predicate="lives_in",
        value="RetractedCity",
        status=FactStatus.RETRACTED,
        valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
        is_ongoing=False,
    )
    m_hub = _memory("HubCity in 2025.", [f_hub])
    m_alt = _memory("AltCity in 2025.", [f_alt])
    m_ret = _memory("RetractedCity retracted.", [f_ret])
    c_active = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="lives_in",
        existing_fact=FactReference.from_record(m_hub, f_hub),
        incoming_fact=FactReference.from_record(m_alt, f_alt),
        temporal_comparison=_compare(f_hub, f_alt),
    )
    c_with_ret = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="lives_in",
        existing_fact=FactReference.from_record(m_hub, f_hub),
        incoming_fact=FactReference.from_record(m_ret, f_ret),
        temporal_comparison=_compare(f_hub, f_ret),
    )
    _persist(db, memories=[m_hub, m_alt, m_ret], conflicts=[c_active, c_with_ret])

    write_flags: list[bool] = []

    class _SpyUoW(SQLiteUnitOfWork):
        def _begin_write(self) -> None:
            write_flags.append(True)
            super()._begin_write()

    with sqlite3.connect(db.config.database_path) as raw_conn:
        before_ver = raw_conn.execute("PRAGMA data_version").fetchone()[0]

    svc = MemoryRetrievalService(unit_of_work_factory=lambda: _SpyUoW(db.config))
    res = svc.retrieve_text(
        "Where did I live in 2025?",
        as_of=AS_OF_2026,
        limit=1,
        include_retracted_audit=True,
    )

    # 1. Zero DB writes or write transactions
    assert write_flags == []
    with sqlite3.connect(db.config.database_path) as raw_conn:
        after_ver = raw_conn.execute("PRAGMA data_version").fetchone()[0]
    assert after_ver == before_ver

    # 2. Temporal precision preserved cleanly on query + fact comparison
    assert res.query.temporal_constraint is not None
    assert res.query.temporal_constraint.start_precision is TemporalPrecision.YEAR
    hub_item = next(i for i in res.facts if i.fact.id == f_hub.id)
    assert hub_item.temporal_comparison is not None
    assert hub_item.temporal_comparison.left_envelope.start_precision is TemporalPrecision.YEAR

    # 3. Atomic conflict expansion exceeds limit=1 cleanly, deduplicates hub,
    #    never leaks RETRACTED facts into confirmed results.
    assert len(res.facts) == 2
    assert {i.fact.id for i in res.facts} == {f_hub.id, f_alt.id}
    assert set(hub_item.conflict_ids) == {c_active.id, c_with_ret.id}
    assert [i.fact.id for i in res.retracted_facts] == [f_ret.id]
    assert res.answerability is RetrievalAnswerability.UNRESOLVED_CONTRADICTION


def test_stage6_3_retrieval_subprocess_no_gemini_or_dotenv_import(tmp_path: Path) -> None:
    backend_dir = str(Path(__file__).resolve().parents[1])
    db_path = tmp_path / "eval_isolated.sqlite3"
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
        "MemoryRetrievalService(database=db).retrieve_text('Where do I currently work?'); "
        "forbidden = ['app.memory.extraction', 'google.genai', 'dotenv']; "
        "loaded = [m for m in forbidden if any(name == m or name.startswith(m + '.') for name in sys.modules)]; "
        "assert not loaded, f'Forbidden imports loaded: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
