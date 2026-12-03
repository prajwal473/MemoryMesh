"""Unit tests for Stage 6.1 retrieval models and deterministic query parser."""

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.conflict.registry import DEFAULT_PREDICATE_REGISTRY
from app.models.conflict import ConflictRecord, ConflictStatus, ConflictType, FactReference
from app.models.memory import (
    ExtractedFact,
    FactStatus,
    MemoryRecord,
    MemorySource,
    TemporalBound,
    TemporalPrecision,
)
from app.retrieval import (
    SCORE_WEIGHT_CONFLICT,
    SCORE_WEIGHT_LEXICAL,
    SCORE_WEIGHT_PREDICATE,
    SCORE_WEIGHT_STATUS,
    SCORE_WEIGHT_SUBJECT,
    SCORE_WEIGHT_TEMPORAL,
    FactTemporalClassification,
    RetrievalAnswerability,
    RetrievalQuery,
    RetrievalResult,
    RetrievalWarning,
    RetrievedConflictContext,
    RetrievedFactItem,
    ScoreBreakdown,
    TemporalConstraint,
    TemporalIntent,
    parse_retrieval_query,
)
from app.temporal.intervals import TemporalIntervalService


FIXED_AS_OF = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)


def _make_fact(
    *,
    subject: str = "User",
    predicate: str = "works_at",
    value: str = "Acme Corp",
    status: FactStatus = FactStatus.ACTIVE,
) -> ExtractedFact:
    return ExtractedFact(
        id=uuid4(),
        subject=subject,
        predicate=predicate,
        value=value,
        status=status,
        confidence=0.95,
        evidence=f"{subject} {predicate} {value}",
    )


def _make_retrieved_item(
    *,
    fact: ExtractedFact | None = None,
    classification: FactTemporalClassification = FactTemporalClassification.CURRENT_ACTIVE,
    score: ScoreBreakdown | None = None,
    conflict_ids: tuple = (),
) -> RetrievedFactItem:
    selected_fact = fact or _make_fact()
    return RetrievedFactItem(
        fact=selected_fact,
        memory_id=uuid4(),
        memory_original_text="I work at Acme Corp.",
        memory_created_at=FIXED_AS_OF,
        memory_source=MemorySource.USER_INPUT,
        canonical_predicate=selected_fact.predicate,
        classification=classification,
        conflict_ids=conflict_ids,
        score=score
        or ScoreBreakdown(
            subject=1.0,
            predicate=1.0,
            lexical=0.5,
            temporal=1.0,
            status=1.0,
            conflict=1.0,
            confidence_tie_breaker=0.95,
        ),
    )


def test_query_normalization_and_validation() -> None:
    raw_query = "  Ｗｈｅｒｅ\t\tdo   I\u00a0work   today?  "
    parsed = parse_retrieval_query(raw_query, as_of=FIXED_AS_OF)

    assert parsed.original_query == raw_query
    assert parsed.normalized_query == "Where do I work today?"
    assert parsed.temporal_intent is TemporalIntent.CURRENT

    for bad_query in ("", "   ", "\t\n"):
        with pytest.raises(ValueError):
            parse_retrieval_query(bad_query)

    with pytest.raises(TypeError):
        parse_retrieval_query(123)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "query_text",
    [
        "Where do I currently work?",
        "Where am I currently working?",
        "Where do I live now?",
        "What is my job today?",
        "What is my role at present?",
        "What am I working on these days?",
        "What is my current role?",
    ],
)
def test_current_temporal_intent_detection(query_text: str) -> None:
    parsed = parse_retrieval_query(query_text, as_of=FIXED_AS_OF)

    assert parsed.temporal_intent is TemporalIntent.CURRENT
    assert parsed.temporal_constraint is None
    assert parsed.as_of == FIXED_AS_OF


@pytest.mark.parametrize(
    "query_text",
    [
        "Where did I work previously?",
        "Where did I formerly live?",
        "Where did I used to work?",
        "What was my role earlier?",
        "Where did I live in the past?",
        "What was my job before?",
    ],
)
def test_historical_temporal_intent_detection(query_text: str) -> None:
    parsed = parse_retrieval_query(query_text, as_of=FIXED_AS_OF)

    assert parsed.temporal_intent is TemporalIntent.HISTORICAL
    assert parsed.temporal_constraint is None


def test_year_precision_constraint_preserves_year_bounds() -> None:
    parsed = parse_retrieval_query("Where did I live in 2022?", as_of=FIXED_AS_OF)

    assert parsed.temporal_intent is TemporalIntent.POINT_OR_RANGE
    constraint = parsed.temporal_constraint
    assert constraint is not None
    assert constraint.raw_expression == "2022"
    assert constraint.start_precision is TemporalPrecision.YEAR
    assert constraint.end_precision is TemporalPrecision.YEAR
    assert constraint.start_bound is not None
    assert constraint.end_bound is not None
    assert constraint.start_bound.earliest == datetime(2022, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    assert constraint.start_bound.latest == datetime(2022, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc)
    assert constraint.start_bound.covers_full_unit is True
    assert constraint.end_bound.covers_full_unit is True
    assert constraint.target_envelope is not None
    assert constraint.target_envelope.start_earliest == datetime(2022, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    assert constraint.target_envelope.end_latest == datetime(2022, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc)
    assert "user" in parsed.subject_hints
    assert "location" in parsed.predicate_hints
    assert "lives_in" in parsed.predicate_surface_keys


@pytest.mark.parametrize(
    ("query_text", "expected_year", "expected_month", "expected_last_day"),
    [
        ("Where did I work in 2025-03?", 2025, 3, 31),
        ("What happened in March 2025?", 2025, 3, 31),
        ("Where did I travel in Jan 2024?", 2024, 1, 31),
        ("What was I doing in February 2024?", 2024, 2, 29),
    ],
)
def test_month_precision_constraint_preserves_month_bounds(
    query_text: str,
    expected_year: int,
    expected_month: int,
    expected_last_day: int,
) -> None:
    parsed = parse_retrieval_query(query_text, as_of=FIXED_AS_OF)

    assert parsed.temporal_intent is TemporalIntent.POINT_OR_RANGE
    constraint = parsed.temporal_constraint
    assert constraint is not None
    assert constraint.start_precision is TemporalPrecision.MONTH
    assert constraint.end_precision is TemporalPrecision.MONTH
    assert constraint.start_bound is not None
    assert constraint.start_bound.covers_full_unit is True
    assert constraint.start_bound.earliest == datetime(
        expected_year, expected_month, 1, 0, 0, 0, tzinfo=timezone.utc
    )
    assert constraint.start_bound.latest == datetime(
        expected_year,
        expected_month,
        expected_last_day,
        23,
        59,
        59,
        999999,
        tzinfo=timezone.utc,
    )


def test_invalid_month_rejected() -> None:
    with pytest.raises(ValueError, match="month"):
        parse_retrieval_query("Where did I live in 2025-13?")


def test_exact_date_and_iso_timestamp_constraints() -> None:
    date_parsed = parse_retrieval_query("What did I report on 2026-03-15?", as_of=FIXED_AS_OF)
    assert date_parsed.temporal_intent is TemporalIntent.POINT_OR_RANGE
    date_constraint = date_parsed.temporal_constraint
    assert date_constraint is not None
    assert date_constraint.start_precision is TemporalPrecision.EXACT
    assert date_constraint.end_precision is TemporalPrecision.EXACT
    assert date_constraint.start_bound is not None
    assert date_constraint.start_bound.asserted_date == datetime(2026, 3, 15, 0, 0, 0, tzinfo=timezone.utc)
    assert date_constraint.start_bound.earliest == datetime(2026, 3, 15, 0, 0, 0, tzinfo=timezone.utc)
    assert date_constraint.start_bound.latest == datetime(2026, 3, 15, 23, 59, 59, 999999, tzinfo=timezone.utc)
    assert date_constraint.target_envelope is not None
    assert date_constraint.target_envelope.is_open_ended is False

    iso_parsed = parse_retrieval_query(
        "What changed at 2026-03-15T14:30:00+05:30?",
        as_of=FIXED_AS_OF,
    )
    iso_constraint = iso_parsed.temporal_constraint
    assert iso_constraint is not None
    assert iso_constraint.start_precision is TemporalPrecision.EXACT
    assert iso_constraint.start_bound is not None
    assert iso_constraint.start_bound.asserted_date == datetime(2026, 3, 15, 9, 0, 0, tzinfo=timezone.utc)


def test_date_range_and_open_ended_since_constraints() -> None:
    between_years = parse_retrieval_query("Where did I work between 2020 and 2023?", as_of=FIXED_AS_OF)
    c1 = between_years.temporal_constraint
    assert between_years.temporal_intent is TemporalIntent.POINT_OR_RANGE
    assert c1 is not None
    assert c1.start_precision is TemporalPrecision.YEAR
    assert c1.end_precision is TemporalPrecision.YEAR
    assert c1.target_envelope is not None
    assert c1.target_envelope.start_earliest == datetime(2020, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    assert c1.target_envelope.end_latest == datetime(2023, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc)
    assert c1.target_envelope.is_open_ended is False

    month_range = parse_retrieval_query("Where did I live from 2021-03 to 2022-06?", as_of=FIXED_AS_OF)
    c2 = month_range.temporal_constraint
    assert c2 is not None
    assert c2.start_precision is TemporalPrecision.MONTH
    assert c2.end_precision is TemporalPrecision.MONTH
    assert c2.target_envelope is not None
    assert c2.target_envelope.start_earliest == datetime(2021, 3, 1, 0, 0, 0, tzinfo=timezone.utc)
    assert c2.target_envelope.end_latest == datetime(2022, 6, 30, 23, 59, 59, 999999, tzinfo=timezone.utc)

    dash_range = parse_retrieval_query("Jobs during 2019-2021", as_of=FIXED_AS_OF)
    c3 = dash_range.temporal_constraint
    assert c3 is not None
    assert c3.target_envelope is not None
    assert c3.target_envelope.start_earliest == datetime(2019, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    assert c3.target_envelope.end_latest == datetime(2021, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc)

    since_parsed = parse_retrieval_query("Where have I lived since 2023?", as_of=FIXED_AS_OF)
    c4 = since_parsed.temporal_constraint
    assert since_parsed.temporal_intent is TemporalIntent.POINT_OR_RANGE
    assert c4 is not None
    assert c4.start_precision is TemporalPrecision.YEAR
    assert c4.end_precision is TemporalPrecision.UNKNOWN
    assert c4.end_bound is None
    assert c4.target_envelope is not None
    assert c4.target_envelope.start_earliest == datetime(2023, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    assert c4.target_envelope.is_open_ended is True

    with pytest.raises(ValueError, match="precede"):
        parse_retrieval_query("Where did I work between 2024 and 2021?", as_of=FIXED_AS_OF)


def test_subject_predicate_hints_and_example_queries() -> None:
    work = parse_retrieval_query("Where do I work?", as_of=FIXED_AS_OF)
    assert work.subject_hints == ("user",)
    assert "employer" in work.predicate_hints
    assert "works_at" in work.predicate_surface_keys
    assert work.temporal_intent is TemporalIntent.ANY

    work_prev = parse_retrieval_query("Where did I work previously?", as_of=FIXED_AS_OF)
    assert work_prev.subject_hints == ("user",)
    assert "employer" in work_prev.predicate_hints
    assert work_prev.temporal_intent is TemporalIntent.HISTORICAL

    role = parse_retrieval_query("What is my current role?", as_of=FIXED_AS_OF)
    assert role.subject_hints == ("user",)
    assert "role" in role.predicate_hints
    assert role.temporal_intent is TemporalIntent.CURRENT

    skills = parse_retrieval_query("What skills do I have?", as_of=FIXED_AS_OF)
    assert skills.subject_hints == ("user",)
    assert "skill" in skills.predicate_hints
    assert "skills" in skills.predicate_surface_keys

    lived_2022 = parse_retrieval_query("Where did I live in 2022?", as_of=FIXED_AS_OF)
    assert lived_2022.subject_hints == ("user",)
    assert "location" in lived_2022.predicate_hints
    assert "lives_in" in lived_2022.predicate_surface_keys
    assert lived_2022.temporal_intent is TemporalIntent.POINT_OR_RANGE

    third_person = parse_retrieval_query("Where does Alice work?", as_of=FIXED_AS_OF)
    assert "alice" in third_person.subject_hints
    assert "user" not in third_person.subject_hints
    assert "employer" in third_person.predicate_hints

    explicit = parse_retrieval_query(
        "What about that?",
        subject="Bob",
        predicate="works_at",
        as_of=FIXED_AS_OF,
    )
    assert explicit.subject_hints == ("bob",)
    canonical_employer = DEFAULT_PREDICATE_REGISTRY.canonicalize("works_at")
    assert canonical_employer in explicit.predicate_hints

    unknown = parse_retrieval_query("What is my passport expiration policy?", as_of=FIXED_AS_OF)
    assert "passport" in unknown.lexical_tokens
    assert "expiration" in unknown.lexical_tokens
    assert "policy" in unknown.lexical_tokens
    assert unknown.subject_hints == ("user",)


def test_as_of_and_limit_validation() -> None:
    plus_530 = timezone(timedelta(hours=5, minutes=30))
    aware_dt = datetime(2026, 12, 3, 17, 30, tzinfo=plus_530)

    parsed = parse_retrieval_query("Where do I work?", as_of=aware_dt, limit=25)
    assert parsed.as_of == datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    assert parsed.as_of.tzinfo == timezone.utc
    assert parsed.limit == 25

    default_parsed = parse_retrieval_query("Where do I work?")
    assert default_parsed.as_of.tzinfo == timezone.utc

    naive_dt = datetime(2026, 12, 3, 12, 0)
    with pytest.raises(ValueError, match="timezone-aware"):
        parse_retrieval_query("Where do I work?", as_of=naive_dt)
    with pytest.raises(ValidationError):
        RetrievalQuery(
            original_query="Where do I work?",
            normalized_query="Where do I work?",
            as_of=naive_dt,
        )

    for bad_limit in (0, -5, 101, True, False):
        with pytest.raises(ValidationError):
            parse_retrieval_query("Where do I work?", limit=bad_limit)  # type: ignore[arg-type]


def test_score_breakdown_weights_and_confidence_separation() -> None:
    assert (
        SCORE_WEIGHT_SUBJECT
        + SCORE_WEIGHT_PREDICATE
        + SCORE_WEIGHT_LEXICAL
        + SCORE_WEIGHT_TEMPORAL
        + SCORE_WEIGHT_STATUS
        + SCORE_WEIGHT_CONFLICT
    ) == pytest.approx(1.0)

    s_low_conf = ScoreBreakdown(
        subject=1.0,
        predicate=1.0,
        lexical=0.5,
        temporal=0.8,
        status=1.0,
        conflict=1.0,
        confidence_tie_breaker=0.10,
    )
    s_high_conf = ScoreBreakdown(
        subject=1.0,
        predicate=1.0,
        lexical=0.5,
        temporal=0.8,
        status=1.0,
        conflict=1.0,
        confidence_tie_breaker=0.99,
    )
    expected_total = (
        0.25 * 1.0 + 0.25 * 1.0 + 0.20 * 0.5 + 0.20 * 0.8 + 0.06 * 1.0 + 0.04 * 1.0
    )
    assert s_low_conf.total_score == pytest.approx(expected_total)
    assert s_high_conf.total_score == pytest.approx(expected_total)
    assert s_low_conf.confidence_tie_breaker != s_high_conf.confidence_tie_breaker

    with pytest.raises(ValidationError):
        ScoreBreakdown(
            subject=1.0,
            predicate=1.0,
            lexical=0.5,
            temporal=0.8,
            status=1.0,
            conflict=1.0,
            total_score=0.99,
        )

    for field_name in ("subject", "predicate", "lexical", "temporal", "status", "conflict"):
        with pytest.raises(ValidationError):
            ScoreBreakdown(**{field_name: 1.5})
        with pytest.raises(ValidationError):
            ScoreBreakdown(**{field_name: -0.1})
        with pytest.raises(ValidationError):
            ScoreBreakdown(**{field_name: True})


def test_retrieval_result_rejects_retracted_leakage_and_duplicates() -> None:
    query = parse_retrieval_query("Where do I work?", as_of=FIXED_AS_OF)
    retracted_fact = _make_fact(status=FactStatus.RETRACTED)
    retracted_item = _make_retrieved_item(
        fact=retracted_fact,
        classification=FactTemporalClassification.RETRACTED,
    )

    with pytest.raises(ValidationError, match="RETRACTED"):
        RetrievalResult(
            query=query,
            answerability=RetrievalAnswerability.INSUFFICIENT_EVIDENCE,
            facts=(retracted_item,),
        )

    active_fact = _make_fact(status=FactStatus.ACTIVE)
    active_item = _make_retrieved_item(
        fact=active_fact,
        classification=FactTemporalClassification.CURRENT_ACTIVE,
    )

    with pytest.raises(ValidationError, match="Duplicate fact id"):
        RetrievalResult(
            query=query,
            answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
            facts=(active_item, active_item),
        )

    audit_result = RetrievalResult(
        query=query,
        answerability=RetrievalAnswerability.SUPPORTED_CURRENT,
        facts=(active_item,),
        retracted_facts=(retracted_item,),
        warnings=(
            RetrievalWarning(
                code="retracted_audit",
                message="Included retracted fact for audit.",
                related_fact_ids=(retracted_fact.id,),
            ),
        ),
        total_candidates_evaluated=2,
    )
    assert len(audit_result.facts) == 1
    assert len(audit_result.retracted_facts) == 1


def test_retrieval_models_are_frozen_and_conflict_context_works() -> None:
    query = parse_retrieval_query("Where did I live in 2022?", as_of=FIXED_AS_OF)
    assert query.temporal_constraint is not None

    with pytest.raises(ValidationError):
        query.limit = 5  # type: ignore[misc]
    with pytest.raises(ValidationError):
        query.temporal_constraint.raw_expression = "2023"  # type: ignore[misc]

    item = _make_retrieved_item()
    with pytest.raises(ValidationError):
        item.score.lexical = 0.0  # type: ignore[misc]

    fact_a = _make_fact(predicate="lives_in", value="Boston")
    fact_b = _make_fact(predicate="lives_in", value="Seattle")
    mem_a = MemoryRecord(
        id=uuid4(),
        original_text="I live in Boston.",
        created_at=FIXED_AS_OF,
        source=MemorySource.USER_INPUT,
        extracted_facts=[fact_a],
    )
    mem_b = MemoryRecord(
        id=uuid4(),
        original_text="I live in Seattle.",
        created_at=FIXED_AS_OF,
        source=MemorySource.USER_INPUT,
        extracted_facts=[fact_b],
    )
    comparison = TemporalIntervalService().compare_detailed(fact_a, fact_b)
    conflict = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.OPEN,
        subject="User",
        predicate="lives_in",
        existing_fact=FactReference.from_record(mem_a, fact_a),
        incoming_fact=FactReference.from_record(mem_b, fact_b),
        temporal_comparison=comparison,
    )
    ctx = RetrievedConflictContext(conflict=conflict, involved_in_top_results=True)
    result = RetrievalResult(
        query=query,
        answerability=RetrievalAnswerability.UNRESOLVED_CONTRADICTION,
        facts=(item,),
        conflicts=(ctx,),
        total_candidates_evaluated=2,
    )
    with pytest.raises(ValidationError):
        result.answerability = RetrievalAnswerability.SUPPORTED_CURRENT  # type: ignore[misc]

    constraint = TemporalConstraint(
        raw_expression="2022",
        start_precision=TemporalPrecision.YEAR,
        end_precision=TemporalPrecision.YEAR,
        start_bound=TemporalBound(
            raw_expression="2022",
            precision=TemporalPrecision.YEAR,
            earliest=datetime(2022, 1, 1, tzinfo=timezone.utc),
            latest=datetime(2022, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
            covers_full_unit=True,
        ),
    )
    assert constraint.raw_expression == "2022"


def test_retrieval_import_isolation_in_subprocess() -> None:
    backend_dir = str(Path(__file__).resolve().parents[1])
    env = os.environ.copy()
    env.pop("GEMINI_API_KEY", None)
    env["PYTHONPATH"] = backend_dir

    script = (
        "import sys; "
        "from app.retrieval import parse_retrieval_query, RetrievalQuery, RetrievalResult; "
        "forbidden = ['app.memory.extraction', 'app.storage', 'google.genai', 'dotenv']; "
        "loaded = [m for m in forbidden if any(name == m or name.startswith(m + '.') for name in sys.modules)]; "
        "assert not loaded, f'Unexpected modules imported: {loaded}'; "
        "q = parse_retrieval_query('Where do I work?'); "
        "assert q.predicate_hints == ('employer',)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
