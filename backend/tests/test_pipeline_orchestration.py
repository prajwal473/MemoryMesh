"""Comprehensive offline tests for Stage 4.5 ConflictPipelineService orchestration."""

import calendar
from collections.abc import Callable
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

from pydantic import ValidationError
import pytest

from app.conflict import (
    ConflictDetectionService,
    ConflictResolutionService,
)
from app.models import (
    ClaimIntent,
    ConflictRecord,
    ConflictStatus,
    ConflictType,
    ExtractedFact,
    ExtractionStatus,
    FactStatus,
    MemoryRecord,
    MemorySource,
    ResolutionAction,
    TemporalBound,
    TemporalPrecision,
)
from app.pipeline import (
    ConflictPipelineResult,
    ConflictPipelineService,
    FactExtractorProtocol,
    InvalidPipelineInputError,
    PipelineError,
    PipelineExtractionError,
)


def _year_bound(year: int, *, covers_full_unit: bool = False) -> TemporalBound:
    return TemporalBound(
        raw_expression=f"{year:04d}",
        precision=TemporalPrecision.YEAR,
        earliest=datetime(year, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
        latest=datetime(year, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
        covers_full_unit=covers_full_unit,
    )


def _month_bound(year: int, month: int) -> TemporalBound:
    last_day = calendar.monthrange(year, month)[1]
    return TemporalBound(
        raw_expression=f"{year:04d}-{month:02d}",
        precision=TemporalPrecision.MONTH,
        earliest=datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc),
        latest=datetime(year, month, last_day, 23, 59, 59, 999999, tzinfo=timezone.utc),
    )


def _make_fact(
    *,
    subject: str = "user",
    predicate: str = "employer",
    value: str = "Google",
    status: FactStatus = FactStatus.ACTIVE,
    intent: ClaimIntent = ClaimIntent.ASSERT,
    confidence: float = 0.9,
    temporal_start: TemporalBound | None = None,
    temporal_end: TemporalBound | None = None,
    is_ongoing: bool | None = None,
    evidence: str | None = None,
) -> ExtractedFact:
    return ExtractedFact(
        subject=subject,
        predicate=predicate,
        value=value,
        status=status,
        intent=intent,
        confidence=confidence,
        temporal_start=temporal_start,
        temporal_end=temporal_end,
        is_ongoing=is_ongoing,
        evidence=evidence,
    )


class ScriptedFakeExtractor:
    """Offline FactExtractorProtocol test double driven by explicit per-text builders."""

    def __init__(
        self,
        builders: dict[str, Callable[[MemoryRecord], list[ExtractedFact]]],
    ) -> None:
        self._builders = builders
        self.calls: list[MemoryRecord] = []

    def extract_facts(self, memory_record: MemoryRecord) -> list[ExtractedFact]:
        self.calls.append(memory_record)
        facts = self._builders[memory_record.original_text](memory_record)
        memory_record.extracted_facts = list(facts)
        memory_record.extraction_status = ExtractionStatus.COMPLETED
        return memory_record.extracted_facts


class FailingFakeExtractor:
    """Offline fake extractor that always raises a caller-supplied exception."""

    def __init__(self, exc: Exception) -> None:
        self._exc = exc
        self.calls: int = 0

    def extract_facts(self, memory_record: MemoryRecord) -> list[ExtractedFact]:
        self.calls += 1
        raise self._exc


def test_end_to_end_process_text_covers_all_six_conflict_categories() -> None:
    """Verify UPDATE, CONTRADICTION, TERMINATION, RETRACTION, DUPLICATE, and HISTORICAL_CHANGE."""
    extractor = ScriptedFakeExtractor(
        {
            "I joined Google in 2020.": lambda _m: [
                _make_fact(
                    value="Google",
                    temporal_start=_year_bound(2020),
                    temporal_end=_year_bound(2023),
                    is_ongoing=False,
                    evidence="Worked at Google 2020-2023.",
                )
            ],
            "I moved to Anthropic in 2024.": lambda _m: [
                _make_fact(
                    value="Anthropic",
                    temporal_start=_year_bound(2024),
                    is_ongoing=True,
                    evidence="Moved to Anthropic in 2024.",
                )
            ],
            "I live in Mumbai.": lambda _m: [
                _make_fact(
                    predicate="location",
                    value="Mumbai",
                    is_ongoing=True,
                    evidence="Currently lives in Mumbai.",
                )
            ],
            "I live in Delhi.": lambda _m: [
                _make_fact(
                    predicate="location",
                    value="Delhi",
                    is_ongoing=True,
                    evidence="Currently lives in Delhi.",
                )
            ],
            "I quit Anthropic.": lambda _m: [
                _make_fact(
                    value="Anthropic",
                    status=FactStatus.EXPIRED,
                    intent=ClaimIntent.TERMINATE,
                    evidence="Quit Anthropic.",
                )
            ],
            "I have a dog.": lambda _m: [
                _make_fact(
                    predicate="pet",
                    value="dog",
                    is_ongoing=True,
                    evidence="Has a dog.",
                )
            ],
            "Actually, I never had a dog.": lambda _m: [
                _make_fact(
                    predicate="pet",
                    value="dog",
                    status=FactStatus.RETRACTED,
                    intent=ClaimIntent.RETRACT,
                    evidence="Retracted dog claim.",
                )
            ],
            "I worked at Acme in 2025.": lambda _m: [
                _make_fact(
                    predicate="employer",
                    value="Acme",
                    status=FactStatus.EXPIRED,
                    confidence=0.99,
                    temporal_start=_year_bound(2025),
                    temporal_end=_year_bound(2025),
                    evidence="Acme year evidence.",
                )
            ],
            "I worked at Acme in March 2025.": lambda _m: [
                _make_fact(
                    predicate="works_at",
                    value="acme",
                    status=FactStatus.EXPIRED,
                    confidence=0.40,
                    temporal_start=_month_bound(2025, 3),
                    temporal_end=_month_bound(2025, 3),
                    evidence="Acme month evidence.",
                )
            ],
            "I lived in Pune in 2021.": lambda _m: [
                _make_fact(
                    predicate="location",
                    value="Pune",
                    status=FactStatus.EXPIRED,
                    temporal_start=_year_bound(2021),
                    temporal_end=_year_bound(2021),
                    is_ongoing=False,
                    evidence="Historical Pune residence.",
                )
            ],
        }
    )
    pipeline = ConflictPipelineService(extraction_service=extractor)

    # 1. Initial seed + UPDATE
    r_google = pipeline.process_text(
        "I joined Google in 2020.",
        source=MemorySource.CONVERSATION,
        metadata={"turn": 1},
    )
    assert isinstance(r_google, ConflictPipelineResult)
    assert r_google.memory.extraction_status is ExtractionStatus.COMPLETED
    assert r_google.memory.source is MemorySource.CONVERSATION
    assert r_google.memory.metadata == {"turn": 1}
    assert len(r_google.extracted_facts) == 1
    assert r_google.detected_conflicts == ()
    assert r_google.used_cached_extraction is False

    r_anthropic = pipeline.process_text(
        "I moved to Anthropic in 2024.",
        existing_memories=[r_google.memory],
    )
    assert len(r_anthropic.detected_conflicts) == 1
    c_upd = r_anthropic.detected_conflicts[0]
    assert c_upd.conflict_type is ConflictType.UPDATE
    assert len(r_anthropic.resolved_conflicts) == 1
    assert r_anthropic.resolved_conflicts[0].status is ConflictStatus.AUTO_RESOLVED
    assert r_anthropic.resolved_conflicts[0].decision is not None
    assert r_anthropic.resolved_conflicts[0].decision.action is ResolutionAction.SUPERSEDE_EXISTING
    assert r_google.extracted_facts[0].status is FactStatus.SUPERSEDED
    assert r_anthropic.extracted_facts[0].status is FactStatus.ACTIVE
    assert not r_anthropic.has_open_conflicts
    assert not r_anthropic.has_errors

    # 2. CONTRADICTION stays OPEN and marks both facts CONFLICTING
    r_mumbai = pipeline.process_text("I live in Mumbai.")
    r_delhi = pipeline.process_text(
        "I live in Delhi.",
        existing_memories=[r_mumbai.memory],
    )
    assert len(r_delhi.detected_conflicts) == 1
    assert r_delhi.detected_conflicts[0].conflict_type is ConflictType.CONTRADICTION
    assert r_delhi.has_open_conflicts is True
    assert len(r_delhi.open_conflicts) == 1
    assert r_delhi.open_conflicts[0].status is ConflictStatus.OPEN
    assert r_delhi.open_conflicts[0].decision is None
    assert r_mumbai.extracted_facts[0].status is FactStatus.CONFLICTING
    assert r_delhi.extracted_facts[0].status is FactStatus.CONFLICTING

    # 3. TERMINATION expires single active Anthropic claim
    r_term = pipeline.process_text(
        "I quit Anthropic.",
        existing_memories=[r_google.memory, r_anthropic.memory],
    )
    assert len(r_term.detected_conflicts) == 1
    assert r_term.detected_conflicts[0].conflict_type is ConflictType.TERMINATION
    assert len(r_term.resolved_conflicts) == 1
    assert r_term.resolved_conflicts[0].decision is not None
    assert r_term.resolved_conflicts[0].decision.action is ResolutionAction.EXPIRE_EXISTING
    assert r_anthropic.extracted_facts[0].status is FactStatus.EXPIRED
    assert r_anthropic.extracted_facts[0].is_ongoing is False

    # 4. RETRACTION retracts active dog claim
    r_dog = pipeline.process_text("I have a dog.")
    r_retract = pipeline.process_text(
        "Actually, I never had a dog.",
        existing_memories=[r_dog.memory],
    )
    assert len(r_retract.detected_conflicts) == 1
    assert r_retract.detected_conflicts[0].conflict_type is ConflictType.RETRACTION
    assert r_retract.resolved_conflicts[0].decision is not None
    assert r_retract.resolved_conflicts[0].decision.action is ResolutionAction.RETRACT_EXISTING
    assert r_dog.extracted_facts[0].status is FactStatus.RETRACTED

    # 5. DUPLICATE preserves both records and evidence while picking richer MONTH precision
    r_dup_1 = pipeline.process_text("I worked at Acme in 2025.")
    r_dup_2 = pipeline.process_text(
        "I worked at Acme in March 2025.",
        existing_memories=[r_dup_1.memory],
    )
    assert len(r_dup_2.detected_conflicts) == 1
    assert r_dup_2.detected_conflicts[0].conflict_type is ConflictType.DUPLICATE
    assert len(r_dup_2.resolved_conflicts) == 1
    dup_decision = r_dup_2.resolved_conflicts[0].decision
    assert dup_decision is not None
    assert dup_decision.action is ResolutionAction.MERGE_DUPLICATE
    assert dup_decision.winning_fact_id == r_dup_2.extracted_facts[0].id
    assert r_dup_1.extracted_facts[0].evidence == "Acme year evidence."
    assert r_dup_2.extracted_facts[0].evidence == "Acme month evidence."
    assert r_dup_1.extracted_facts[0].confidence == 0.99
    assert r_dup_2.extracted_facts[0].confidence == 0.40

    # 6. HISTORICAL_CHANGE against an active non-conflicting claim (Goa active vs Pune 2021)
    m_goa = MemoryRecord(
        original_text="I moved to Goa in 2024.",
        extraction_status=ExtractionStatus.COMPLETED,
        extracted_facts=[
            _make_fact(
                predicate="location",
                value="Goa",
                temporal_start=_year_bound(2024),
                is_ongoing=True,
            )
        ],
    )
    r_hist = pipeline.process_text(
        "I lived in Pune in 2021.",
        existing_memories=[m_goa],
    )
    assert len(r_hist.detected_conflicts) == 1
    assert r_hist.detected_conflicts[0].conflict_type is ConflictType.HISTORICAL_CHANGE
    assert len(r_hist.resolved_conflicts) == 1
    hist_decision = r_hist.resolved_conflicts[0].decision
    assert hist_decision is not None
    assert hist_decision.action is ResolutionAction.KEEP_BOTH
    assert m_goa.extracted_facts[0].status is FactStatus.ACTIVE
    assert r_hist.extracted_facts[0].status is FactStatus.EXPIRED


def test_empty_extraction_returns_clean_empty_result() -> None:
    """Non-factual messages extract 0 facts and skip conflict detection/resolution cleanly."""
    extractor = ScriptedFakeExtractor({"Thanks!": lambda _m: []})
    pipeline = ConflictPipelineService(extraction_service=extractor)

    result = pipeline.process_text("Thanks!")
    assert result.memory.extraction_status is ExtractionStatus.COMPLETED
    assert result.extracted_facts == ()
    assert result.detected_conflicts == ()
    assert result.resolved_conflicts == ()
    assert result.open_conflicts == ()
    assert result.skipped_conflicts == ()
    assert result.resolution_errors == ()
    assert result.has_open_conflicts is False
    assert result.has_errors is False
    assert len(extractor.calls) == 1


def test_extraction_failure_raises_pipeline_error_and_preserves_failed_memory() -> None:
    """Extraction errors mark memory FAILED and surface both record and cause."""
    from app.memory.extraction import FactExtractionRateLimitError

    root_cause = FactExtractionRateLimitError("429 quota exceeded")
    extractor = FailingFakeExtractor(root_cause)
    pipeline = ConflictPipelineService(extraction_service=extractor)

    with pytest.raises(PipelineExtractionError) as exc_info:
        pipeline.process_text(
            "I moved to Berlin.",
            source=MemorySource.IMPORT,
            metadata={"request_id": "req-42"},
        )

    err = exc_info.value
    assert isinstance(err, PipelineError)
    assert err.cause is root_cause
    assert err.__cause__ is root_cause
    assert err.memory_record.original_text == "I moved to Berlin."
    assert err.memory_record.source is MemorySource.IMPORT
    assert err.memory_record.metadata == {"request_id": "req-42"}
    assert err.memory_record.extraction_status is ExtractionStatus.FAILED
    assert err.memory_record.extracted_facts == []

    # Same contract when processing a PENDING MemoryRecord via process_memory
    pending = MemoryRecord(
        original_text="I work at Figma.",
        extracted_facts=[_make_fact(value="stale-temp")],
        extraction_status=ExtractionStatus.PENDING,
    )
    with pytest.raises(PipelineExtractionError) as mem_exc_info:
        pipeline.process_memory(pending)
    assert mem_exc_info.value.memory_record is pending
    assert pending.extraction_status is ExtractionStatus.FAILED
    assert pending.extracted_facts == []


def test_process_memory_reuses_completed_extraction_and_validates_inputs() -> None:
    """COMPLETED memories bypass extractor; invalid states, duplicates, and bad types fail fast."""
    extractor = FailingFakeExtractor(RuntimeError("Extractor must not be called for COMPLETED"))
    pipeline = ConflictPipelineService(extraction_service=extractor)

    m_old = MemoryRecord(
        original_text="I work at Stripe.",
        extraction_status=ExtractionStatus.COMPLETED,
        extracted_facts=[
            _make_fact(
                value="Stripe",
                temporal_start=_year_bound(2022),
                temporal_end=_year_bound(2024),
                is_ongoing=False,
            )
        ],
    )
    m_new = MemoryRecord(
        original_text="I joined Linear in 2025.",
        extraction_status=ExtractionStatus.COMPLETED,
        extracted_facts=[
            _make_fact(value="Linear", temporal_start=_year_bound(2025), is_ongoing=True)
        ],
    )

    result = pipeline.process_memory(m_new, existing_memories=[m_old])
    assert extractor.calls == 0
    assert result.used_cached_extraction is True
    assert len(result.resolved_conflicts) == 1
    assert m_old.extracted_facts[0].status is FactStatus.SUPERSEDED

    # Reject FAILED / SKIPPED records
    for bad_status in (ExtractionStatus.FAILED, ExtractionStatus.SKIPPED):
        bad_mem = MemoryRecord(
            original_text="Ignored text",
            extraction_status=bad_status,
        )
        with pytest.raises(InvalidPipelineInputError):
            pipeline.process_memory(bad_mem)

    # Reject incoming memory already present in existing_memories
    with pytest.raises(InvalidPipelineInputError):
        pipeline.process_memory(m_new, existing_memories=[m_old, m_new])

    # Reject distinct MemoryRecord objects sharing the same UUID
    m_old_clone = m_old.model_copy(deep=True)
    with pytest.raises(InvalidPipelineInputError):
        pipeline.process_text("Thanks!", existing_memories=[m_old, m_old_clone])

    # Identical object reference repeated in existing_memories is harmlessly deduplicated
    extractor_ok = ScriptedFakeExtractor({"Thanks!": lambda _m: []})
    pipeline_ok = ConflictPipelineService(extraction_service=extractor_ok)
    ok_res = pipeline_ok.process_text("Thanks!", existing_memories=[m_old, m_old])
    assert ok_res.detected_conflicts == ()

    # Reject non-MemoryRecord / str / bytes / invalid conflict types
    with pytest.raises(TypeError):
        pipeline_ok.process_memory("not a memory")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        pipeline_ok.process_text("Thanks!", existing_memories="abc")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        pipeline_ok.process_text("Thanks!", existing_memories=["bad"])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        pipeline_ok.process_text("Thanks!", existing_conflicts="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        pipeline_ok.process_text("Thanks!", existing_conflicts=["bad"])  # type: ignore[list-item]


def test_existing_conflicts_filters_previously_addressed_and_symmetric_pairs() -> None:
    """Re-evaluating with prior existing_conflicts avoids re-emitting or re-resolving them."""
    pipeline = ConflictPipelineService(
        extraction_service=FailingFakeExtractor(RuntimeError("unused"))
    )
    m1 = MemoryRecord(
        original_text="I live in Mumbai.",
        extraction_status=ExtractionStatus.COMPLETED,
        extracted_facts=[_make_fact(predicate="location", value="Mumbai", is_ongoing=True)],
    )
    m2 = MemoryRecord(
        original_text="I live in Delhi.",
        extraction_status=ExtractionStatus.COMPLETED,
        extracted_facts=[_make_fact(predicate="location", value="Delhi", is_ongoing=True)],
    )

    first = pipeline.process_memory(m2, existing_memories=[m1])
    assert len(first.open_conflicts) == 1
    manual_outcome = ConflictResolutionService().resolve_manually(
        first.open_conflicts[0],
        [m1, m2],
        action=ResolutionAction.RETRACT_EXISTING,
        rationale="Mumbai claim was outdated.",
    )
    assert manual_outcome.conflict.status is ConflictStatus.MANUALLY_RESOLVED

    # Passing prior MANUALLY_RESOLVED conflict suppresses duplicate re-detection even in reverse order
    replay_same_dir = pipeline.process_memory(
        m2,
        existing_memories=[m1],
        existing_conflicts=[manual_outcome.conflict],
    )
    assert replay_same_dir.detected_conflicts == ()
    assert replay_same_dir.resolved_conflicts == ()
    assert manual_outcome.conflict.status is ConflictStatus.MANUALLY_RESOLVED

    # Symmetric CONTRADICTION key also protects reversed (m1 incoming, m2 existing)
    replay_reverse_dir = pipeline.process_memory(
        m1,
        existing_memories=[m2],
        existing_conflicts=[manual_outcome.conflict],
    )
    assert replay_reverse_dir.detected_conflicts == ()


def test_generator_inputs_and_intra_memory_toggle() -> None:
    """Generator inputs are consumed once safely and include_intra_memory is honored."""
    extractor = ScriptedFakeExtractor(
        {
            "I moved from Meta to OpenAI in 2024.": lambda _m: [
                _make_fact(
                    value="Meta",
                    status=FactStatus.EXPIRED,
                    temporal_start=_year_bound(2020),
                    temporal_end=_year_bound(2023),
                    is_ongoing=False,
                ),
                _make_fact(
                    value="OpenAI",
                    status=FactStatus.ACTIVE,
                    temporal_start=_year_bound(2024),
                    is_ongoing=True,
                ),
            ]
        }
    )
    pipeline = ConflictPipelineService(extraction_service=extractor)

    m_prior = MemoryRecord(
        original_text="I worked at Apple in 2022.",
        extraction_status=ExtractionStatus.COMPLETED,
        extracted_facts=[
            _make_fact(
                predicate="location",
                value="Cupertino",
                temporal_start=_year_bound(2022),
                temporal_end=_year_bound(2022),
                is_ongoing=False,
            )
        ],
    )
    memories_gen = (m for m in [m_prior])
    conflicts_gen = (c for c in [])

    res_with_intra = pipeline.process_text(
        "I moved from Meta to OpenAI in 2024.",
        existing_memories=memories_gen,
        existing_conflicts=conflicts_gen,
        include_intra_memory=True,
    )
    assert len(res_with_intra.resolved_conflicts) == 1
    assert res_with_intra.extracted_facts[0].status is FactStatus.EXPIRED
    assert res_with_intra.extracted_facts[1].status is FactStatus.ACTIVE

    # With include_intra_memory=False on a COMPLETED memory, intra-memory change is ignored
    m_intra = MemoryRecord(
        original_text="I moved from Meta to OpenAI.",
        extraction_status=ExtractionStatus.COMPLETED,
        extracted_facts=[
            _make_fact(
                value="Meta",
                status=FactStatus.EXPIRED,
                temporal_start=_year_bound(2020),
                temporal_end=_year_bound(2023),
                is_ongoing=False,
            ),
            _make_fact(value="OpenAI", temporal_start=_year_bound(2024), is_ongoing=True),
        ],
    )
    res_no_intra = pipeline.process_memory(m_intra, include_intra_memory=False)
    assert res_no_intra.detected_conflicts == ()


def test_mixed_batch_preserves_resolved_skipped_stale_and_errors() -> None:
    """Stale snapshots are skipped and per-item ResolutionApplicationErrors do not fail the batch."""
    m_ok = MemoryRecord(
        original_text="I lived in Austin 2021-2024.",
        extraction_status=ExtractionStatus.COMPLETED,
        extracted_facts=[
            _make_fact(
                predicate="location",
                value="Austin",
                temporal_start=_year_bound(2021),
                temporal_end=_year_bound(2024),
                is_ongoing=False,
            )
        ],
    )
    m_stale = MemoryRecord(
        original_text="I worked at IBM 2020-2024.",
        extraction_status=ExtractionStatus.COMPLETED,
        extracted_facts=[
            _make_fact(
                predicate="employer",
                value="IBM",
                temporal_start=_year_bound(2020),
                temporal_end=_year_bound(2024),
                is_ongoing=False,
            )
        ],
    )
    m_err = MemoryRecord(
        original_text="I was an Engineer 2022-2024.",
        extraction_status=ExtractionStatus.COMPLETED,
        extracted_facts=[
            _make_fact(
                predicate="job_title",
                value="Engineer",
                temporal_start=_year_bound(2022),
                temporal_end=_year_bound(2024),
                is_ongoing=False,
            )
        ],
    )
    m_incoming = MemoryRecord(
        original_text="I live in Seattle, work at Databricks, and am a Staff Engineer.",
        extraction_status=ExtractionStatus.COMPLETED,
        extracted_facts=[
            _make_fact(predicate="location", value="Seattle", temporal_start=_year_bound(2025), is_ongoing=True),
            _make_fact(predicate="employer", value="Databricks", temporal_start=_year_bound(2025), is_ongoing=True),
            _make_fact(predicate="job_title", value="Staff Engineer", temporal_start=_year_bound(2025), is_ongoing=True),
        ],
    )

    class MixedOutcomeDetector(ConflictDetectionService):
        def detect_for_memory(self, incoming_memory, existing_memories=(), *, existing_references=(), include_intra_memory=True):
            conflicts = super().detect_for_memory(
                incoming_memory,
                existing_memories,
                existing_references=existing_references,
                include_intra_memory=include_intra_memory,
            )
            # Mutate m_stale live status AFTER snapshot creation to trigger StaleConflictError cleanly
            m_stale.extracted_facts[0].status = FactStatus.SUPERSEDED
            # Replace m_err conflict with an already-DISMISSED record to trigger InvalidResolutionError in batch
            helper_resolver = ConflictResolutionService()
            rewritten: list[ConflictRecord] = []
            for conflict in conflicts:
                if conflict.existing_fact.fact_id == m_err.extracted_facts[0].id:
                    dismissed = helper_resolver.dismiss_conflict(
                        conflict,
                        [m_err, m_incoming],
                        rationale="Dismissed externally before batch resolution.",
                    ).conflict
                    rewritten.append(dismissed)
                else:
                    rewritten.append(conflict)
            return rewritten

    pipeline = ConflictPipelineService(
        extraction_service=FailingFakeExtractor(RuntimeError("unused")),
        conflict_detector=MixedOutcomeDetector(),
    )

    result = pipeline.process_memory(
        m_incoming,
        existing_memories=[m_ok, m_stale, m_err],
    )

    assert len(result.detected_conflicts) == 3
    assert len(result.resolved_conflicts) == 1
    assert result.resolved_conflicts[0].existing_fact.fact_id == m_ok.extracted_facts[0].id
    assert m_ok.extracted_facts[0].status is FactStatus.SUPERSEDED

    assert len(result.skipped_conflicts) == 1
    assert result.skipped_conflicts[0].conflict.existing_fact.fact_id == m_stale.extracted_facts[0].id

    assert result.has_errors is True
    assert len(result.resolution_errors) == 1
    assert result.resolution_errors[0].conflict.existing_fact.fact_id == m_err.extracted_facts[0].id
    assert result.resolution_errors[0].error_type == "InvalidResolutionError"
    assert "only OPEN conflicts" in result.resolution_errors[0].message


def test_blank_input_and_detector_errors_propagate_cleanly() -> None:
    """Validation errors in ingestion and unexpected detector errors propagate unwrapped."""
    extractor = FailingFakeExtractor(RuntimeError("should not run"))
    pipeline = ConflictPipelineService(extraction_service=extractor)

    with pytest.raises(ValidationError):
        pipeline.process_text("   ")
    assert extractor.calls == 0

    class BoomDetector(ConflictDetectionService):
        def detect_for_memory(self, *args, **kwargs):
            raise RuntimeError("detector crashed")

    crashing_pipeline = ConflictPipelineService(
        extraction_service=ScriptedFakeExtractor(
            {"Hello world": lambda _m: [_make_fact(value="Google")]}
        ),
        conflict_detector=BoomDetector(),
    )
    with pytest.raises(RuntimeError, match="detector crashed"):
        crashing_pipeline.process_text("Hello world")


def test_importing_pipeline_does_not_initialize_gemini_or_require_api_key() -> None:
    """Importing and running app.pipeline with a fake extractor works without Gemini/dotenv."""
    backend_dir = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.pop("GEMINI_API_KEY", None)
    env["PYTHONPATH"] = str(backend_dir)

    script = "\n".join(
        [
            "import sys",
            "from app.pipeline import ConflictPipelineService",
            "from app.models import ExtractionStatus",
            "assert 'app.memory.extraction' not in sys.modules",
            "assert 'google.genai' not in sys.modules",
            "assert 'dotenv' not in sys.modules",
            "class Fake:",
            "    def extract_facts(self, m):",
            "        m.extracted_facts = []",
            "        m.extraction_status = ExtractionStatus.COMPLETED",
            "        return []",
            "res = ConflictPipelineService(extraction_service=Fake()).process_text('hello')",
            "assert res.extracted_facts == ()",
            "assert 'app.memory.extraction' not in sys.modules",
        ]
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(backend_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_protocol_type_check_and_import_orders() -> None:
    """Fake extractor conforms structurally and module import orders are circular-import free."""
    assert isinstance(ScriptedFakeExtractor({}), object)
    # Static structural signature check at runtime
    fake: FactExtractorProtocol = ScriptedFakeExtractor({})
    assert callable(fake.extract_facts)

    backend_dir = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(backend_dir)

    for order in (
        "import app.pipeline, app.conflict, app.models, app.temporal",
        "import app.models, app.temporal, app.conflict, app.pipeline",
        "import app.conflict, app.pipeline, app.models, app.temporal",
    ):
        completed = subprocess.run(
            [sys.executable, "-c", order],
            cwd=str(backend_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, f"Import order failed ({order}): {completed.stderr}"
