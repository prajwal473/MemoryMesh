"""Comprehensive offline tests for Stage 5.4 PersistentMemoryService."""

import calendar
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from app.conflict import InvalidResolutionError, StaleConflictError
from app.core import StorageConfig
from app.models import (
    ClaimIntent,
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
from app.pipeline import PipelineExtractionError
from app.services import (
    PersistentMemoryConcurrencyError,
    PersistentMemoryError,
    PersistentMemoryProcessingError,
    PersistentMemoryResult,
    PersistentMemoryService,
)
from app.storage import (
    DuplicateMemoryError,
    FactStatusActor,
    SQLiteDatabase,
    SQLiteUnitOfWork,
)


def _year_bound(year: int) -> TemporalBound:
    return TemporalBound(
        raw_expression=f"{year:04d}",
        precision=TemporalPrecision.YEAR,
        earliest=datetime(year, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
        latest=datetime(year, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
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
    """Offline FactExtractorProtocol fake tracking extraction invocation counts."""

    def __init__(
        self,
        builders: dict[str, Callable[[MemoryRecord], list[ExtractedFact]]],
    ) -> None:
        self._builders = builders
        self.calls: list[str] = []

    def extract_facts(self, memory_record: MemoryRecord) -> list[ExtractedFact]:
        self.calls.append(memory_record.original_text)
        facts = self._builders[memory_record.original_text](memory_record)
        memory_record.extracted_facts = list(facts)
        memory_record.extraction_status = ExtractionStatus.COMPLETED
        return memory_record.extracted_facts


class FailingFakeExtractor:
    """Offline fake extractor raising a controlled failure."""

    def __init__(self, exc: Exception) -> None:
        self._exc = exc
        self.calls = 0

    def extract_facts(self, memory_record: MemoryRecord) -> list[ExtractedFact]:
        self.calls += 1
        raise self._exc


def _new_service(
    db_path: Path, extractor: Any
) -> tuple[SQLiteDatabase, PersistentMemoryService]:
    db = SQLiteDatabase(StorageConfig(database_path=db_path))
    svc = PersistentMemoryService(database=db, extraction_service=extractor)
    return db, svc


def test_basic_processing_persistence_reads_empty_idempotency_and_extraction_failure(
    tmp_path: Path,
) -> None:
    """Persist, reload across service restarts, handle empty extraction, idempotency, and failures."""
    db_path = tmp_path / "basic.db"
    extractor = ScriptedFakeExtractor(
        {
            "  I joined Stripe in 2023.  ": lambda _m: [
                _make_fact(
                    value="Stripe",
                    temporal_start=_year_bound(2023),
                    is_ongoing=True,
                    evidence="Joined Stripe in 2023.",
                )
            ],
            "Thanks!": lambda _m: [],
        }
    )

    _, svc1 = _new_service(db_path, extractor)
    res1 = svc1.process_text(
        "  I joined Stripe in 2023.  ",
        source=MemorySource.CONVERSATION,
        metadata={"turn": 1, "channel": "cli"},
        idempotency_key="idem-stripe-1",
    )
    assert isinstance(res1, PersistentMemoryResult)
    assert res1.idempotent_replay is False
    assert len(res1.extracted_facts) == 1
    assert res1.detected_conflicts == ()
    assert len(res1.status_history_events) == 1
    assert res1.status_history_events[0].actor is FactStatusActor.EXTRACTION
    assert res1.status_history_events[0].from_status is None
    assert res1.status_history_events[0].to_status is FactStatus.ACTIVE
    assert extractor.calls == ["  I joined Stripe in 2023.  "]

    # Idempotent replay does NOT call Gemini extraction again
    replay = svc1.process_text(
        "  I joined Stripe in 2023.  ",
        idempotency_key="idem-stripe-1",
    )
    assert replay.idempotent_replay is True
    assert replay.memory.id == res1.memory.id
    assert len(extractor.calls) == 1

    # Empty extraction succeeds and persists 0 facts, 0 conflicts, 0 history events
    res_empty = svc1.process_text("Thanks!")
    assert res_empty.extracted_facts == ()
    assert res_empty.status_history_events == ()

    # Reopen brand-new database + service ("application restart")
    _, svc2 = _new_service(db_path, ScriptedFakeExtractor({}))
    reloaded = svc2.get_memory(res1.memory.id)
    assert reloaded is not None
    assert reloaded.original_text == "  I joined Stripe in 2023.  "
    assert reloaded.metadata == {"turn": 1, "channel": "cli"}
    assert reloaded.source is MemorySource.CONVERSATION
    assert svc2.get_memory_facts(res1.memory.id) == [res1.extracted_facts[0]]
    assert [m.id for m in svc2.list_recent_memories()] == [res_empty.memory.id, res1.memory.id]

    # Extraction failure raises PipelineExtractionError and leaves DB clean
    from app.memory.extraction import FactExtractionRateLimitError

    failing = PersistentMemoryService(
        database=SQLiteDatabase(StorageConfig(database_path=db_path)),
        extraction_service=FailingFakeExtractor(FactExtractionRateLimitError("429")),
    )
    with pytest.raises(PipelineExtractionError) as exc_info:
        failing.process_text("Will fail extraction.")
    assert exc_info.value.memory_record.extraction_status is ExtractionStatus.FAILED
    assert failing.get_memory(exc_info.value.memory_record.id) is None


def test_all_six_conflict_categories_normalization_history_and_manual_protection_across_restarts(
    tmp_path: Path,
) -> None:
    """Exercise UPDATE, CONTRADICTION, RETRACTION, TERMINATION, HISTORICAL_CHANGE, DUPLICATE, and protection."""
    db_path = tmp_path / "full_lifecycle.db"

    def run_turn(text: str, facts_fn: Callable[[MemoryRecord], list[ExtractedFact]]) -> PersistentMemoryResult:
        _, svc = _new_service(db_path, ScriptedFakeExtractor({text: facts_fn}))
        return svc.process_text(text)

    # 1. Google (2020-2023) -> UPDATE to Anthropic (2024+, subject case variant '  ALICE  ')
    r_google = run_turn(
        "Alice worked at Google 2020-2023.",
        lambda _m: [
            _make_fact(
                subject="Alice",
                value="Google",
                temporal_start=_year_bound(2020),
                temporal_end=_year_bound(2023),
                is_ongoing=False,
                evidence="Google 2020-2023.",
            )
        ],
    )
    r_anthropic = run_turn(
        "Alice moved to Anthropic in 2024.",
        lambda _m: [
            _make_fact(
                subject="  ALICE  ",
                predicate="works_at",
                value="Anthropic",
                temporal_start=_year_bound(2024),
                is_ongoing=True,
                evidence="Anthropic since 2024.",
            )
        ],
    )
    assert len(r_anthropic.resolved_conflicts) == 1
    assert r_anthropic.resolved_conflicts[0].conflict_type is ConflictType.UPDATE
    _, svc_check = _new_service(db_path, ScriptedFakeExtractor({}))
    google_fid = r_google.extracted_facts[0].id
    assert svc_check.get_memory_facts(r_google.memory.id)[0].status is FactStatus.SUPERSEDED
    google_hist = svc_check.get_fact_status_history(google_fid)
    assert [(e.actor, e.from_status, e.to_status) for e in google_hist] == [
        (FactStatusActor.EXTRACTION, None, FactStatus.ACTIVE),
        (FactStatusActor.SYSTEM, FactStatus.ACTIVE, FactStatus.SUPERSEDED),
    ]
    assert google_hist[1].conflict_id == r_anthropic.resolved_conflicts[0].id

    # 2. CONTRADICTION remains OPEN; BOTH existing and incoming facts become CONFLICTING & history recorded
    r_mumbai = run_turn(
        "Alice lives in Mumbai.",
        lambda _m: [_make_fact(subject="Alice", predicate="location", value="Mumbai", is_ongoing=True)],
    )
    r_delhi = run_turn(
        "Alice lives in Delhi.",
        lambda _m: [_make_fact(subject="Alice", predicate="location", value="Delhi", is_ongoing=True)],
    )
    assert len(r_delhi.open_conflicts) == 1
    open_contra = r_delhi.open_conflicts[0]
    assert open_contra.conflict_type is ConflictType.CONTRADICTION
    assert open_contra.decision is None
    _, svc_read = _new_service(db_path, ScriptedFakeExtractor({}))
    assert [c.id for c in svc_read.list_open_conflicts()] == [open_contra.id]
    assert svc_read.get_memory_facts(r_mumbai.memory.id)[0].status is FactStatus.CONFLICTING
    assert svc_read.get_memory_facts(r_delhi.memory.id)[0].status is FactStatus.CONFLICTING
    delhi_hist = svc_read.get_fact_status_history(r_delhi.extracted_facts[0].id)
    assert [(e.actor, e.from_status, e.to_status) for e in delhi_hist] == [
        (FactStatusActor.EXTRACTION, None, FactStatus.ACTIVE),
        (FactStatusActor.SYSTEM, FactStatus.ACTIVE, FactStatus.CONFLICTING),
    ]
    assert delhi_hist[1].conflict_id == open_contra.id

    # 3. HISTORICAL_CHANGE (Mumbai/Delhi conflicted; Goa active vs earlier Pune EXPIRED 2018 -> KEEP_BOTH)
    r_pune = run_turn(
        "Alice lived in Pune in 2018.",
        lambda _m: [
            _make_fact(
                subject="Alice",
                predicate="location",
                value="Pune",
                status=FactStatus.EXPIRED,
                temporal_start=_year_bound(2018),
                temporal_end=_year_bound(2018),
                is_ongoing=False,
            )
        ],
    )
    # Also resolve/dismiss Mumbai vs Delhi manually so location restores & manual protection is tested
    _, svc_manual = _new_service(db_path, ScriptedFakeExtractor({}))
    man_out = svc_manual.resolve_conflict_manually(
        open_contra.id,
        action=ResolutionAction.RETRACT_EXISTING,
        rationale="Mumbai claim was outdated.",
    )
    assert man_out.conflict.status is ConflictStatus.MANUALLY_RESOLVED

    # Reload via fresh service: Delhi is ACTIVE (and MANUALLY_RESOLVED winner!), Mumbai is RETRACTED
    _, svc_post_man = _new_service(db_path, ScriptedFakeExtractor({}))
    assert svc_post_man.list_open_conflicts() == []
    assert svc_post_man.get_memory_facts(r_mumbai.memory.id)[0].status is FactStatus.RETRACTED
    assert svc_post_man.get_memory_facts(r_delhi.memory.id)[0].status is FactStatus.ACTIVE
    delhi_events = svc_post_man.get_fact_status_history(r_delhi.extracted_facts[0].id)
    assert [(e.actor, e.from_status, e.to_status) for e in delhi_events] == [
        (FactStatusActor.EXTRACTION, None, FactStatus.ACTIVE),
        (FactStatusActor.SYSTEM, FactStatus.ACTIVE, FactStatus.CONFLICTING),
        (FactStatusActor.USER, FactStatus.CONFLICTING, FactStatus.ACTIVE),
    ]

    # Prior MANUALLY_RESOLVED protection survives restart: terminating Delhi automatically stays OPEN!
    r_term_protected = run_turn(
        "Alice left Delhi.",
        lambda _m: [
            _make_fact(
                subject="Alice",
                predicate="location",
                value="Delhi",
                status=FactStatus.EXPIRED,
                intent=ClaimIntent.TERMINATE,
            )
        ],
    )
    assert len(r_term_protected.open_conflicts) == 1
    assert r_term_protected.open_conflicts[0].conflict_type is ConflictType.TERMINATION
    assert svc_post_man.get_memory_facts(r_delhi.memory.id)[0].status is FactStatus.ACTIVE

    # 4. Normal TERMINATION on single active employer (Anthropic -> EXPIRED, is_ongoing=False)
    r_term_emp = run_turn(
        "Alice quit Anthropic.",
        lambda _m: [
            _make_fact(
                subject="Alice",
                predicate="employer",
                value="Anthropic",
                status=FactStatus.EXPIRED,
                intent=ClaimIntent.TERMINATE,
            )
        ],
    )
    assert len(r_term_emp.resolved_conflicts) == 1
    assert r_term_emp.resolved_conflicts[0].conflict_type is ConflictType.TERMINATION
    assert svc_post_man.get_memory_facts(r_anthropic.memory.id)[0].status is FactStatus.EXPIRED
    assert svc_post_man.get_memory_facts(r_anthropic.memory.id)[0].is_ongoing is False

    # 5. RETRACTION of historical fact (Pune 2018 -> RETRACTED using full-year / DEFINITE overlap)
    r_pune_def = run_turn(
        "Alice lived in Jaipur throughout 2017.",
        lambda _m: [
            _make_fact(
                subject="Alice",
                predicate="location",
                value="Jaipur",
                status=FactStatus.EXPIRED,
                temporal_start=TemporalBound(
                    raw_expression="2017",
                    precision=TemporalPrecision.YEAR,
                    earliest=datetime(2017, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
                    latest=datetime(2017, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
                    covers_full_unit=True,
                ),
                temporal_end=TemporalBound(
                    raw_expression="2017",
                    precision=TemporalPrecision.YEAR,
                    earliest=datetime(2017, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
                    latest=datetime(2017, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
                    covers_full_unit=True,
                ),
                is_ongoing=False,
            )
        ],
    )
    r_retract_pune = run_turn(
        "Actually Alice never lived in Jaipur.",
        lambda _m: [
            _make_fact(
                subject="Alice",
                predicate="location",
                value="Jaipur",
                status=FactStatus.RETRACTED,
                intent=ClaimIntent.RETRACT,
            )
        ],
    )
    assert len(r_retract_pune.resolved_conflicts) == 1
    assert r_retract_pune.resolved_conflicts[0].conflict_type is ConflictType.RETRACTION
    assert svc_post_man.get_memory_facts(r_pune_def.memory.id)[0].status is FactStatus.RETRACTED
    assert r_pune.memory.id != r_pune_def.memory.id

    # 6. HISTORICAL_CHANGE: past Pune claim replaced? Test active role vs earlier expired role
    r_role_curr = run_turn(
        "Alice is a Staff Engineer since 2025.",
        lambda _m: [
            _make_fact(
                subject="Alice",
                predicate="role",
                value="Staff Engineer",
                temporal_start=_year_bound(2025),
                is_ongoing=True,
            )
        ],
    )
    r_role_hist = run_turn(
        "Alice was an Intern in 2019.",
        lambda _m: [
            _make_fact(
                subject="Alice",
                predicate="role",
                value="Intern",
                status=FactStatus.EXPIRED,
                temporal_start=_year_bound(2019),
                temporal_end=_year_bound(2019),
                is_ongoing=False,
            )
        ],
    )
    assert len(r_role_hist.resolved_conflicts) == 1
    assert r_role_hist.resolved_conflicts[0].conflict_type is ConflictType.HISTORICAL_CHANGE
    assert svc_post_man.get_memory_facts(r_role_curr.memory.id)[0].status is FactStatus.ACTIVE
    assert svc_post_man.get_memory_facts(r_role_hist.memory.id)[0].status is FactStatus.EXPIRED

    # 7. DUPLICATE preserves both records, evidence, and confidence while picking richer MONTH precision
    r_dup1 = run_turn(
        "Alice worked at Acme in 2022.",
        lambda _m: [
            _make_fact(
                subject="Alice",
                predicate="employer",
                value="Acme",
                status=FactStatus.EXPIRED,
                confidence=0.98,
                temporal_start=_year_bound(2022),
                temporal_end=_year_bound(2022),
                evidence="Year-level Acme evidence.",
            )
        ],
    )
    r_dup2 = run_turn(
        "Alice worked at Acme in May 2022.",
        lambda _m: [
            _make_fact(
                subject="Alice",
                predicate="employer",
                value="acme",
                status=FactStatus.EXPIRED,
                confidence=0.45,
                temporal_start=_month_bound(2022, 5),
                temporal_end=_month_bound(2022, 5),
                evidence="Month-level Acme evidence.",
            )
        ],
    )
    dup_conflicts = [
        c for c in r_dup2.resolved_conflicts if c.conflict_type is ConflictType.DUPLICATE
    ]
    assert len(dup_conflicts) == 1
    dup_dec = dup_conflicts[0].decision
    assert dup_dec is not None and dup_dec.action is ResolutionAction.MERGE_DUPLICATE
    assert dup_dec.winning_fact_id == r_dup2.extracted_facts[0].id
    assert svc_post_man.get_memory_facts(r_dup1.memory.id)[0].evidence == "Year-level Acme evidence."
    assert svc_post_man.get_memory_facts(r_dup2.memory.id)[0].evidence == "Month-level Acme evidence."
    assert any(
        c.conflict_type is ConflictType.DUPLICATE
        for c in svc_post_man.get_fact_conflict_history(r_dup2.extracted_facts[0].id)
    )
    assert len(svc_post_man.get_memory_conflicts(r_dup2.memory.id)) == len(
        r_dup2.persisted_conflict_ids
    )

    # 8. Multiple facts in one memory with intra-memory transition
    r_multi = run_turn(
        "Bob worked at Beta 2020-2022 and joined Gamma in 2024.",
        lambda _m: [
            _make_fact(
                subject="Bob",
                predicate="employer",
                value="Beta",
                temporal_start=_year_bound(2020),
                temporal_end=_year_bound(2022),
                is_ongoing=False,
            ),
            _make_fact(
                subject="Bob",
                predicate="employer",
                value="Gamma",
                temporal_start=_year_bound(2024),
                is_ongoing=True,
            ),
        ],
    )
    assert len(r_multi.resolved_conflicts) == 1
    multi_facts = svc_post_man.get_memory_facts(r_multi.memory.id)
    assert multi_facts[0].status is FactStatus.SUPERSEDED
    assert multi_facts[1].status is FactStatus.ACTIVE
    beta_hist = svc_post_man.get_fact_status_history(multi_facts[0].id)
    gamma_hist = svc_post_man.get_fact_status_history(multi_facts[1].id)
    assert [(e.actor, e.from_status, e.to_status) for e in beta_hist] == [
        (FactStatusActor.EXTRACTION, None, FactStatus.ACTIVE),
        (FactStatusActor.SYSTEM, FactStatus.ACTIVE, FactStatus.SUPERSEDED),
    ]
    assert [(e.actor, e.from_status, e.to_status) for e in gamma_hist] == [
        (FactStatusActor.EXTRACTION, None, FactStatus.ACTIVE),
    ]


def test_atomicity_rolls_back_all_tables_on_failure_in_any_persistence_step(
    tmp_path: Path,
) -> None:
    """Simulated failures during memory, conflict, decision, or history persistence leave 0 partial writes."""
    db_path = tmp_path / "atomicity.db"
    db, svc = _new_service(
        db_path,
        ScriptedFakeExtractor(
            {
                "Initial 2020-2022 at OldCo.": lambda _m: [
                    _make_fact(
                        value="OldCo",
                        temporal_start=_year_bound(2020),
                        temporal_end=_year_bound(2022),
                        is_ongoing=False,
                    )
                ]
            }
        ),
    )
    seed = svc.process_text("Initial 2020-2022 at OldCo.")

    def _counts() -> tuple[int, int, int, int, int]:
        with db.unit_of_work() as uow:
            c = uow.connection
            return (
                c.execute("SELECT COUNT(*) FROM memories").fetchone()[0],
                c.execute("SELECT COUNT(*) FROM facts").fetchone()[0],
                c.execute("SELECT COUNT(*) FROM conflicts").fetchone()[0],
                c.execute("SELECT COUNT(*) FROM resolution_decisions").fetchone()[0],
                c.execute("SELECT COUNT(*) FROM fact_status_history").fetchone()[0],
            )

    baseline_counts = _counts()
    assert baseline_counts == (1, 1, 0, 0, 1)

    for fail_stage in ("memory_add", "conflict_add", "decision_add", "history_append"):

        class FailingUoW(SQLiteUnitOfWork):
            def __enter__(self) -> "FailingUoW":
                super().__enter__()
                orig_mem_add = self.memories.add
                orig_conf_add = self.conflicts.add
                orig_hist_append = self.status_history.append

                def fail_mem(*args: Any, **kwargs: Any) -> Any:
                    if fail_stage == "memory_add":
                        raise RuntimeError("boom at memory_add")
                    return orig_mem_add(*args, **kwargs)

                def fail_conf(conflict: Any) -> Any:
                    if fail_stage == "conflict_add":
                        raise RuntimeError("boom at conflict_add")
                    if fail_stage == "decision_add" and conflict.decision is not None:
                        raise RuntimeError("boom at decision_add")
                    return orig_conf_add(conflict)

                def fail_hist(*args: Any, **kwargs: Any) -> Any:
                    if fail_stage == "history_append":
                        raise RuntimeError("boom at history_append")
                    return orig_hist_append(*args, **kwargs)

                self.memories.add = fail_mem  # type: ignore[method-assign]
                self.conflicts.add = fail_conf  # type: ignore[method-assign]
                self.status_history.append = fail_hist  # type: ignore[method-assign]
                return self

        bad_svc = PersistentMemoryService(
            unit_of_work_factory=lambda: FailingUoW(db.config),
            extraction_service=ScriptedFakeExtractor(
                {
                    f"Joined NewCo-{fail_stage}.": lambda _m: [
                        _make_fact(
                            value=f"NewCo-{fail_stage}",
                            temporal_start=_year_bound(2024),
                            is_ongoing=True,
                        )
                    ]
                }
            ),
        )
        with pytest.raises(RuntimeError, match=f"boom at {fail_stage}"):
            bad_svc.process_text(f"Joined NewCo-{fail_stage}.")

        assert _counts() == baseline_counts
        assert svc.get_memory_facts(seed.memory.id)[0].status is FactStatus.ACTIVE


def test_optimistic_concurrency_detects_concurrent_write_and_rolls_back(
    tmp_path: Path,
) -> None:
    """Concurrent DB update between candidate load and persistence fails cleanly without partial writes."""
    db_path = tmp_path / "concurrency.db"
    db, seed_svc = _new_service(
        db_path,
        ScriptedFakeExtractor(
            {
                "Worked at OldCo 2020-2022.": lambda _m: [
                    _make_fact(
                        value="OldCo",
                        temporal_start=_year_bound(2020),
                        temporal_end=_year_bound(2022),
                        is_ongoing=False,
                    )
                ]
            }
        ),
    )
    seed_res = seed_svc.process_text("Worked at OldCo 2020-2022.")
    old_fid = seed_res.extracted_facts[0].id

    # Simulate a concurrent writer modifying the candidate fact right after candidate loading
    class InterleavingExtractor:
        def extract_facts(self, memory_record: MemoryRecord) -> list[ExtractedFact]:
            memory_record.extracted_facts = [
                _make_fact(
                    value="NewCo",
                    temporal_start=_year_bound(2024),
                    is_ongoing=True,
                )
            ]
            memory_record.extraction_status = ExtractionStatus.COMPLETED
            return memory_record.extracted_facts

    class ConcurrentInterceptingService(PersistentMemoryService):
        def _load_subject_candidates_and_conflicts(self, incoming_memory: MemoryRecord):
            loaded = super()._load_subject_candidates_and_conflicts(incoming_memory)
            # Concurrent transaction bumps version from 1 -> 2 after candidate snapshot!
            with db.unit_of_work() as concurrent_uow:
                concurrent_uow.facts.update_is_ongoing(
                    old_fid, is_ongoing=None, expected_version=1
                )
                concurrent_uow.commit()
            return loaded

    racing_svc = ConcurrentInterceptingService(
        database=db,
        extraction_service=InterleavingExtractor(),
    )
    with pytest.raises(PersistentMemoryConcurrencyError, match="Concurrent modification"):
        racing_svc.process_text("Joined NewCo in 2024.")

    # Verify incoming memory did NOT commit and existing concurrent state (version 2) survived cleanly
    with db.unit_of_work() as check_uow:
        assert len(check_uow.memories.list_memories()) == 1
        assert check_uow.facts.get_version(old_fid) == 2


def test_manual_resolution_dismissal_terminal_rejection_and_staleness(
    tmp_path: Path,
) -> None:
    """Manual resolution and dismissal persist atomically and reject terminal or stale conflicts."""
    db_path = tmp_path / "manual.db"

    def add_claim(text: str, value: str) -> PersistentMemoryResult:
        _, svc = _new_service(
            db_path,
            ScriptedFakeExtractor(
                {text: lambda _m: [_make_fact(predicate="location", value=value, is_ongoing=True)]}
            ),
        )
        return svc.process_text(text)

    r1 = add_claim("Live in Pune.", "Pune")
    r2 = add_claim("Live in Goa.", "Goa")
    conflict_id = r2.open_conflicts[0].id

    _, svc = _new_service(db_path, ScriptedFakeExtractor({}))
    # Dismissing restores both Pune and Goa back to ACTIVE and locks conflict as DISMISSED
    dismiss_outcome = svc.dismiss_conflict(
        conflict_id, rationale="Dual residence permitted."
    )
    assert dismiss_outcome.conflict.status is ConflictStatus.DISMISSED
    assert svc.get_memory_facts(r1.memory.id)[0].status is FactStatus.ACTIVE
    assert svc.get_memory_facts(r2.memory.id)[0].status is FactStatus.ACTIVE

    # Attempting to resolve an already-DISMISSED conflict is rejected
    with pytest.raises(InvalidResolutionError):
        svc.resolve_conflict_manually(
            conflict_id,
            action=ResolutionAction.RETRACT_INCOMING,
            rationale="Cannot override dismissal.",
        )

    # Create a new OPEN conflict, then make DB live fact stale externally via status update
    r3 = add_claim("Live in Kochi.", "Kochi")
    stale_conflict_id = r3.open_conflicts[0].id
    db = SQLiteDatabase(StorageConfig(database_path=db_path))
    with db.unit_of_work() as uow:
        ver = uow.facts.get_version(r3.extracted_facts[0].id)
        assert ver is not None
        uow.facts.update_status(
            r3.extracted_facts[0].id,
            status=FactStatus.EXPIRED,
            expected_version=ver,
            is_ongoing=False,
        )
        uow.commit()

    with pytest.raises(StaleConflictError):
        svc.resolve_conflict_manually(
            stale_conflict_id,
            action=ResolutionAction.RETRACT_EXISTING,
            rationale="Should fail due to stale live fact.",
        )


def test_completed_memory_process_memory_timestamp_semantics_and_outcome_attribution_guard(
    tmp_path: Path,
) -> None:
    """process_memory handles COMPLETED records without calling extractor and guards missing mappings."""
    db_path = tmp_path / "process_mem.db"
    failing_ext = FailingFakeExtractor(RuntimeError("Extractor must not run for COMPLETED"))
    _, svc = _new_service(db_path, failing_ext)

    old_created = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    pre_extracted = MemoryRecord(
        original_text="Works at OpenAI.",
        created_at=old_created,
        extraction_status=ExtractionStatus.COMPLETED,
        extracted_facts=[_make_fact(value="OpenAI", is_ongoing=True)],
    )
    res = svc.process_memory(pre_extracted)
    assert failing_ext.calls == 0
    assert res.memory.created_at == old_created
    # Extraction/baseline history event timestamp does NOT pretend MemoryRecord.created_at is exact extraction time
    assert res.status_history_events[0].changed_at >= res.recorded_at - timedelta(seconds=5)
    assert res.status_history_events[0].changed_at > old_created

    with pytest.raises(DuplicateMemoryError):
        svc.process_memory(pre_extracted)

    # Custom resolver that mutates a fact without populating mutated_fact_ids is attributed safely or fails loudly
    from app.conflict import ConflictResolutionService

    m_old = MemoryRecord(
        original_text="Worked at Alpha 2020-2021.",
        extraction_status=ExtractionStatus.COMPLETED,
        extracted_facts=[
            _make_fact(
                value="Alpha",
                temporal_start=_year_bound(2020),
                temporal_end=_year_bound(2021),
                is_ongoing=False,
            )
        ],
    )
    svc.process_memory(m_old)

    class MissingMutatedIdsResolver(ConflictResolutionService):
        def resolve_batch(self, conflicts, memories, *, resolved_conflicts=()):
            batch = super().resolve_batch(
                conflicts, memories, resolved_conflicts=resolved_conflicts
            )
            # Rebuild outcomes stripping mutated_fact_ids to exercise safe fallback attribution
            stripped = tuple(
                item.model_copy(update={"mutated_fact_ids": ()})
                for item in batch.resolved
            )
            return batch.model_copy(update={"resolved": stripped})

    m_new = MemoryRecord(
        original_text="Joined Beta in 2024.",
        extraction_status=ExtractionStatus.COMPLETED,
        extracted_facts=[
            _make_fact(value="Beta", temporal_start=_year_bound(2024), is_ongoing=True)
        ],
    )
    svc_fallback = PersistentMemoryService(
        database=SQLiteDatabase(StorageConfig(database_path=db_path)),
        extraction_service=failing_ext,
        resolution_service=MissingMutatedIdsResolver(),
    )
    assert issubclass(PersistentMemoryProcessingError, PersistentMemoryError)
    res_fb = svc_fallback.process_memory(m_new)
    assert len(res_fb.resolved_conflicts) == 1
    assert svc_fallback.get_memory_facts(m_old.id)[0].status is FactStatus.SUPERSEDED


def test_manual_resolution_and_dismissal_of_intra_memory_conflicts_across_restart(
    tmp_path: Path,
) -> None:
    """Intra-memory OPEN conflicts persist cleanly and support manual resolution & dismissal after restart."""
    db_path = tmp_path / "intra_manual.db"
    extractor = ScriptedFakeExtractor(
        {
            "I live in Mumbai and I live in Delhi.": lambda _m: [
                _make_fact(
                    subject="Alice",
                    predicate="location",
                    value="Mumbai",
                    is_ongoing=True,
                ),
                _make_fact(
                    subject="Alice",
                    predicate="location",
                    value="Delhi",
                    is_ongoing=True,
                ),
            ],
            "I work at Google and I work at Meta.": lambda _m: [
                _make_fact(
                    subject="Bob",
                    predicate="employer",
                    value="Google",
                    is_ongoing=True,
                ),
                _make_fact(
                    subject="Bob",
                    predicate="employer",
                    value="Meta",
                    is_ongoing=True,
                ),
            ],
        }
    )

    _, svc1 = _new_service(db_path, extractor)
    res_loc = svc1.process_text("I live in Mumbai and I live in Delhi.")
    res_emp = svc1.process_text("I work at Google and I work at Meta.")
    assert len(res_loc.open_conflicts) == 1
    assert len(res_emp.open_conflicts) == 1
    intra_loc = res_loc.open_conflicts[0]
    intra_emp = res_emp.open_conflicts[0]
    assert intra_loc.existing_fact.memory_id == intra_loc.incoming_fact.memory_id == res_loc.memory.id
    assert intra_emp.existing_fact.memory_id == intra_emp.incoming_fact.memory_id == res_emp.memory.id

    # Simulated application restart
    _, svc2 = _new_service(db_path, ScriptedFakeExtractor({}))
    man_out = svc2.resolve_conflict_manually(
        intra_loc.id,
        action=ResolutionAction.RETRACT_EXISTING,
        rationale="Keep the non-retracted location assertion.",
    )
    assert man_out.conflict.status is ConflictStatus.MANUALLY_RESOLVED
    retracted_fid = intra_loc.existing_fact.fact_id
    winner_fid = intra_loc.incoming_fact.fact_id

    facts_loc = {f.id: f for f in svc2.get_memory_facts(res_loc.memory.id)}
    assert facts_loc[retracted_fid].status is FactStatus.RETRACTED
    assert facts_loc[winner_fid].status is FactStatus.ACTIVE
    assert [(e.actor, e.from_status, e.to_status) for e in svc2.get_fact_status_history(retracted_fid)] == [
        (FactStatusActor.EXTRACTION, None, FactStatus.ACTIVE),
        (FactStatusActor.SYSTEM, FactStatus.ACTIVE, FactStatus.CONFLICTING),
        (FactStatusActor.USER, FactStatus.CONFLICTING, FactStatus.RETRACTED),
    ]
    assert [(e.actor, e.from_status, e.to_status) for e in svc2.get_fact_status_history(winner_fid)] == [
        (FactStatusActor.EXTRACTION, None, FactStatus.ACTIVE),
        (FactStatusActor.SYSTEM, FactStatus.ACTIVE, FactStatus.CONFLICTING),
        (FactStatusActor.USER, FactStatus.CONFLICTING, FactStatus.ACTIVE),
    ]

    # Dismiss intra-memory employment conflict across restart -> restores both facts to ACTIVE
    dis_out = svc2.dismiss_conflict(
        intra_emp.id, rationale="Dual roles intentionally coexist."
    )
    assert dis_out.conflict.status is ConflictStatus.DISMISSED
    emp_facts = svc2.get_memory_facts(res_emp.memory.id)
    assert [f.status for f in emp_facts] == [FactStatus.ACTIVE, FactStatus.ACTIVE]


def test_ambiguous_or_missing_mutation_attribution_fails_safely_and_rolls_back(
    tmp_path: Path,
) -> None:
    """Ambiguous or missing outcome attribution raises PersistentMemoryProcessingError with full rollback."""
    from app.conflict import BatchResolutionOutcome, ConflictResolutionService

    db_path = tmp_path / "ambiguous_attr.db"
    db, seed_svc = _new_service(
        db_path,
        ScriptedFakeExtractor(
            {
                "Alice worked at Alpha 2020-2021.": lambda _m: [
                    _make_fact(
                        subject="Alice",
                        value="Alpha",
                        temporal_start=_year_bound(2020),
                        temporal_end=_year_bound(2021),
                        is_ongoing=False,
                    )
                ]
            }
        ),
    )
    seed = seed_svc.process_text("Alice worked at Alpha 2020-2021.")
    seed_fid = seed.extracted_facts[0].id

    # Custom resolver mutates an incoming fact without generating any outcome referencing it
    class UnattributedMutationResolver(ConflictResolutionService):
        def resolve_batch(self, conflicts, memories, *, resolved_conflicts=()):
            for mem in memories:
                for fact in mem.extracted_facts:
                    if fact.value == "Beta":
                        fact.status = FactStatus.SUPERSEDED
            return BatchResolutionOutcome()

    svc_missing = PersistentMemoryService(
        database=db,
        extraction_service=ScriptedFakeExtractor(
            {
                "Alice joined Beta in 2024.": lambda _m: [
                    _make_fact(
                        subject="Alice",
                        value="Beta",
                        temporal_start=_year_bound(2024),
                        is_ongoing=True,
                    )
                ]
            }
        ),
        resolution_service=UnattributedMutationResolver(),
    )
    with pytest.raises(
        PersistentMemoryProcessingError, match="Cannot attribute lifecycle mutation"
    ):
        svc_missing.process_text("Alice joined Beta in 2024.")

    # Custom resolver mutates seed_fid via BOTH outcomes (ambiguous primary attribution)
    class AmbiguousMutationResolver(ConflictResolutionService):
        def resolve_batch(self, conflicts, memories, *, resolved_conflicts=()):
            batch = super().resolve_batch(
                conflicts, memories, resolved_conflicts=resolved_conflicts
            )
            duplicated = (batch.resolved[0], batch.resolved[0])
            return batch.model_copy(update={"resolved": duplicated})

    svc_ambig = PersistentMemoryService(
        database=db,
        extraction_service=ScriptedFakeExtractor(
            {
                "Alice joined Gamma in 2024.": lambda _m: [
                    _make_fact(
                        subject="Alice",
                        value="Gamma",
                        temporal_start=_year_bound(2024),
                        is_ongoing=True,
                    )
                ]
            }
        ),
        resolution_service=AmbiguousMutationResolver(),
    )
    with pytest.raises(
        PersistentMemoryProcessingError, match="Ambiguous multiple resolution outcomes"
    ):
        svc_ambig.process_text("Alice joined Gamma in 2024.")

    # Confirm DB has ONLY seed memory, untouched ACTIVE fact at version 1, and 0 conflicts
    with db.unit_of_work() as uow:
        assert [m.id for m in uow.memories.list_memories()] == [seed.memory.id]
        assert uow.facts.get_version(seed_fid) == 1
        seed_reloaded = uow.facts.get_by_id(seed_fid)
        assert seed_reloaded is not None and seed_reloaded.status is FactStatus.ACTIVE
        assert uow.conflicts.list_by_memories([seed.memory.id]) == []


def test_batch_with_skipped_stale_conflicts_reports_ids_without_persisting_stale_rows(
    tmp_path: Path,
) -> None:
    """Real intra-batch stale conflicts are surfaced in skipped_conflict_ids without DB persistence."""
    db_path = tmp_path / "skipped_batch.db"
    _, svc1 = _new_service(
        db_path,
        ScriptedFakeExtractor(
            {
                "Alice worked at IBM 2020-2024.": lambda _m: [
                    _make_fact(
                        subject="Alice",
                        predicate="employer",
                        value="IBM",
                        temporal_start=_year_bound(2020),
                        temporal_end=_year_bound(2024),
                        is_ongoing=False,
                    )
                ]
            }
        ),
    )
    seed = svc1.process_text("Alice worked at IBM 2020-2024.")

    # Incoming memory has both a RETRACTION of IBM (priority 0 -> RETRACTED)
    # and a later UPDATE on IBM (priority 2 -> SkippedConflict due to RETRACTED live status).
    _, svc2 = _new_service(
        db_path,
        ScriptedFakeExtractor(
            {
                "Alice never worked at IBM and joined Stripe in 2025.": lambda _m: [
                    _make_fact(
                        subject="Alice",
                        predicate="employer",
                        value="IBM",
                        status=FactStatus.RETRACTED,
                        intent=ClaimIntent.RETRACT,
                    ),
                    _make_fact(
                        subject="Alice",
                        predicate="employer",
                        value="Stripe",
                        temporal_start=_year_bound(2025),
                        is_ongoing=True,
                    ),
                ]
            }
        ),
    )
    result = svc2.process_text("Alice never worked at IBM and joined Stripe in 2025.")

    assert len(result.resolved_conflicts) == 1
    assert result.resolved_conflicts[0].conflict_type is ConflictType.RETRACTION
    assert len(result.skipped_conflicts) == 1
    assert result.skipped_conflicts[0].conflict.conflict_type is ConflictType.UPDATE
    assert result.persisted_conflict_ids == (result.resolved_conflicts[0].id,)
    assert result.skipped_conflict_ids == (result.skipped_conflicts[0].conflict.id,)

    # Reopen DB and confirm skipped stale UPDATE row was never persisted, while RETRACTION & status survived
    _, svc3 = _new_service(db_path, ScriptedFakeExtractor({}))
    persisted = svc3.get_memory_conflicts(result.memory.id)
    assert [c.id for c in persisted] == [result.resolved_conflicts[0].id]
    assert svc3.get_memory_facts(seed.memory.id)[0].status is FactStatus.RETRACTED


def test_importing_and_using_completed_persistent_service_does_not_load_gemini(
    tmp_path: Path,
) -> None:
    """Importing PersistentMemoryService and running on COMPLETED memories skips Gemini/dotenv."""
    backend_dir = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.pop("GEMINI_API_KEY", None)
    env["PYTHONPATH"] = str(backend_dir)
    db_file = tmp_path / "isolated.db"

    script = "\n".join(
        [
            "import sys",
            "from app.core import StorageConfig",
            "from app.storage import SQLiteDatabase",
            "from app.services import PersistentMemoryService",
            "from app.models import MemoryRecord, ExtractedFact, ExtractionStatus",
            "assert 'app.memory.extraction' not in sys.modules",
            "assert 'google.genai' not in sys.modules",
            "assert 'dotenv' not in sys.modules",
            f"db = SQLiteDatabase(StorageConfig(database_path={str(db_file)!r}))",
            "svc = PersistentMemoryService(database=db)",
            "m = MemoryRecord(original_text='Lives in Tokyo', extraction_status=ExtractionStatus.COMPLETED, extracted_facts=[ExtractedFact(subject='user', predicate='location', value='Tokyo', is_ongoing=True)])",
            "res = svc.process_memory(m)",
            "assert len(res.extracted_facts) == 1",
            "assert 'app.memory.extraction' not in sys.modules",
            "assert 'google.genai' not in sys.modules",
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
