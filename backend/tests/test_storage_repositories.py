"""Comprehensive repository CRUD, concurrency, and history tests for Stage 5.3."""

import calendar
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from uuid import uuid4

import pytest

from app.conflict import ConflictDetectionService, ConflictResolutionService
from app.core import StorageConfig
from app.models import (
    ConflictRecord,
    ConflictStatus,
    ConflictType,
    ExtractedFact,
    ExtractionStatus,
    FactStatus,
    MemoryRecord,
    MemorySource,
    ResolutionAction,
    ResolutionActor,
    ResolutionDecision,
    TemporalBound,
    TemporalPrecision,
)
from app.storage import (
    DuplicateMemoryError,
    FactStatusActor,
    FactStatusEvent,
    ImmutableRecordError,
    OptimisticLockError,
    RecordNotFoundError,
    RepositoryIntegrityError,
    SQLiteDatabase,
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


def _init_db(tmp_path: Path, name: str = "repos.db") -> SQLiteDatabase:
    db = SQLiteDatabase(StorageConfig(database_path=tmp_path / name))
    db.initialize()
    return db


def test_memory_repository_crud_ordering_empty_and_duplicate_rejection(tmp_path: Path) -> None:
    """MemoryRepository preserves ordering, empty facts, verbatim text, subject queries, and uniqueness."""
    db = _init_db(tmp_path)

    f1 = ExtractedFact(
        subject="  Alice  ",
        predicate="employer",
        value="Google",
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2023),
        is_ongoing=False,
        evidence="Worked at Google 2020-2023.",
    )
    f2 = ExtractedFact(
        subject="Alice",
        predicate="location",
        value="Seattle",
        temporal_start=_month_bound(2024, 2),
        is_ongoing=True,
        evidence=None,
    )
    m_alice = MemoryRecord(
        original_text="  I worked at Google and now live in Seattle.  ",
        created_at=datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc),
        source=MemorySource.CONVERSATION,
        extracted_facts=[f1, f2],
        extraction_status=ExtractionStatus.COMPLETED,
        metadata={"turn": 1},
    )
    m_empty = MemoryRecord(
        original_text="Thanks!",
        created_at=datetime(2026, 1, 2, 10, 0, 0, tzinfo=timezone.utc),
        extracted_facts=[],
        extraction_status=ExtractionStatus.COMPLETED,
    )
    m_bob = MemoryRecord(
        original_text="Bob works at Stripe.",
        created_at=datetime(2026, 1, 3, 10, 0, 0, tzinfo=timezone.utc),
        extracted_facts=[
            ExtractedFact(subject="Bob", predicate="employer", value="Stripe", is_ongoing=True)
        ],
        extraction_status=ExtractionStatus.COMPLETED,
    )

    with db.unit_of_work() as uow:
        uow.memories.add(m_bob)
        uow.memories.add(m_alice, idempotency_key="msg-1")
        uow.memories.add(m_empty)
        uow.commit()

    with db.unit_of_work() as uow:
        assert uow.memories.exists(m_alice.id) is True
        assert uow.memories.exists(uuid4()) is False

        loaded_alice = uow.memories.get_by_id(m_alice.id)
        assert loaded_alice == m_alice
        assert loaded_alice is not None
        assert loaded_alice.original_text == "  I worked at Google and now live in Seattle.  "
        assert [f.id for f in loaded_alice.extracted_facts] == [f1.id, f2.id]

        loaded_empty = uow.memories.get_by_id(m_empty.id)
        assert loaded_empty == m_empty
        assert loaded_empty is not None and loaded_empty.extracted_facts == []

        listed = uow.memories.list_memories()
        assert [m.id for m in listed] == [m_alice.id, m_empty.id, m_bob.id]
        assert [m.id for m in uow.memories.list_memories(limit=2, offset=1)] == [
            m_empty.id,
            m_bob.id,
        ]

        # Normalized subject lookup returns complete MemoryRecord including all facts
        alice_matches = uow.memories.list_by_subjects(["alice"])
        assert [m.id for m in alice_matches] == [m_alice.id]
        assert len(alice_matches[0].extracted_facts) == 2

    # Reject duplicate memory ID cleanly
    with db.unit_of_work() as uow:
        with pytest.raises(DuplicateMemoryError):
            uow.memories.add(m_alice)

    # Atomicity: if adding a memory's 2nd fact fails (e.g. duplicate fact ID already in DB), memory is NOT left behind
    duplicate_fact_id_mem = MemoryRecord(
        original_text="Collision test",
        extracted_facts=[
            ExtractedFact(subject="Alice", predicate="role", value="Engineer"),
            ExtractedFact(id=f1.id, subject="Alice", predicate="role", value="Staff"),
        ],
        extraction_status=ExtractionStatus.COMPLETED,
    )
    with db.unit_of_work() as uow:
        with pytest.raises(RepositoryIntegrityError):
            uow.memories.add(duplicate_fact_id_mem)

    with db.unit_of_work() as uow:
        assert uow.memories.get_by_id(duplicate_fact_id_mem.id) is None


def test_fact_repository_queries_optimistic_locking_and_error_distinction(tmp_path: Path) -> None:
    """FactRepository queries, independent is_ongoing/status updates, version CAS, and errors."""
    db = _init_db(tmp_path)

    f1 = ExtractedFact(subject="  User ", predicate="employer", value="Google", is_ongoing=True)
    f2 = ExtractedFact(subject="user", predicate="location", value="Mumbai", is_ongoing=None)
    mem = MemoryRecord(
        original_text="I work at Google and live in Mumbai.",
        extracted_facts=[f1, f2],
        extraction_status=ExtractionStatus.COMPLETED,
    )
    with db.unit_of_work() as uow:
        uow.memories.add(mem)
        uow.commit()

    with db.unit_of_work() as uow:
        assert uow.facts.get_by_id(f1.id) == f1
        assert uow.facts.get_by_id(uuid4()) is None
        assert uow.facts.get_version(f1.id) == 1
        assert uow.facts.get_version(uuid4()) is None
        assert [f.id for f in uow.facts.list_by_memory(mem.id)] == [f1.id, f2.id]
        assert [f.id for f in uow.facts.list_by_subject("USER")] == [f1.id, f2.id]

        # Update is_ongoing independently (status remains ACTIVE, version 1 -> 2)
        t1 = datetime(2026, 2, 1, 12, 0, 0, tzinfo=timezone.utc)
        new_ver = uow.facts.update_is_ongoing(
            f1.id, is_ongoing=False, expected_version=1, updated_at=t1
        )
        assert new_ver == 2

        # Update status only without altering is_ongoing (version 2 -> 3)
        t2 = t1 + timedelta(minutes=5)
        new_ver2 = uow.facts.update_status(
            f1.id, status=FactStatus.SUPERSEDED, expected_version=2, updated_at=t2
        )
        assert new_ver2 == 3

        # Update f2 setting both status and is_ongoing=False (version 1 -> 2)
        new_ver_f2 = uow.facts.update_status(
            f2.id, status=FactStatus.EXPIRED, expected_version=1, is_ongoing=False
        )
        assert new_ver_f2 == 2
        uow.commit()

    with db.unit_of_work() as uow:
        reloaded_f1 = uow.facts.get_by_id(f1.id)
        reloaded_f2 = uow.facts.get_by_id(f2.id)
        assert reloaded_f1 is not None
        assert reloaded_f1.status is FactStatus.SUPERSEDED
        assert reloaded_f1.is_ongoing is False
        assert uow.facts.get_version(f1.id) == 3
        assert reloaded_f2 is not None
        assert reloaded_f2.status is FactStatus.EXPIRED
        assert reloaded_f2.is_ongoing is False

        # Distinguish stale version (OptimisticLockError) vs missing fact (RecordNotFoundError)
        with pytest.raises(OptimisticLockError, match="expected 2, found 3"):
            uow.facts.update_status(f1.id, status=FactStatus.EXPIRED, expected_version=2)

    with db.unit_of_work() as uow:
        with pytest.raises(RecordNotFoundError):
            uow.facts.update_status(uuid4(), status=FactStatus.EXPIRED, expected_version=1)

    # Incremental add_for_memory respects FK errors on nonexistent memory_id
    orphan_fact = ExtractedFact(subject="user", predicate="role", value="Founder")
    with db.unit_of_work() as uow:
        with pytest.raises(RepositoryIntegrityError):
            uow.facts.add_for_memory(uuid4(), [orphan_fact])


def test_conflict_and_decision_repositories_open_resolved_and_provenance(tmp_path: Path) -> None:
    """Conflicts and decisions persist atomically, reject bad provenance, and filter by fact/memory/status."""
    db = _init_db(tmp_path)
    detector = ConflictDetectionService()
    resolver = ConflictResolutionService()

    f_old = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Google",
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2023),
        is_ongoing=False,
    )
    m_old = MemoryRecord(
        original_text="Worked at Google 2020-2023.",
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        extracted_facts=[f_old],
        extraction_status=ExtractionStatus.COMPLETED,
    )
    f_new = ExtractedFact(
        subject="user",
        predicate="employer",
        value="Anthropic",
        temporal_start=_year_bound(2024),
        is_ongoing=True,
    )
    m_new = MemoryRecord(
        original_text="Joined Anthropic in 2024.",
        created_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
        extracted_facts=[f_new],
        extraction_status=ExtractionStatus.COMPLETED,
    )
    f_contra = ExtractedFact(
        subject="user",
        predicate="employer",
        value="OpenAI",
        temporal_start=_year_bound(2024),
        is_ongoing=True,
    )
    m_contra = MemoryRecord(
        original_text="I also work at OpenAI since 2024.",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        extracted_facts=[f_contra],
        extraction_status=ExtractionStatus.COMPLETED,
    )

    c_auto_open = detector.detect_from_record(m_new, f_new, [m_old])[0]
    c_auto_resolved = resolver.resolve_automatically(c_auto_open, [m_old, m_new]).conflict
    c_open = detector.detect_from_record(m_contra, f_contra, [m_new])[0]
    assert c_auto_resolved.status is ConflictStatus.AUTO_RESOLVED
    assert c_open.status is ConflictStatus.OPEN

    with db.unit_of_work() as uow:
        uow.memories.add(m_old)
        uow.memories.add(m_new)
        uow.memories.add(m_contra)
        # Add resolved conflict atomically with its decision + an OPEN conflict
        uow.conflicts.add(c_auto_resolved)
        uow.conflicts.add(c_open)
        uow.commit()

    with db.unit_of_work() as uow:
        assert uow.conflicts.get_by_id(c_auto_resolved.id) == c_auto_resolved
        assert uow.conflicts.get_by_id(c_open.id) == c_open
        assert uow.conflicts.get_by_id(uuid4()) is None

        loaded_dec = uow.decisions.get_by_conflict_id(c_auto_resolved.id)
        assert loaded_dec == c_auto_resolved.decision
        assert uow.decisions.get_by_conflict_id(c_open.id) is None

        assert [c.id for c in uow.conflicts.list_by_fact(f_new.id)] == [
            c_auto_resolved.id,
            c_open.id,
        ]
        assert [c.id for c in uow.conflicts.list_by_memories([m_old.id])] == [c_auto_resolved.id]
        assert [c.id for c in uow.conflicts.list_by_status(ConflictStatus.OPEN)] == [c_open.id]
        assert [c.id for c in uow.conflicts.list_by_status(ConflictStatus.AUTO_RESOLVED)] == [
            c_auto_resolved.id
        ]

    # Attach manual decision separately to c_open in another UoW
    manual_dec = ResolutionDecision(
        action=ResolutionAction.RETRACT_INCOMING,
        decided_by=ResolutionActor.USER,
        winning_fact_id=f_new.id,
        affected_fact_ids=(f_contra.id,),
        rationale="Anthropic is current employer.",
    )
    with db.unit_of_work() as uow:
        uow.decisions.add(
            c_open.id,
            manual_dec,
            target_status=ConflictStatus.MANUALLY_RESOLVED,
        )
        uow.commit()

    with db.unit_of_work() as uow:
        finalized = uow.conflicts.get_by_id(c_open.id)
        assert finalized is not None
        assert finalized.status is ConflictStatus.MANUALLY_RESOLVED
        assert finalized.decision == manual_dec

        # Overwriting an existing decision rejects cleanly
        with pytest.raises(ImmutableRecordError):
            uow.decisions.add(
                c_open.id, manual_dec, target_status=ConflictStatus.MANUALLY_RESOLVED
            )

    # Invalid provenance referencing unpersisted memory/fact fails FK constraint
    ghost_m = MemoryRecord(
        original_text="Unstored",
        extracted_facts=[ExtractedFact(subject="user", predicate="employer", value="Ghost")],
        extraction_status=ExtractionStatus.COMPLETED,
    )
    bad_conflict = detector.detect_from_record(
        ghost_m, ghost_m.extracted_facts[0], [m_new]
    )[0]
    with db.unit_of_work() as uow:
        with pytest.raises(RepositoryIntegrityError):
            uow.conflicts.add(bad_conflict)


def test_status_history_repository_append_ordering_nullable_and_trigger_locks(
    tmp_path: Path,
) -> None:
    """Status history appends ordered events with nullable fields and blocks update/delete."""
    db = _init_db(tmp_path)

    f1 = ExtractedFact(subject="user", predicate="location", value="Mumbai", is_ongoing=True)
    m1 = MemoryRecord(
        original_text="I live in Mumbai.",
        extracted_facts=[f1],
        extraction_status=ExtractionStatus.COMPLETED,
    )
    f2 = ExtractedFact(subject="user", predicate="location", value="Delhi", is_ongoing=True)
    m2 = MemoryRecord(
        original_text="I live in Delhi.",
        extracted_facts=[f2],
        extraction_status=ExtractionStatus.COMPLETED,
    )
    conflict = ConflictDetectionService().detect_from_record(m2, f2, [m1])[0]

    t1 = datetime(2026, 3, 1, 10, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 3, 1, 10, 0, 1, tzinfo=timezone.utc)
    t3 = datetime(2026, 3, 1, 10, 0, 2, tzinfo=timezone.utc)

    with db.unit_of_work() as uow:
        uow.memories.add(m1)
        uow.memories.add(m2)
        uow.conflicts.add(conflict)
        ev1 = FactStatusEvent(
            fact_id=f1.id,
            memory_id=m1.id,
            from_status=None,
            to_status=FactStatus.ACTIVE,
            from_is_ongoing=None,
            to_is_ongoing=True,
            conflict_id=None,
            actor=FactStatusActor.EXTRACTION,
            rationale=None,
            changed_at=t1,
        )
        ev2 = FactStatusEvent(
            fact_id=f1.id,
            memory_id=m1.id,
            from_status=FactStatus.ACTIVE,
            to_status=FactStatus.ACTIVE,
            from_is_ongoing=True,
            to_is_ongoing=False,
            conflict_id=None,
            actor=FactStatusActor.SYSTEM,
            rationale="Clarified ongoing flag without status change.",
            changed_at=t2,
        )
        ev3 = FactStatusEvent(
            fact_id=f1.id,
            memory_id=m1.id,
            from_status=FactStatus.ACTIVE,
            to_status=FactStatus.CONFLICTING,
            from_is_ongoing=False,
            to_is_ongoing=False,
            conflict_id=conflict.id,
            actor=FactStatusActor.SYSTEM,
            rationale="Contradiction detected.",
            changed_at=t3,
        )
        id1 = uow.status_history.append(ev1)
        id2 = uow.status_history.append(ev2)
        id3 = uow.status_history.append(ev3)
        assert id1 < id2 < id3
        uow.commit()

    with db.unit_of_work() as uow:
        history = uow.status_history.list_by_fact(f1.id)
        assert len(history) == 3
        assert history[0].from_status is None
        assert history[0].from_is_ongoing is None
        assert history[0].to_is_ongoing is True
        assert history[0].conflict_id is None
        assert history[0].rationale is None
        assert history[1].from_status is FactStatus.ACTIVE
        assert history[1].to_status is FactStatus.ACTIVE
        assert history[1].from_is_ongoing is True
        assert history[1].to_is_ongoing is False
        assert history[2].conflict_id == conflict.id
        assert history[2].actor is FactStatusActor.SYSTEM

        # Attempted direct SQL updates/deletes blocked by append-only SQLite triggers
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            uow.connection.execute(
                "UPDATE fact_status_history SET to_status = 'expired' WHERE fact_id = ?",
                (str(f1.id),),
            )
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            uow.connection.execute(
                "DELETE FROM fact_status_history WHERE fact_id = ?",
                (str(f1.id),),
            )
