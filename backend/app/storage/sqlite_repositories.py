"""Concrete SQLite repositories delegating serialization to Stage 5.2 mappers."""

from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
import sqlite3
from typing import Any
from uuid import UUID

from pydantic import ValidationError

from app.conflict.detector import normalize_subject_key
from app.models.conflict import ConflictRecord, ConflictStatus, ResolutionDecision
from app.models.memory import ExtractedFact, FactStatus, MemoryRecord
from app.storage.exceptions import (
    DuplicateMemoryError,
    ImmutableRecordError,
    OptimisticLockError,
    RecordNotFoundError,
    RepositoryIntegrityError,
    StorageError,
)
from app.storage.repositories import FactStatusActor, FactStatusEvent
from app.storage.serialization import (
    SerializationError,
    conflict_record_to_row,
    deserialize_datetime,
    deserialize_enum,
    deserialize_is_ongoing_db,
    deserialize_uuid,
    extracted_fact_to_row,
    memory_record_to_row,
    resolution_decision_to_row,
    row_to_conflict_record,
    row_to_extracted_fact,
    row_to_memory_record,
    row_to_resolution_decision,
    serialize_datetime,
    serialize_enum,
    serialize_is_ongoing_db,
    serialize_uuid,
)

_UNSET = object()


def _translate_sqlite_integrity_error(
    exc: sqlite3.IntegrityError,
    *,
    entity: str,
) -> StorageError:
    """Translate raw sqlite3.IntegrityError messages into domain storage exceptions."""
    detail = str(exc)
    lowered = detail.lower()
    if "unique constraint failed: memories.id" in lowered or (
        "unique constraint failed: memories.idempotency_key" in lowered
    ):
        return DuplicateMemoryError(f"Duplicate {entity}: {detail}")
    if (
        "immutable" in lowered
        or "append-only" in lowered
        or "reopened" in lowered
        or "cannot be deleted" in lowered
    ):
        return ImmutableRecordError(detail)
    return RepositoryIntegrityError(f"Integrity constraint failed for {entity}: {detail}")


def _validate_positive_version(version: int) -> int:
    if type(version) is not int:
        raise TypeError(
            f"expected_version must be an int, got {type(version).__name__}."
        )
    if version < 1:
        raise ValueError(f"expected_version must be >= 1, got {version}.")
    return version


def _effective_updated_at(updated_at: datetime | None) -> datetime:
    if updated_at is None:
        return datetime.now(timezone.utc)
    if not isinstance(updated_at, datetime):
        raise TypeError("updated_at must be a timezone-aware datetime or None.")
    # Validate tz-awareness via canonical Stage 5.2 datetime serializer rule.
    serialize_datetime(updated_at)
    return updated_at


class SQLiteMemoryRepository:
    """SQLite implementation of MemoryRepository sharing a UnitOfWork connection."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        begin_write: Callable[[], None],
        mark_failed: Callable[[], None],
    ) -> None:
        self._conn = conn
        self._begin_write = begin_write
        self._mark_failed = mark_failed

    def add(
        self,
        memory: MemoryRecord,
        *,
        idempotency_key: str | None = None,
        updated_at: datetime | None = None,
    ) -> None:
        if not isinstance(memory, MemoryRecord):
            raise TypeError("memory must be a MemoryRecord instance.")
        mem_row = memory_record_to_row(memory, idempotency_key=idempotency_key)
        fact_rows = [
            extracted_fact_to_row(
                fact,
                memory_id=memory.id,
                fact_index=idx,
                version=1,
                updated_at=_effective_updated_at(updated_at),
            )
            for idx, fact in enumerate(memory.extracted_facts)
        ]

        self._begin_write()
        try:
            self._conn.execute(
                """
                INSERT INTO memories (
                    id, original_text, created_at, source, extraction_status,
                    metadata_json, idempotency_key
                )
                VALUES (
                    :id, :original_text, :created_at, :source, :extraction_status,
                    :metadata_json, :idempotency_key
                )
                """,
                mem_row,
            )
            for f_row in fact_rows:
                self._conn.execute(
                    """
                    INSERT INTO facts (
                        id, memory_id, fact_index, subject, subject_norm,
                        predicate, predicate_norm, value, valid_from, valid_until,
                        temporal_start_json, temporal_end_json, confidence, status,
                        intent, is_ongoing, evidence, version, updated_at
                    )
                    VALUES (
                        :id, :memory_id, :fact_index, :subject, :subject_norm,
                        :predicate, :predicate_norm, :value, :valid_from, :valid_until,
                        :temporal_start_json, :temporal_end_json, :confidence, :status,
                        :intent, :is_ongoing, :evidence, :version, :updated_at
                    )
                    """,
                    f_row,
                )
        except sqlite3.IntegrityError as exc:
            self._mark_failed()
            raise _translate_sqlite_integrity_error(exc, entity="MemoryRecord") from exc
        except Exception:
            self._mark_failed()
            raise

    def get_by_id(self, memory_id: UUID) -> MemoryRecord | None:
        mem_id_str = serialize_uuid(memory_id)
        mem_row = self._conn.execute(
            "SELECT * FROM memories WHERE id = ?",
            (mem_id_str,),
        ).fetchone()
        if mem_row is None:
            return None

        fact_rows = self._conn.execute(
            "SELECT * FROM facts WHERE memory_id = ? ORDER BY fact_index ASC",
            (mem_id_str,),
        ).fetchall()
        return row_to_memory_record(dict(mem_row), (dict(row) for row in fact_rows))

    def get_by_idempotency_key(self, idempotency_key: str) -> MemoryRecord | None:
        if not isinstance(idempotency_key, str) or not idempotency_key.strip():
            raise ValueError("idempotency_key must be a non-empty string.")
        mem_row = self._conn.execute(
            "SELECT * FROM memories WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if mem_row is None:
            return None

        fact_rows = self._conn.execute(
            "SELECT * FROM facts WHERE memory_id = ? ORDER BY fact_index ASC",
            (str(mem_row["id"]),),
        ).fetchall()
        return row_to_memory_record(dict(mem_row), (dict(row) for row in fact_rows))

    def exists(self, memory_id: UUID) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM memories WHERE id = ? LIMIT 1",
            (serialize_uuid(memory_id),),
        ).fetchone()
        return row is not None

    def list_memories(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        descending: bool = False,
    ) -> list[MemoryRecord]:
        if type(offset) is not int or offset < 0:
            raise ValueError(f"offset must be a non-negative int, got {offset!r}.")
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError(f"limit must be a non-negative int or None, got {limit!r}.")

        direction = "DESC" if descending else "ASC"
        order_clause = f"ORDER BY created_at {direction}, id {direction}"

        if limit is None:
            if offset == 0:
                mem_rows = self._conn.execute(
                    f"SELECT * FROM memories {order_clause}"
                ).fetchall()
            else:
                mem_rows = self._conn.execute(
                    f"SELECT * FROM memories {order_clause} LIMIT -1 OFFSET ?",
                    (offset,),
                ).fetchall()
        else:
            mem_rows = self._conn.execute(
                f"SELECT * FROM memories {order_clause} LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()

        return self._hydrate_memory_rows(mem_rows)

    def list_by_subjects(self, subjects: Iterable[str]) -> list[MemoryRecord]:
        if isinstance(subjects, (str, bytes)):
            raise TypeError("subjects must be an iterable of str, not str or bytes.")
        normalized_subjects = tuple(
            dict.fromkeys(normalize_subject_key(subject) for subject in subjects)
        )
        if not normalized_subjects:
            return []

        placeholders = ",".join("?" for _ in normalized_subjects)
        mem_rows = self._conn.execute(
            f"""
            SELECT m.*
            FROM memories m
            WHERE EXISTS (
                SELECT 1
                FROM facts f
                WHERE f.memory_id = m.id
                  AND f.subject_norm IN ({placeholders})
            )
            ORDER BY m.created_at ASC, m.id ASC
            """,
            normalized_subjects,
        ).fetchall()
        return self._hydrate_memory_rows(mem_rows)

    def _hydrate_memory_rows(self, mem_rows: list[sqlite3.Row]) -> list[MemoryRecord]:
        if not mem_rows:
            return []
        mem_ids = [str(row["id"]) for row in mem_rows]
        placeholders = ",".join("?" for _ in mem_ids)
        fact_rows = self._conn.execute(
            f"""
            SELECT * FROM facts
            WHERE memory_id IN ({placeholders})
            ORDER BY memory_id ASC, fact_index ASC
            """,
            tuple(mem_ids),
        ).fetchall()

        facts_by_memory: dict[str, list[dict[str, Any]]] = {mid: [] for mid in mem_ids}
        for fact_row in fact_rows:
            facts_by_memory[str(fact_row["memory_id"])].append(dict(fact_row))

        return [
            row_to_memory_record(dict(mem_row), facts_by_memory[str(mem_row["id"])])
            for mem_row in mem_rows
        ]


class SQLiteFactRepository:
    """SQLite implementation of FactRepository with strict optimistic concurrency."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        begin_write: Callable[[], None],
        mark_failed: Callable[[], None],
    ) -> None:
        self._conn = conn
        self._begin_write = begin_write
        self._mark_failed = mark_failed

    def add_for_memory(
        self,
        memory_id: UUID,
        facts: Iterable[ExtractedFact],
        *,
        updated_at: datetime | None = None,
    ) -> None:
        if isinstance(facts, (str, bytes)):
            raise TypeError("facts must be an iterable of ExtractedFact, not str or bytes.")
        fact_list = list(facts)
        if not fact_list:
            return

        mem_id_str = serialize_uuid(memory_id)
        ts = _effective_updated_at(updated_at)

        self._begin_write()
        try:
            max_row = self._conn.execute(
                "SELECT COALESCE(MAX(fact_index), -1) AS max_idx FROM facts WHERE memory_id = ?",
                (mem_id_str,),
            ).fetchone()
            base_index = int(max_row["max_idx"]) + 1 if max_row is not None else 0

            for offset, fact in enumerate(fact_list):
                f_row = extracted_fact_to_row(
                    fact,
                    memory_id=memory_id,
                    fact_index=base_index + offset,
                    version=1,
                    updated_at=ts,
                )
                self._conn.execute(
                    """
                    INSERT INTO facts (
                        id, memory_id, fact_index, subject, subject_norm,
                        predicate, predicate_norm, value, valid_from, valid_until,
                        temporal_start_json, temporal_end_json, confidence, status,
                        intent, is_ongoing, evidence, version, updated_at
                    )
                    VALUES (
                        :id, :memory_id, :fact_index, :subject, :subject_norm,
                        :predicate, :predicate_norm, :value, :valid_from, :valid_until,
                        :temporal_start_json, :temporal_end_json, :confidence, :status,
                        :intent, :is_ongoing, :evidence, :version, :updated_at
                    )
                    """,
                    f_row,
                )
        except sqlite3.IntegrityError as exc:
            self._mark_failed()
            raise _translate_sqlite_integrity_error(exc, entity="ExtractedFact") from exc
        except Exception:
            self._mark_failed()
            raise

    def get_by_id(self, fact_id: UUID) -> ExtractedFact | None:
        row = self._conn.execute(
            "SELECT * FROM facts WHERE id = ?",
            (serialize_uuid(fact_id),),
        ).fetchone()
        return None if row is None else row_to_extracted_fact(dict(row))

    def get_version(self, fact_id: UUID) -> int | None:
        row = self._conn.execute(
            "SELECT version FROM facts WHERE id = ?",
            (serialize_uuid(fact_id),),
        ).fetchone()
        return None if row is None else int(row["version"])

    def list_by_memory(self, memory_id: UUID) -> list[ExtractedFact]:
        rows = self._conn.execute(
            "SELECT * FROM facts WHERE memory_id = ? ORDER BY fact_index ASC",
            (serialize_uuid(memory_id),),
        ).fetchall()
        return [row_to_extracted_fact(dict(row)) for row in rows]

    def list_by_subject(self, subject: str) -> list[ExtractedFact]:
        subject_norm = normalize_subject_key(subject)
        rows = self._conn.execute(
            """
            SELECT f.*
            FROM facts f
            JOIN memories m ON m.id = f.memory_id
            WHERE f.subject_norm = ?
            ORDER BY m.created_at ASC, f.fact_index ASC, f.id ASC
            """,
            (subject_norm,),
        ).fetchall()
        return [row_to_extracted_fact(dict(row)) for row in rows]

    def update_status(
        self,
        fact_id: UUID,
        *,
        status: FactStatus,
        expected_version: int,
        is_ongoing: Any = _UNSET,
        updated_at: datetime | None = None,
    ) -> int:
        status_value = serialize_enum(status, FactStatus)
        valid_version = _validate_positive_version(expected_version)
        fact_id_str = serialize_uuid(fact_id)
        updated_iso = serialize_datetime(_effective_updated_at(updated_at))
        include_ongoing = is_ongoing is not _UNSET and is_ongoing is not Ellipsis
        ongoing_db = serialize_is_ongoing_db(is_ongoing) if include_ongoing else None

        self._begin_write()
        try:
            if include_ongoing:
                cursor = self._conn.execute(
                    """
                    UPDATE facts
                    SET status = ?, is_ongoing = ?, version = version + 1, updated_at = ?
                    WHERE id = ? AND version = ?
                    """,
                    (status_value, ongoing_db, updated_iso, fact_id_str, valid_version),
                )
            else:
                cursor = self._conn.execute(
                    """
                    UPDATE facts
                    SET status = ?, version = version + 1, updated_at = ?
                    WHERE id = ? AND version = ?
                    """,
                    (status_value, updated_iso, fact_id_str, valid_version),
                )
        except sqlite3.IntegrityError as exc:
            self._mark_failed()
            raise _translate_sqlite_integrity_error(exc, entity="ExtractedFact") from exc
        except Exception:
            self._mark_failed()
            raise

        self._verify_cas_rowcount(
            cursor.rowcount, fact_id=fact_id, expected_version=valid_version
        )
        return valid_version + 1

    def update_is_ongoing(
        self,
        fact_id: UUID,
        *,
        is_ongoing: bool | None,
        expected_version: int,
        updated_at: datetime | None = None,
    ) -> int:
        ongoing_db = serialize_is_ongoing_db(is_ongoing)
        valid_version = _validate_positive_version(expected_version)
        fact_id_str = serialize_uuid(fact_id)
        updated_iso = serialize_datetime(_effective_updated_at(updated_at))

        self._begin_write()
        try:
            cursor = self._conn.execute(
                """
                UPDATE facts
                SET is_ongoing = ?, version = version + 1, updated_at = ?
                WHERE id = ? AND version = ?
                """,
                (ongoing_db, updated_iso, fact_id_str, valid_version),
            )
        except sqlite3.IntegrityError as exc:
            self._mark_failed()
            raise _translate_sqlite_integrity_error(exc, entity="ExtractedFact") from exc
        except Exception:
            self._mark_failed()
            raise

        self._verify_cas_rowcount(
            cursor.rowcount, fact_id=fact_id, expected_version=valid_version
        )
        return valid_version + 1

    def _verify_cas_rowcount(
        self,
        rowcount: int,
        *,
        fact_id: UUID,
        expected_version: int,
    ) -> None:
        if rowcount == 1:
            return
        self._mark_failed()
        actual_version = self.get_version(fact_id)
        if actual_version is None:
            raise RecordNotFoundError(f"ExtractedFact {fact_id} does not exist.")
        raise OptimisticLockError(
            f"Stale version for ExtractedFact {fact_id}: expected {expected_version}, "
            f"found {actual_version}."
        )


def _insert_resolution_decision_and_finalize(
    conn: sqlite3.Connection,
    *,
    conflict_id: UUID,
    decision: ResolutionDecision,
    target_status: ConflictStatus,
) -> None:
    """Attach a ResolutionDecision row and finalize its parent OPEN conflict status."""
    dec_row = resolution_decision_to_row(
        decision,
        conflict_id=conflict_id,
        target_status=target_status,
    )
    conn.execute(
        """
        INSERT INTO resolution_decisions (
            conflict_id, target_status, action, decided_by,
            winning_fact_id, affected_fact_ids_json, rationale, decided_at
        )
        VALUES (
            :conflict_id, :target_status, :action, :decided_by,
            :winning_fact_id, :affected_fact_ids_json, :rationale, :decided_at
        )
        """,
        dec_row,
    )
    conn.execute(
        "UPDATE conflicts SET status = ? WHERE id = ?",
        (serialize_enum(target_status, ConflictStatus), serialize_uuid(conflict_id)),
    )


def _hydrate_joined_conflict(row: sqlite3.Row) -> ConflictRecord:
    raw = dict(row)
    decision_row: dict[str, Any] | None = None
    if raw["dec_conflict_id"] is not None:
        decision_row = {
            "conflict_id": raw["dec_conflict_id"],
            "target_status": raw["dec_target_status"],
            "action": raw["dec_action"],
            "decided_by": raw["dec_decided_by"],
            "winning_fact_id": raw["dec_winning_fact_id"],
            "affected_fact_ids_json": raw["dec_affected_fact_ids_json"],
            "rationale": raw["dec_rationale"],
            "decided_at": raw["dec_decided_at"],
        }

    conflict_row = {
        key: val for key, val in raw.items() if not key.startswith("dec_")
    }
    return row_to_conflict_record(conflict_row, decision_row=decision_row)


_CONFLICT_JOIN_SELECT = """
SELECT
    c.*,
    d.conflict_id AS dec_conflict_id,
    d.target_status AS dec_target_status,
    d.action AS dec_action,
    d.decided_by AS dec_decided_by,
    d.winning_fact_id AS dec_winning_fact_id,
    d.affected_fact_ids_json AS dec_affected_fact_ids_json,
    d.rationale AS dec_rationale,
    d.decided_at AS dec_decided_at
FROM conflicts c
LEFT JOIN resolution_decisions d ON d.conflict_id = c.id
"""


class SQLiteConflictRepository:
    """SQLite implementation of ConflictRepository honoring open-first immutability triggers."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        begin_write: Callable[[], None],
        mark_failed: Callable[[], None],
    ) -> None:
        self._conn = conn
        self._begin_write = begin_write
        self._mark_failed = mark_failed

    def add(self, conflict: ConflictRecord) -> None:
        if not isinstance(conflict, ConflictRecord):
            raise TypeError("conflict must be a ConflictRecord instance.")

        row = conflict_record_to_row(conflict)
        open_row = {**row, "status": ConflictStatus.OPEN.value}

        self._begin_write()
        try:
            self._conn.execute(
                """
                INSERT INTO conflicts (
                    id, conflict_type, status, subject, predicate,
                    existing_memory_id, existing_fact_id,
                    incoming_memory_id, incoming_fact_id,
                    existing_fact_snapshot_json, incoming_fact_snapshot_json,
                    temporal_comparison_json, detected_at
                )
                VALUES (
                    :id, :conflict_type, :status, :subject, :predicate,
                    :existing_memory_id, :existing_fact_id,
                    :incoming_memory_id, :incoming_fact_id,
                    :existing_fact_snapshot_json, :incoming_fact_snapshot_json,
                    :temporal_comparison_json, :detected_at
                )
                """,
                open_row,
            )
            if conflict.status is not ConflictStatus.OPEN:
                assert conflict.decision is not None
                _insert_resolution_decision_and_finalize(
                    self._conn,
                    conflict_id=conflict.id,
                    decision=conflict.decision,
                    target_status=conflict.status,
                )
        except sqlite3.IntegrityError as exc:
            self._mark_failed()
            raise _translate_sqlite_integrity_error(exc, entity="ConflictRecord") from exc
        except Exception:
            self._mark_failed()
            raise

    def get_by_id(self, conflict_id: UUID) -> ConflictRecord | None:
        row = self._conn.execute(
            f"{_CONFLICT_JOIN_SELECT} WHERE c.id = ?",
            (serialize_uuid(conflict_id),),
        ).fetchone()
        return None if row is None else _hydrate_joined_conflict(row)

    def list_by_fact(self, fact_id: UUID) -> list[ConflictRecord]:
        fid = serialize_uuid(fact_id)
        rows = self._conn.execute(
            f"""
            {_CONFLICT_JOIN_SELECT}
            WHERE c.existing_fact_id = ? OR c.incoming_fact_id = ?
            ORDER BY c.detected_at ASC, c.id ASC
            """,
            (fid, fid),
        ).fetchall()
        return [_hydrate_joined_conflict(row) for row in rows]

    def list_by_memories(self, memory_ids: Iterable[UUID]) -> list[ConflictRecord]:
        if isinstance(memory_ids, (str, bytes)):
            raise TypeError("memory_ids must be an iterable of UUID, not str or bytes.")
        serialized_ids = tuple(dict.fromkeys(serialize_uuid(mid) for mid in memory_ids))
        if not serialized_ids:
            return []

        placeholders = ",".join("?" for _ in serialized_ids)
        rows = self._conn.execute(
            f"""
            {_CONFLICT_JOIN_SELECT}
            WHERE c.existing_memory_id IN ({placeholders})
               OR c.incoming_memory_id IN ({placeholders})
            ORDER BY c.detected_at ASC, c.id ASC
            """,
            (*serialized_ids, *serialized_ids),
        ).fetchall()
        return [_hydrate_joined_conflict(row) for row in rows]

    def list_by_status(self, status: ConflictStatus) -> list[ConflictRecord]:
        rows = self._conn.execute(
            f"""
            {_CONFLICT_JOIN_SELECT}
            WHERE c.status = ?
            ORDER BY c.detected_at ASC, c.id ASC
            """,
            (serialize_enum(status, ConflictStatus),),
        ).fetchall()
        return [_hydrate_joined_conflict(row) for row in rows]


class SQLiteResolutionDecisionRepository:
    """SQLite implementation of ResolutionDecisionRepository."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        begin_write: Callable[[], None],
        mark_failed: Callable[[], None],
    ) -> None:
        self._conn = conn
        self._begin_write = begin_write
        self._mark_failed = mark_failed

    def add(
        self,
        conflict_id: UUID,
        decision: ResolutionDecision,
        *,
        target_status: ConflictStatus,
    ) -> None:
        if not isinstance(decision, ResolutionDecision):
            raise TypeError("decision must be a ResolutionDecision instance.")

        conflict_id_str = serialize_uuid(conflict_id)
        existing_row = self._conn.execute(
            "SELECT status FROM conflicts WHERE id = ?",
            (conflict_id_str,),
        ).fetchone()
        if existing_row is None:
            raise RecordNotFoundError(f"ConflictRecord {conflict_id} does not exist.")
        if str(existing_row["status"]) != ConflictStatus.OPEN.value:
            raise ImmutableRecordError(
                f"ConflictRecord {conflict_id} is already in terminal status "
                f"{existing_row['status']!r}; resolution decisions are immutable."
            )

        self._begin_write()
        try:
            _insert_resolution_decision_and_finalize(
                self._conn,
                conflict_id=conflict_id,
                decision=decision,
                target_status=target_status,
            )
        except sqlite3.IntegrityError as exc:
            self._mark_failed()
            raise _translate_sqlite_integrity_error(
                exc, entity="ResolutionDecision"
            ) from exc
        except Exception:
            self._mark_failed()
            raise

    def get_by_conflict_id(self, conflict_id: UUID) -> ResolutionDecision | None:
        row = self._conn.execute(
            "SELECT * FROM resolution_decisions WHERE conflict_id = ?",
            (serialize_uuid(conflict_id),),
        ).fetchone()
        return None if row is None else row_to_resolution_decision(dict(row))


class SQLiteFactStatusHistoryRepository:
    """Append-only SQLite repository for FactStatusEvent records."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        begin_write: Callable[[], None],
        mark_failed: Callable[[], None],
    ) -> None:
        self._conn = conn
        self._begin_write = begin_write
        self._mark_failed = mark_failed

    def append(self, event: FactStatusEvent) -> int:
        if not isinstance(event, FactStatusEvent):
            raise TypeError("event must be a FactStatusEvent instance.")

        params = {
            "fact_id": serialize_uuid(event.fact_id),
            "memory_id": serialize_uuid(event.memory_id),
            "from_status": (
                None
                if event.from_status is None
                else serialize_enum(event.from_status, FactStatus)
            ),
            "to_status": serialize_enum(event.to_status, FactStatus),
            "from_is_ongoing": serialize_is_ongoing_db(event.from_is_ongoing),
            "to_is_ongoing": serialize_is_ongoing_db(event.to_is_ongoing),
            "conflict_id": (
                None if event.conflict_id is None else serialize_uuid(event.conflict_id)
            ),
            "actor": serialize_enum(event.actor, FactStatusActor),
            "rationale": event.rationale,
            "changed_at": serialize_datetime(event.changed_at),
        }

        self._begin_write()
        try:
            cursor = self._conn.execute(
                """
                INSERT INTO fact_status_history (
                    fact_id, memory_id, from_status, to_status,
                    from_is_ongoing, to_is_ongoing, conflict_id,
                    actor, rationale, changed_at
                )
                VALUES (
                    :fact_id, :memory_id, :from_status, :to_status,
                    :from_is_ongoing, :to_is_ongoing, :conflict_id,
                    :actor, :rationale, :changed_at
                )
                """,
                params,
            )
            assert cursor.lastrowid is not None
            return int(cursor.lastrowid)
        except sqlite3.IntegrityError as exc:
            self._mark_failed()
            raise _translate_sqlite_integrity_error(exc, entity="FactStatusEvent") from exc
        except Exception:
            self._mark_failed()
            raise

    def list_by_fact(self, fact_id: UUID) -> list[FactStatusEvent]:
        rows = self._conn.execute(
            "SELECT * FROM fact_status_history WHERE fact_id = ? ORDER BY id ASC",
            (serialize_uuid(fact_id),),
        ).fetchall()
        return [_row_to_status_event(dict(row)) for row in rows]


def _row_to_status_event(row: Mapping[str, Any]) -> FactStatusEvent:
    try:
        return FactStatusEvent.model_validate(
            {
                "id": row["id"],
                "fact_id": deserialize_uuid(row["fact_id"]),
                "memory_id": deserialize_uuid(row["memory_id"]),
                "from_status": (
                    None
                    if row["from_status"] is None
                    else deserialize_enum(row["from_status"], FactStatus)
                ),
                "to_status": deserialize_enum(row["to_status"], FactStatus),
                "from_is_ongoing": deserialize_is_ongoing_db(row["from_is_ongoing"]),
                "to_is_ongoing": deserialize_is_ongoing_db(row["to_is_ongoing"]),
                "conflict_id": (
                    None
                    if row["conflict_id"] is None
                    else deserialize_uuid(row["conflict_id"])
                ),
                "actor": deserialize_enum(row["actor"], FactStatusActor),
                "rationale": row["rationale"],
                "changed_at": deserialize_datetime(row["changed_at"]),
            }
        )
    except ValidationError as exc:
        raise SerializationError(f"Invalid fact_status_history row data: {exc}") from exc
