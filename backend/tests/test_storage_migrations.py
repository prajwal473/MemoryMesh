"""Tests for Stage 5.1 core SQLite infrastructure and atomic migrations."""

from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from uuid import uuid4

import pytest

from app.core import DEFAULT_DB_PATH, StorageConfig, get_default_storage_config
from app.storage import (
    DEFAULT_MIGRATIONS_DIR,
    DuplicateMemoryError,
    ImmutableRecordError,
    OptimisticLockError,
    RecordNotFoundError,
    SchemaMigrationError,
    StorageError,
    apply_migrations,
    initialize_database,
    open_sqlite_connection,
    split_sql_statements,
    sqlite_connection,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _seed_two_memories_and_facts(conn: sqlite3.Connection) -> tuple[str, str, str, str]:
    """Insert two MemoryRecords with one ExtractedFact each and return their UUID strings."""
    m1, m2 = str(uuid4()), str(uuid4())
    f1, f2 = str(uuid4()), str(uuid4())
    now = _now_iso()

    conn.execute("BEGIN IMMEDIATE")
    conn.execute(
        """
        INSERT INTO memories (id, original_text, created_at, source, extraction_status)
        VALUES (?, ?, ?, 'user_input', 'completed')
        """,
        (m1, "I lived in Austin.", now),
    )
    conn.execute(
        """
        INSERT INTO memories (id, original_text, created_at, source, extraction_status)
        VALUES (?, ?, ?, 'user_input', 'completed')
        """,
        (m2, "I live in Seattle.", now),
    )
    conn.execute(
        """
        INSERT INTO facts (
            id, memory_id, fact_index, subject, subject_norm, predicate, predicate_norm,
            value, confidence, status, intent, is_ongoing, evidence, version, updated_at
        )
        VALUES (?, ?, 0, 'user', 'user', 'location', 'location', 'Austin', 0.9, 'active', 'assert', 0, NULL, 1, ?)
        """,
        (f1, m1, now),
    )
    conn.execute(
        """
        INSERT INTO facts (
            id, memory_id, fact_index, subject, subject_norm, predicate, predicate_norm,
            value, confidence, status, intent, is_ongoing, evidence, version, updated_at
        )
        VALUES (?, ?, 0, 'user', 'user', 'location', 'location', 'Seattle', 0.95, 'active', 'assert', 1, 'Live in Seattle', 1, ?)
        """,
        (f2, m2, now),
    )
    conn.execute("COMMIT")
    return m1, f1, m2, f2


def test_storage_config_defaults_and_fresh_db_initialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default config points to repo data dir; initialize_database creates parents and applies pragmas."""
    assert DEFAULT_DB_PATH.name == "memorymesh.db"
    assert DEFAULT_DB_PATH.parent.name == "data"
    assert issubclass(SchemaMigrationError, StorageError)
    assert all(
        issubclass(exc_cls, StorageError)
        for exc_cls in (
            DuplicateMemoryError,
            RecordNotFoundError,
            ImmutableRecordError,
            OptimisticLockError,
            SchemaMigrationError,
        )
    )

    nested_db = tmp_path / "nested" / "subdir" / "test_memorymesh.db"
    monkeypatch.setenv("MEMORYMESH_DB_PATH", str(nested_db))
    env_config = get_default_storage_config()
    assert env_config.database_path == nested_db

    applied = initialize_database(env_config)
    assert applied == ("001_initial_schema.sql",)
    assert nested_db.exists()

    with sqlite_connection(env_config) as conn:
        assert conn.isolation_level is None
        fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        journal_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        synchronous = conn.execute("PRAGMA synchronous;").fetchone()[0]
        busy_timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        assert fk_enabled == 1
        assert journal_mode == "wal"
        assert synchronous == 1  # NORMAL
        assert busy_timeout == 5000


def test_schema_tables_indexes_foreign_keys_and_triggers_created(tmp_path: Path) -> None:
    """Complete migration creates all expected tables, indexes, triggers, and version record."""
    db_path = tmp_path / "schema_check.db"
    config = StorageConfig(database_path=db_path)
    initialize_database(config)

    with sqlite_connection(config) as conn:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert {
            "schema_migrations",
            "memories",
            "facts",
            "conflicts",
            "resolution_decisions",
            "fact_status_history",
        }.issubset(tables)

        indexes = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            ).fetchall()
        }
        assert {
            "idx_memories_created_at",
            "idx_memories_extraction_status",
            "idx_facts_memory_id",
            "idx_facts_subject_norm_status",
            "idx_facts_predicate_norm",
            "idx_facts_status",
            "idx_conflicts_status",
            "idx_conflicts_existing_fact_id",
            "idx_conflicts_incoming_fact_id",
            "idx_conflicts_pair_type",
            "idx_fact_status_history_fact_id",
        }.issubset(indexes)

        triggers = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'trigger'"
            ).fetchall()
        }
        assert {
            "trg_conflicts_insert_open_only",
            "trg_conflicts_immutable_fields_and_terminal_lock",
            "trg_conflicts_no_delete",
            "trg_decisions_validate_insert",
            "trg_decisions_no_update",
            "trg_decisions_no_delete",
            "trg_memories_immutable_provenance",
            "trg_memories_no_delete",
            "trg_facts_immutable_content",
            "trg_facts_no_delete",
            "trg_fact_status_history_no_update",
            "trg_fact_status_history_no_delete",
        } == triggers

        migration_rows = conn.execute(
            "SELECT version, name, applied_at FROM schema_migrations"
        ).fetchall()
        assert len(migration_rows) == 1
        assert migration_rows[0]["version"] == 1
        assert migration_rows[0]["name"] == "001_initial_schema.sql"


def test_composite_foreign_keys_reject_cross_memory_fact_references(tmp_path: Path) -> None:
    """Composite FKs enforce that fact_id belongs to the paired memory_id in conflicts and history."""
    config = StorageConfig(database_path=tmp_path / "composite_fk.db")
    initialize_database(config)

    with sqlite_connection(config) as conn:
        m1, f1, m2, f2 = _seed_two_memories_and_facts(conn)
        now = _now_iso()

        # Swapped (existing_memory_id=m1, existing_fact_id=f2) must fail composite FK
        conn.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO conflicts (
                    id, conflict_type, status, subject, predicate,
                    existing_memory_id, existing_fact_id,
                    incoming_memory_id, incoming_fact_id,
                    existing_fact_snapshot_json, incoming_fact_snapshot_json,
                    temporal_comparison_json, detected_at
                )
                VALUES (?, 'update', 'open', 'user', 'location', ?, ?, ?, ?, '{}', '{}', '{}', ?)
                """,
                (str(uuid4()), m1, f2, m2, f2, now),
            )
        conn.execute("ROLLBACK")

        # Swapped incoming pair (incoming_memory_id=m2, incoming_fact_id=f1) must fail composite FK
        conn.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO conflicts (
                    id, conflict_type, status, subject, predicate,
                    existing_memory_id, existing_fact_id,
                    incoming_memory_id, incoming_fact_id,
                    existing_fact_snapshot_json, incoming_fact_snapshot_json,
                    temporal_comparison_json, detected_at
                )
                VALUES (?, 'update', 'open', 'user', 'location', ?, ?, ?, ?, '{}', '{}', '{}', ?)
                """,
                (str(uuid4()), m1, f1, m2, f1, now),
            )
        conn.execute("ROLLBACK")

        # Cross-memory mismatch in fact_status_history must fail composite FK
        conn.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO fact_status_history (
                    fact_id, memory_id, from_status, to_status, actor, changed_at
                )
                VALUES (?, ?, NULL, 'active', 'extraction', ?)
                """,
                (f1, m2, now),
            )
        conn.execute("ROLLBACK")


def test_deferred_decision_status_constraint_and_conflict_immutability(tmp_path: Path) -> None:
    """Deferred FK guarantees terminal/decision parity; conflicts and decisions lock cleanly."""
    config = StorageConfig(database_path=tmp_path / "conflict_immutability.db")
    initialize_database(config)

    with sqlite_connection(config) as conn:
        m1, f1, m2, f2 = _seed_two_memories_and_facts(conn)
        now = _now_iso()
        c_bad = str(uuid4())

        # Cannot insert conflict directly in terminal state without starting OPEN
        conn.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.IntegrityError, match="open status"):
            conn.execute(
                """
                INSERT INTO conflicts (
                    id, conflict_type, status, subject, predicate,
                    existing_memory_id, existing_fact_id,
                    incoming_memory_id, incoming_fact_id,
                    existing_fact_snapshot_json, incoming_fact_snapshot_json,
                    temporal_comparison_json, detected_at
                )
                VALUES (?, 'update', 'auto_resolved', 'user', 'location', ?, ?, ?, ?, '{}', '{}', '{}', ?)
                """,
                (c_bad, m1, f1, m2, f2, now),
            )
        conn.execute("ROLLBACK")

        # Cannot transition OPEN -> auto_resolved without a matching resolution_decisions row
        c_no_dec = str(uuid4())
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            INSERT INTO conflicts (
                id, conflict_type, status, subject, predicate,
                existing_memory_id, existing_fact_id,
                incoming_memory_id, incoming_fact_id,
                existing_fact_snapshot_json, incoming_fact_snapshot_json,
                temporal_comparison_json, detected_at
            )
            VALUES (?, 'update', 'open', 'user', 'location', ?, ?, ?, ?, '{}', '{}', '{}', ?)
            """,
            (c_no_dec, m1, f1, m2, f2, now),
        )
        with pytest.raises(sqlite3.IntegrityError, match="resolution_decisions"):
            conn.execute(
                "UPDATE conflicts SET status = 'auto_resolved' WHERE id = ?",
                (c_no_dec,),
            )
        conn.execute("ROLLBACK")

        # Attaching decision without updating conflicts.status must fail at COMMIT (deferred FK)
        c_orphan = str(uuid4())
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            INSERT INTO conflicts (
                id, conflict_type, status, subject, predicate,
                existing_memory_id, existing_fact_id,
                incoming_memory_id, incoming_fact_id,
                existing_fact_snapshot_json, incoming_fact_snapshot_json,
                temporal_comparison_json, detected_at
            )
            VALUES (?, 'update', 'open', 'user', 'location', ?, ?, ?, ?, '{}', '{}', '{}', ?)
            """,
            (c_orphan, m1, f1, m2, f2, now),
        )
        conn.execute(
            """
            INSERT INTO resolution_decisions (
                conflict_id, target_status, action, decided_by,
                winning_fact_id, affected_fact_ids_json, rationale, decided_at
            )
            VALUES (?, 'auto_resolved', 'supersede_existing', 'system', ?, '[]', 'Superseded.', ?)
            """,
            (c_orphan, f2, now),
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("COMMIT")
        conn.execute("ROLLBACK")

        # Valid atomic OPEN -> decision -> terminal commit succeeds
        c_id = str(uuid4())
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            INSERT INTO conflicts (
                id, conflict_type, status, subject, predicate,
                existing_memory_id, existing_fact_id,
                incoming_memory_id, incoming_fact_id,
                existing_fact_snapshot_json, incoming_fact_snapshot_json,
                temporal_comparison_json, detected_at
            )
            VALUES (?, 'update', 'open', 'user', 'location', ?, ?, ?, ?, '{}', '{}', '{}', ?)
            """,
            (c_id, m1, f1, m2, f2, now),
        )
        # Reject invalid winning_fact_id referencing neither fact in this conflict
        _, _, m3, f3 = _seed_two_memories_and_facts_extra(conn)
        with pytest.raises(sqlite3.IntegrityError, match="winning_fact_id"):
            conn.execute(
                """
                INSERT INTO resolution_decisions (
                    conflict_id, target_status, action, decided_by,
                    winning_fact_id, affected_fact_ids_json, rationale, decided_at
                )
                VALUES (?, 'auto_resolved', 'supersede_existing', 'system', ?, '[]', 'Invalid winner.', ?)
                """,
                (c_id, f3, now),
            )

        conn.execute(
            """
            INSERT INTO resolution_decisions (
                conflict_id, target_status, action, decided_by,
                winning_fact_id, affected_fact_ids_json, rationale, decided_at
            )
            VALUES (?, 'auto_resolved', 'supersede_existing', 'system', ?, ?, 'Superseded.', ?)
            """,
            (c_id, f2, f'["{f1}"]', now),
        )
        # Immutable conflict snapshot cannot be mutated during transition
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute(
                "UPDATE conflicts SET status = 'auto_resolved', subject = 'alice' WHERE id = ?",
                (c_id,),
            )
        conn.execute(
            "UPDATE conflicts SET status = 'auto_resolved' WHERE id = ?",
            (c_id,),
        )
        conn.execute("COMMIT")

        # Terminal conflicts cannot be modified, reopened, or deleted
        for sql, params in (
            ("UPDATE conflicts SET status = 'open' WHERE id = ?", (c_id,)),
            ("UPDATE conflicts SET status = 'manually_resolved' WHERE id = ?", (c_id,)),
            ("DELETE FROM conflicts WHERE id = ?", (c_id,)),
        ):
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(sql, params)

        # Decisions are strictly append-only (cannot overwrite or delete)
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute(
                "UPDATE resolution_decisions SET rationale = 'Changed' WHERE conflict_id = ?",
                (c_id,),
            )
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute(
                "DELETE FROM resolution_decisions WHERE conflict_id = ?",
                (c_id,),
            )
        # Check FK to m3 unused warning avoided
        assert m3 != m1


def _seed_two_memories_and_facts_extra(conn: sqlite3.Connection) -> tuple[str, str, str, str]:
    m3 = str(uuid4())
    f3 = str(uuid4())
    now = _now_iso()
    conn.execute(
        """
        INSERT INTO memories (id, original_text, created_at, source, extraction_status)
        VALUES (?, 'Unrelated memory.', ?, 'user_input', 'completed')
        """,
        (m3, now),
    )
    conn.execute(
        """
        INSERT INTO facts (
            id, memory_id, fact_index, subject, subject_norm, predicate, predicate_norm,
            value, confidence, status, intent, is_ongoing, evidence, version, updated_at
        )
        VALUES (?, ?, 0, 'user', 'user', 'employer', 'employer', 'Acme', 0.9, 'active', 'assert', 1, NULL, 1, ?)
        """,
        (f3, m3, now),
    )
    return m3, f3, m3, f3


def test_fact_memory_immutability_and_append_only_history(tmp_path: Path) -> None:
    """Facts permit lifecycle transitions + version increment; normalized/content fields stay locked."""
    config = StorageConfig(database_path=tmp_path / "fact_immutability.db")
    initialize_database(config)

    with sqlite_connection(config) as conn:
        m1, f1, _, _ = _seed_two_memories_and_facts(conn)
        now = _now_iso()

        # Allowed lifecycle update: status, is_ongoing, version+1, updated_at
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            UPDATE facts
            SET status = 'superseded', is_ongoing = 0, version = version + 1, updated_at = ?
            WHERE id = ? AND version = 1
            """,
            (now, f1),
        )
        conn.execute("COMMIT")
        updated = conn.execute(
            "SELECT status, is_ongoing, version FROM facts WHERE id = ?", (f1,)
        ).fetchone()
        assert (updated["status"], updated["is_ongoing"], updated["version"]) == ("superseded", 0, 2)

        # Forbidden mutations (including subject_norm, predicate_norm, nullable evidence, missing version bump)
        forbidden_fact_updates = [
            ("UPDATE facts SET subject_norm = 'other', version = version + 1, updated_at = ? WHERE id = ?", (now, f1)),
            ("UPDATE facts SET predicate_norm = 'other', version = version + 1, updated_at = ? WHERE id = ?", (now, f1)),
            ("UPDATE facts SET subject = 'Alice', version = version + 1, updated_at = ? WHERE id = ?", (now, f1)),
            ("UPDATE facts SET predicate = 'role', version = version + 1, updated_at = ? WHERE id = ?", (now, f1)),
            ("UPDATE facts SET value = 'Boston', version = version + 1, updated_at = ? WHERE id = ?", (now, f1)),
            ("UPDATE facts SET evidence = 'Fabricated', version = version + 1, updated_at = ? WHERE id = ?", (now, f1)),
            ("UPDATE facts SET confidence = 0.1, version = version + 1, updated_at = ? WHERE id = ?", (now, f1)),
            ("UPDATE facts SET intent = 'retract', version = version + 1, updated_at = ? WHERE id = ?", (now, f1)),
            ("UPDATE facts SET status = 'expired', updated_at = ? WHERE id = ?", (now, f1)),
        ]
        for sql, params in forbidden_fact_updates:
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(sql, params)

        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM facts WHERE id = ?", (f1,))

        # Memories: extraction_status/metadata allowed; provenance and deletion blocked
        conn.execute(
            "UPDATE memories SET metadata_json = '{\"note\": 1}' WHERE id = ?",
            (m1,),
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE memories SET original_text = 'Rewritten' WHERE id = ?", (m1,))
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM memories WHERE id = ?", (m1,))

        # fact_status_history is strictly append-only
        conn.execute(
            """
            INSERT INTO fact_status_history (
                fact_id, memory_id, from_status, to_status, actor, rationale, changed_at
            )
            VALUES (?, ?, NULL, 'active', 'extraction', 'Extracted', ?)
            """,
            (f1, m1, now),
        )
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE fact_status_history SET to_status = 'expired' WHERE fact_id = ?", (f1,))
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM fact_status_history WHERE fact_id = ?", (f1,))


def test_atomic_migration_rollback_retry_and_idempotent_rerun(tmp_path: Path) -> None:
    """Failed mid-migration SQL rolls back completely without version row; retry & rerun work."""
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()

    # Migration 001 valid; Migration 002 fails halfway through after creating table_before_fail
    (migrations_dir / "001_init.sql").write_text(
        "-- initial; 'quote'\nCREATE TABLE base_items (id INTEGER PRIMARY KEY);\n",
        encoding="utf-8",
    )
    failing_sql = migrations_dir / "002_partial_fail.sql"
    failing_sql.write_text(
        "\n".join(
            [
                "CREATE TABLE transient_should_rollback (id INTEGER PRIMARY KEY);",
                "CREATE TRIGGER trg_bad BEFORE DELETE ON transient_should_rollback BEGIN SELECT 1; END;",
                "CREATE TABLE broken syntax here !!!;",
            ]
        ),
        encoding="utf-8",
    )

    config = StorageConfig(database_path=tmp_path / "rollback.db")
    with pytest.raises(SchemaMigrationError, match="002_partial_fail.sql"):
        initialize_database(config, migrations_dir=migrations_dir)

    with sqlite_connection(config) as conn:
        tables = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        assert "base_items" in tables
        assert "transient_should_rollback" not in tables

        versions = [
            (r["version"], r["name"])
            for r in conn.execute("SELECT version, name FROM schema_migrations ORDER BY version").fetchall()
        ]
        assert versions == [(1, "001_init.sql")]

    # Repair migration 002 and retry cleanly
    failing_sql.write_text(
        "\n".join(
            [
                "CREATE TABLE repaired_table (id INTEGER PRIMARY KEY);",
                "INSERT INTO repaired_table (id) VALUES (42);",
            ]
        ),
        encoding="utf-8",
    )
    applied_retry = initialize_database(config, migrations_dir=migrations_dir)
    assert applied_retry == ("002_partial_fail.sql",)

    # Idempotent rerun leaves existing rows intact and applies nothing
    applied_again = initialize_database(config, migrations_dir=migrations_dir)
    assert applied_again == ()

    with sqlite_connection(config) as conn:
        assert conn.execute("SELECT id FROM repaired_table").fetchall()[0]["id"] == 42
        versions_after = [
            r["version"]
            for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
        ]
        assert versions_after == [1, 2]


def test_migration_validation_splitter_edge_cases_and_connection_cleanup(tmp_path: Path) -> None:
    """Validate duplicate versions, incomplete SQL errors, FK enforcement, and connection closing."""
    # Trigger-aware and quoted-semicolon splitting
    statements = split_sql_statements(
        "\n".join(
            [
                "-- leading comment; 'apostrophe'",
                "",
                "CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT DEFAULT 'x; y');",
                "CREATE TRIGGER trg_items BEFORE DELETE ON items",
                "BEGIN",
                "    -- trigger internal comment;",
                "    SELECT RAISE(ABORT, 'locked; cannot delete');",
                "END;",
                "-- trailing EOF comment",
            ]
        )
    )
    assert len(statements) == 2
    assert statements[1].startswith("CREATE TRIGGER trg_items")
    assert statements[1].endswith("END;")

    with pytest.raises(SchemaMigrationError, match="Incomplete trailing"):
        split_sql_statements("CREATE TABLE incomplete (id INTEGER")

    # Duplicate numeric migration version detection
    dup_dir = tmp_path / "dup_migrations"
    dup_dir.mkdir()
    (dup_dir / "001_first.sql").write_text("CREATE TABLE a (id INT);", encoding="utf-8")
    (dup_dir / "01_second.sql").write_text("CREATE TABLE b (id INT);", encoding="utf-8")
    dup_conn = open_sqlite_connection(StorageConfig(database_path=":memory:"))
    try:
        with pytest.raises(SchemaMigrationError, match="Duplicate migration version 1"):
            apply_migrations(dup_conn, migrations_dir=dup_dir)
    finally:
        dup_conn.close()

    # Connection closes cleanly even when context exits via exception, and FK enforcement works on :memory:
    cfg = StorageConfig(database_path=":memory:")
    captured_conn: sqlite3.Connection | None = None
    with pytest.raises(RuntimeError, match="boom"):
        with sqlite_connection(cfg) as conn:
            captured_conn = conn
            apply_migrations(conn, migrations_dir=DEFAULT_MIGRATIONS_DIR)
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO facts (
                        id, memory_id, fact_index, subject, subject_norm, predicate, predicate_norm,
                        value, confidence, status, intent, version, updated_at
                    )
                    VALUES (?, ?, 0, 'u', 'u', 'p', 'p', 'v', 1.0, 'active', 'assert', 1, ?)
                    """,
                    (str(uuid4()), str(uuid4()), _now_iso()),
                )
            raise RuntimeError("boom")

    assert captured_conn is not None
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        captured_conn.execute("SELECT 1;")


def test_importing_core_and_storage_does_not_initialize_gemini_or_dotenv() -> None:
    """Importing app.core and app.storage stays isolated from Gemini SDK and dotenv."""
    backend_dir = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.pop("GEMINI_API_KEY", None)
    env["PYTHONPATH"] = str(backend_dir)

    script = "\n".join(
        [
            "import sys",
            "from app.core import StorageConfig",
            "from app.storage import initialize_database",
            "assert 'app.memory.extraction' not in sys.modules",
            "assert 'google.genai' not in sys.modules",
            "assert 'dotenv' not in sys.modules",
            "assert initialize_database(StorageConfig(database_path=':memory:')) == ('001_initial_schema.sql',)",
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
