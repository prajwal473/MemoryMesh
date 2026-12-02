"""Unit of Work lifecycle, transaction isolation, and rollback tests for Stage 5.3."""

import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from app.core import StorageConfig
from app.models import ExtractedFact, ExtractionStatus, MemoryRecord
from app.storage import (
    DuplicateMemoryError,
    SQLiteDatabase,
    SQLiteUnitOfWork,
    TransactionError,
)


def _sample_memory(text: str = "I work at Google.") -> MemoryRecord:
    return MemoryRecord(
        original_text=text,
        extracted_facts=[ExtractedFact(subject="user", predicate="employer", value="Google")],
        extraction_status=ExtractionStatus.COMPLETED,
    )


def test_unit_of_work_shared_connection_reads_without_write_tx_and_cleanup(
    tmp_path: Path,
) -> None:
    """Repositories share one connection, reads avoid BEGIN IMMEDIATE, and exit closes connection."""
    db = SQLiteDatabase(StorageConfig(database_path=tmp_path / "uow.db"))
    db.initialize()
    mem = _sample_memory()

    # Pure read-only UoW must not enter a write transaction
    with db.unit_of_work() as uow:
        conn = uow.connection
        assert uow.memories._conn is conn
        assert uow.facts._conn is conn
        assert uow.conflicts._conn is conn
        assert uow.decisions._conn is conn
        assert uow.status_history._conn is conn

        assert uow.memories.list_memories() == []
        assert uow.in_write_transaction is False
        assert conn.in_transaction is False
        uow.commit()

    # Connection is closed after exiting context
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1;")
    with pytest.raises(TransactionError, match="not open"):
        _ = uow.connection

    # Re-entering or nesting the same UoW instance is disallowed
    reused = db.unit_of_work()
    with reused:
        assert reused.memories.exists(mem.id) is False
    with pytest.raises(TransactionError, match="re-entered"):
        with reused:
            pass


def test_unit_of_work_commit_explicit_rollback_and_exception_rollback(tmp_path: Path) -> None:
    """Explicit commit persists; uncaught exceptions, forgotten commits, and rollbacks write nothing."""
    db = SQLiteDatabase(StorageConfig(database_path=tmp_path / "uow_tx.db"))
    db.initialize()

    # 1. Explicit commit persists cleanly
    m_saved = _sample_memory("Saved fact")
    with db.unit_of_work() as uow:
        uow.memories.add(m_saved)
        assert uow.in_write_transaction is True
        assert uow.connection.in_transaction is True
        uow.commit()
        assert uow.in_write_transaction is False

    # 2. Exception escaping context triggers automatic rollback + connection close
    m_uncommitted = _sample_memory("Uncommitted on error")
    failed_uow: SQLiteUnitOfWork | None = None
    with pytest.raises(RuntimeError, match="simulated crash"):
        with db.unit_of_work() as uow:
            failed_uow = uow
            uow.memories.add(m_uncommitted)
            raise RuntimeError("simulated crash")

    assert failed_uow is not None
    with pytest.raises(TransactionError, match="not open"):
        _ = failed_uow.connection

    # 3. Explicit rollback discards writes
    m_rolled_back = _sample_memory("Explicitly rolled back")
    with db.unit_of_work() as uow:
        uow.memories.add(m_rolled_back)
        uow.rollback()
        assert uow.in_write_transaction is False

    # 4. Exiting without calling commit() discards writes (no accidental implicit commit)
    m_forgot_commit = _sample_memory("Forgot commit")
    with db.unit_of_work() as uow:
        uow.memories.add(m_forgot_commit)

    # 5. Catching a repository failure inside UoW prevents accidental commit until explicit rollback()
    m_prior = _sample_memory("Valid before failure")
    with db.unit_of_work() as uow:
        uow.memories.add(m_prior)
        with pytest.raises(DuplicateMemoryError):
            uow.memories.add(m_saved)
        with pytest.raises(TransactionError, match="after an error"):
            uow.commit()

    with db.unit_of_work() as uow:
        all_memories = uow.memories.list_memories()
        assert [m.id for m in all_memories] == [m_saved.id]


def test_independent_unit_of_work_instances_isolate_transaction_state(tmp_path: Path) -> None:
    """Two concurrent UoW instances have separate connections and uncommitted changes stay isolated."""
    db = SQLiteDatabase(StorageConfig(database_path=tmp_path / "uow_isolation.db"))
    db.initialize()
    m1 = _sample_memory("In writer UoW")

    with db.unit_of_work() as writer, db.unit_of_work() as reader:
        assert writer.connection is not reader.connection
        writer.memories.add(m1)
        # Under WAL isolation, uncommitted writes in writer are invisible to reader
        assert reader.memories.get_by_id(m1.id) is None
        writer.commit()
        assert reader.memories.get_by_id(m1.id) == m1


def test_storage_layer_imports_do_not_load_gemini_or_dotenv() -> None:
    """Importing repositories and UoW never initializes Gemini or dotenv."""
    backend_dir = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.pop("GEMINI_API_KEY", None)
    env["PYTHONPATH"] = str(backend_dir)

    script = "\n".join(
        [
            "import sys",
            "from app.core import StorageConfig",
            "from app.storage import SQLiteDatabase, SQLiteUnitOfWork, MemoryRepository",
            "assert 'app.memory.extraction' not in sys.modules",
            "assert 'google.genai' not in sys.modules",
            "assert 'dotenv' not in sys.modules",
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
