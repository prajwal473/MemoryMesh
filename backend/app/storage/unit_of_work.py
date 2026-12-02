"""Explicit SQLite Unit of Work and database wrapper."""

from pathlib import Path
import sqlite3
from typing import Any

from app.core.config import StorageConfig, get_default_storage_config
from app.storage.exceptions import RepositoryIntegrityError, TransactionError
from app.storage.sqlite_db import initialize_database, open_sqlite_connection
from app.storage.sqlite_repositories import (
    SQLiteConflictRepository,
    SQLiteFactRepository,
    SQLiteFactStatusHistoryRepository,
    SQLiteMemoryRepository,
    SQLiteResolutionDecisionRepository,
)


class SQLiteUnitOfWork:
    """Single-connection UnitOfWork coordinating explicit SQLite transactions."""

    def __init__(self, config: StorageConfig | None = None) -> None:
        self._config = get_default_storage_config() if config is None else config
        self._conn: sqlite3.Connection | None = None
        self._entered = False
        self._closed = False
        self._in_write_tx = False
        self._aborted = False

        self.memories: SQLiteMemoryRepository
        self.facts: SQLiteFactRepository
        self.conflicts: SQLiteConflictRepository
        self.decisions: SQLiteResolutionDecisionRepository
        self.status_history: SQLiteFactStatusHistoryRepository

    @property
    def connection(self) -> sqlite3.Connection:
        """Return the active connection for this UnitOfWork while open."""
        if self._conn is None or self._closed:
            raise TransactionError("SQLiteUnitOfWork connection is not open.")
        return self._conn

    @property
    def in_write_transaction(self) -> bool:
        """Return True if a BEGIN IMMEDIATE write transaction is currently active."""
        return self._in_write_tx

    def __enter__(self) -> "SQLiteUnitOfWork":
        if self._entered or self._closed:
            raise TransactionError(
                "SQLiteUnitOfWork instances cannot be re-entered or nested."
            )
        self._entered = True
        conn = open_sqlite_connection(self._config)
        self._conn = conn
        self.memories = SQLiteMemoryRepository(
            conn, begin_write=self._begin_write, mark_failed=self._mark_aborted
        )
        self.facts = SQLiteFactRepository(
            conn, begin_write=self._begin_write, mark_failed=self._mark_aborted
        )
        self.conflicts = SQLiteConflictRepository(
            conn, begin_write=self._begin_write, mark_failed=self._mark_aborted
        )
        self.decisions = SQLiteResolutionDecisionRepository(
            conn, begin_write=self._begin_write, mark_failed=self._mark_aborted
        )
        self.status_history = SQLiteFactStatusHistoryRepository(
            conn, begin_write=self._begin_write, mark_failed=self._mark_aborted
        )
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        conn = self._conn
        if conn is None:
            self._closed = True
            return

        try:
            if conn.in_transaction or self._in_write_tx:
                conn.execute("ROLLBACK")
        finally:
            self._in_write_tx = False
            self._aborted = False
            self._closed = True
            self._conn = None
            conn.close()

    def _begin_write(self) -> None:
        if self._closed or self._conn is None:
            raise TransactionError("Cannot write using a closed SQLiteUnitOfWork.")
        if self._aborted:
            raise TransactionError(
                "Cannot write after a failed operation; roll back this UnitOfWork first."
            )
        if not self._in_write_tx:
            self._conn.execute("BEGIN IMMEDIATE")
            self._in_write_tx = True

    def _mark_aborted(self) -> None:
        self._aborted = True

    def commit(self) -> None:
        """Commit the active write transaction."""
        if self._closed or self._conn is None:
            raise TransactionError("Cannot commit a closed SQLiteUnitOfWork.")
        if self._aborted:
            raise TransactionError(
                "Cannot commit UnitOfWork after an error; call rollback() first."
            )
        if not self._in_write_tx:
            return

        try:
            self._conn.execute("COMMIT")
            self._in_write_tx = False
        except sqlite3.IntegrityError as exc:
            self._aborted = True
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
                self._in_write_tx = False
            raise RepositoryIntegrityError(
                f"Transaction commit failed integrity verification: {exc}"
            ) from exc
        except Exception as exc:
            self._aborted = True
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
                self._in_write_tx = False
            raise TransactionError(f"Failed to commit SQLite transaction: {exc}") from exc

    def rollback(self) -> None:
        """Roll back any active write transaction and clear error state."""
        if self._closed or self._conn is None:
            raise TransactionError("Cannot roll back a closed SQLiteUnitOfWork.")
        if self._conn.in_transaction or self._in_write_tx:
            self._conn.execute("ROLLBACK")
        self._in_write_tx = False
        self._aborted = False


class SQLiteDatabase:
    """Thin database facade providing schema initialization and UnitOfWork factories."""

    def __init__(self, config: StorageConfig | None = None) -> None:
        self._config = get_default_storage_config() if config is None else config

    @property
    def config(self) -> StorageConfig:
        """Return the immutable StorageConfig bound to this database instance."""
        return self._config

    def initialize(self, *, migrations_dir: Path | None = None) -> tuple[str, ...]:
        """Apply pending migrations idempotently against the configured database."""
        return initialize_database(self._config, migrations_dir=migrations_dir)

    def unit_of_work(self) -> SQLiteUnitOfWork:
        """Create a fresh SQLiteUnitOfWork bound to this database configuration."""
        return SQLiteUnitOfWork(self._config)
