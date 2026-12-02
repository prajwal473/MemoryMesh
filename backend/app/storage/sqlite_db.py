"""SQLite connection lifecycle management and atomic schema migration runner."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3

from app.core.config import StorageConfig, get_default_storage_config
from app.storage.exceptions import SchemaMigrationError

DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
_MIGRATION_FILE_RE = re.compile(r"^(\d+)_([A-Za-z0-9_]+)\.sql$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def split_sql_statements(sql_text: str) -> tuple[str, ...]:
    """Split SQL text into single statements safely using sqlite3.complete_statement.

    Handles blank lines, leading ``--`` line comments, string literals containing
    semicolons, and multi-line ``CREATE TRIGGER ... BEGIN ... END;`` blocks.
    """
    if not isinstance(sql_text, str):
        raise TypeError("sql_text must be a string.")

    statements: list[str] = []
    buffer: list[str] = []
    for line in sql_text.splitlines(keepends=True):
        stripped = line.strip()
        if not buffer and (not stripped or stripped.startswith("--")):
            continue
        buffer.append(line)
        candidate = "".join(buffer)
        if sqlite3.complete_statement(candidate):
            stmt = candidate.strip()
            if stmt:
                statements.append(stmt)
            buffer.clear()

    leftover = "".join(buffer).strip()
    if leftover:
        raise SchemaMigrationError(
            f"Incomplete trailing SQL statement in migration script: {leftover[:80]!r}"
        )
    return tuple(statements)


def _discover_migrations(migrations_dir: Path) -> tuple[tuple[int, str, Path], ...]:
    """Discover, validate, and numerically sort SQL migration files."""
    if not migrations_dir.exists() or not migrations_dir.is_dir():
        raise SchemaMigrationError(
            f"Migrations directory does not exist: {migrations_dir}"
        )

    discovered: dict[int, tuple[int, str, Path]] = {}
    for entry in sorted(migrations_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_file() or entry.suffix.lower() != ".sql":
            continue
        match = _MIGRATION_FILE_RE.match(entry.name)
        if match is None:
            raise SchemaMigrationError(
                f"Invalid migration filename {entry.name!r}; expected '<digits>_<name>.sql'."
            )
        version = int(match.group(1))
        if version <= 0:
            raise SchemaMigrationError(
                f"Migration version must be positive; got {version} in {entry.name!r}."
            )
        if version in discovered:
            existing_name = discovered[version][1]
            raise SchemaMigrationError(
                f"Duplicate migration version {version}: {existing_name!r} and {entry.name!r}."
            )
        discovered[version] = (version, entry.name, entry)

    if not discovered:
        raise SchemaMigrationError(f"No SQL migration files found in {migrations_dir}.")

    return tuple(discovered[ver] for ver in sorted(discovered))


def configure_sqlite_connection(
    conn: sqlite3.Connection,
    *,
    config: StorageConfig,
) -> sqlite3.Connection:
    """Apply required MemoryMesh SQLite pragmas and explicit transaction configuration."""
    conn.isolation_level = None
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute(f"PRAGMA busy_timeout = {config.busy_timeout_ms};")
    conn.execute(f"PRAGMA synchronous = {config.synchronous};")
    if not config.is_in_memory and config.wal_mode:
        conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def open_sqlite_connection(config: StorageConfig | None = None) -> sqlite3.Connection:
    """Open and configure a SQLite connection, creating parent directories if needed."""
    resolved_config = get_default_storage_config() if config is None else config
    target = resolved_config.resolve_database_target()
    if not resolved_config.is_in_memory:
        Path(target).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(target, isolation_level=None)
    try:
        return configure_sqlite_connection(conn, config=resolved_config)
    except Exception:
        conn.close()
        raise


@contextmanager
def sqlite_connection(
    config: StorageConfig | None = None,
) -> Iterator[sqlite3.Connection]:
    """Yield a configured SQLite connection and guarantee it is closed on exit."""
    conn = open_sqlite_connection(config)
    try:
        yield conn
    finally:
        conn.close()


def _ensure_migrations_table(conn: sqlite3.Connection) -> None:
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version     INTEGER PRIMARY KEY,
                name        TEXT NOT NULL,
                applied_at  TEXT NOT NULL
            )
            """
        )
        conn.execute("COMMIT")
    except Exception as exc:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise SchemaMigrationError(
            f"Failed to initialize schema_migrations table: {exc}"
        ) from exc


def apply_migrations(
    conn: sqlite3.Connection,
    *,
    migrations_dir: Path | None = None,
) -> tuple[str, ...]:
    """Apply pending SQL migrations atomically inside explicit BEGIN IMMEDIATE blocks."""
    target_dir = DEFAULT_MIGRATIONS_DIR if migrations_dir is None else migrations_dir
    migrations = _discover_migrations(target_dir)

    if conn.isolation_level is not None:
        conn.isolation_level = None

    _ensure_migrations_table(conn)

    applied_rows = conn.execute(
        "SELECT version, name FROM schema_migrations ORDER BY version"
    ).fetchall()
    applied_versions = {int(row["version"]): str(row["name"]) for row in applied_rows}

    newly_applied: list[str] = []
    for version, name, path in migrations:
        existing_name = applied_versions.get(version)
        if existing_name is not None:
            if existing_name != name:
                raise SchemaMigrationError(
                    f"Migration version {version} was recorded as {existing_name!r}, "
                    f"cannot substitute {name!r}."
                )
            continue

        statements = split_sql_statements(path.read_text(encoding="utf-8"))
        if not statements:
            raise SchemaMigrationError(f"Migration file {name!r} contains no SQL statements.")

        conn.execute("BEGIN IMMEDIATE")
        try:
            for statement in statements:
                conn.execute(statement)
            conn.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (version, name, _utc_now_iso()),
            )
            conn.execute("COMMIT")
        except Exception as exc:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise SchemaMigrationError(
                f"Failed to apply migration {name!r} (version {version}): {exc}"
            ) from exc

        newly_applied.append(name)

    return tuple(newly_applied)


def initialize_database(
    config: StorageConfig | None = None,
    *,
    migrations_dir: Path | None = None,
) -> tuple[str, ...]:
    """Open configured SQLite DB, apply pending migrations atomically, and close cleanly."""
    with sqlite_connection(config) as conn:
        return apply_migrations(conn, migrations_dir=migrations_dir)
