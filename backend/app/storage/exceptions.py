"""Explicit exceptions for Stage 5 persistence and SQLite migration operations."""


class StorageError(Exception):
    """Base exception for MemoryMesh storage and persistence failures."""


class DuplicateMemoryError(StorageError):
    """Raised when attempting to insert a MemoryRecord with an existing ID or key."""


class RecordNotFoundError(StorageError):
    """Raised when an expected persisted MemoryRecord, fact, or conflict is missing."""


class ImmutableRecordError(StorageError):
    """Raised when attempting to overwrite or delete immutable historical records."""


class OptimisticLockError(StorageError):
    """Raised when concurrent state changes invalidate an expected fact version."""


class RepositoryIntegrityError(StorageError):
    """Raised when relational foreign-key or check constraints are violated."""


class TransactionError(StorageError):
    """Raised on invalid UnitOfWork lifecycle, commit, or rollback state."""


class SchemaMigrationError(StorageError):
    """Raised when schema parsing, validation, or SQLite migration execution fails."""
