"""Repository interfaces and lifecycle history models for Stage 5 storage."""

from collections.abc import Iterable
from datetime import datetime
from enum import StrEnum
from typing import Any, Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.models.conflict import (
    ConflictRecord,
    ConflictStatus,
    ResolutionDecision,
)
from app.models.memory import (
    AwareDatetime,
    ExtractedFact,
    FactStatus,
    MemoryRecord,
)


class FactStatusActor(StrEnum):
    """Actor responsible for a fact lifecycle transition in status history."""

    EXTRACTION = "extraction"
    SYSTEM = "system"
    USER = "user"


class FactStatusEvent(BaseModel):
    """Immutable append-only lifecycle transition record for an ExtractedFact."""

    model_config = ConfigDict(frozen=True)

    id: int | None = None
    fact_id: UUID
    memory_id: UUID
    from_status: FactStatus | None = None
    to_status: FactStatus
    from_is_ongoing: bool | None = None
    to_is_ongoing: bool | None = None
    conflict_id: UUID | None = None
    actor: FactStatusActor
    rationale: str | None = None
    changed_at: AwareDatetime


class MemoryRepository(Protocol):
    """Persistence contract for MemoryRecords and their owned ExtractedFacts."""

    def add(
        self,
        memory: MemoryRecord,
        *,
        idempotency_key: str | None = None,
        updated_at: datetime | None = None,
    ) -> None:
        """Persist a MemoryRecord and all of its extracted facts atomically."""

    def get_by_id(self, memory_id: UUID) -> MemoryRecord | None:
        """Return a hydrated MemoryRecord with ordered facts, or None if missing."""

    def get_by_idempotency_key(self, idempotency_key: str) -> MemoryRecord | None:
        """Return a hydrated MemoryRecord matching idempotency_key, or None if missing."""

    def exists(self, memory_id: UUID) -> bool:
        """Return True if a MemoryRecord with the given UUID is stored."""

    def list_memories(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        descending: bool = False,
    ) -> list[MemoryRecord]:
        """List stored MemoryRecords in deterministic creation order."""

    def list_by_subjects(self, subjects: Iterable[str]) -> list[MemoryRecord]:
        """Return complete MemoryRecords containing facts for normalized subjects."""


class FactRepository(Protocol):
    """Persistence contract for ExtractedFacts with versioned optimistic locking."""

    def add_for_memory(
        self,
        memory_id: UUID,
        facts: Iterable[ExtractedFact],
        *,
        updated_at: datetime | None = None,
    ) -> None:
        """Persist ordered ExtractedFacts belonging to an existing MemoryRecord."""

    def get_by_id(self, fact_id: UUID) -> ExtractedFact | None:
        """Return a stored ExtractedFact by UUID, or None if missing."""

    def get_version(self, fact_id: UUID) -> int | None:
        """Return the current optimistic-lock integer version for a fact, or None."""

    def list_by_memory(self, memory_id: UUID) -> list[ExtractedFact]:
        """Return all ExtractedFacts owned by memory_id ordered by fact_index."""

    def list_by_subject(self, subject: str) -> list[ExtractedFact]:
        """Return all ExtractedFacts matching the normalized subject deterministically."""

    def update_status(
        self,
        fact_id: UUID,
        *,
        status: FactStatus,
        expected_version: int,
        is_ongoing: Any = ...,
        updated_at: datetime | None = None,
    ) -> int:
        """Update mutable status (and optional is_ongoing), returning new version."""

    def update_is_ongoing(
        self,
        fact_id: UUID,
        *,
        is_ongoing: bool | None,
        expected_version: int,
        updated_at: datetime | None = None,
    ) -> int:
        """Update only is_ongoing with version CAS, returning the incremented version."""


class ConflictRepository(Protocol):
    """Persistence contract for ConflictRecords and provenance snapshots."""

    def add(self, conflict: ConflictRecord) -> None:
        """Persist an OPEN or resolved ConflictRecord (with its decision) atomically."""

    def get_by_id(self, conflict_id: UUID) -> ConflictRecord | None:
        """Return a hydrated ConflictRecord (including decision if resolved), or None."""

    def list_by_fact(self, fact_id: UUID) -> list[ConflictRecord]:
        """Return all ConflictRecords referencing fact_id as existing or incoming."""

    def list_by_memories(self, memory_ids: Iterable[UUID]) -> list[ConflictRecord]:
        """Return all ConflictRecords referencing any of memory_ids."""

    def list_by_status(self, status: ConflictStatus) -> list[ConflictRecord]:
        """Return all ConflictRecords matching status in deterministic order."""


class ResolutionDecisionRepository(Protocol):
    """Persistence contract for immutable ResolutionDecision records."""

    def add(
        self,
        conflict_id: UUID,
        decision: ResolutionDecision,
        *,
        target_status: ConflictStatus,
    ) -> None:
        """Attach an immutable ResolutionDecision and finalize the conflict status."""

    def get_by_conflict_id(self, conflict_id: UUID) -> ResolutionDecision | None:
        """Return the ResolutionDecision recorded for conflict_id, or None."""


class FactStatusHistoryRepository(Protocol):
    """Append-only persistence contract for fact lifecycle transition events."""

    def append(self, event: FactStatusEvent) -> int:
        """Append a FactStatusEvent and return its sequential database ID."""

    def list_by_fact(self, fact_id: UUID) -> list[FactStatusEvent]:
        """Return all FactStatusEvents for fact_id in chronological insert order."""


class UnitOfWork(Protocol):
    """Transactional boundary sharing one connection across all repositories."""

    memories: MemoryRepository
    facts: FactRepository
    conflicts: ConflictRepository
    decisions: ResolutionDecisionRepository
    status_history: FactStatusHistoryRepository

    def __enter__(self) -> "UnitOfWork":
        """Open connection and repository bindings for the unit of work."""

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Roll back any uncommitted write transaction and close the connection."""

    def commit(self) -> None:
        """Commit active write transaction."""

    def rollback(self) -> None:
        """Roll back active write transaction."""
