"""Stage 4.5 end-to-end conflict pipeline orchestrator."""

from collections.abc import Iterable
from typing import Any, Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.conflict.detector import ConflictDetectionService
from app.conflict.resolver import (
    BatchResolutionError,
    BatchResolutionOutcome,
    ConflictResolutionService,
    SkippedConflict,
)
from app.memory.ingestion import MemoryIngestionService
from app.models.conflict import ConflictRecord, ConflictStatus, ConflictType
from app.models.memory import ExtractedFact, ExtractionStatus, MemoryRecord, MemorySource

_SYMMETRIC_TYPES = frozenset({ConflictType.DUPLICATE, ConflictType.CONTRADICTION})


class PipelineError(Exception):
    """Base exception for Stage 4.5 pipeline orchestration failures."""


class InvalidPipelineInputError(PipelineError):
    """Raised on duplicate memory IDs or non-executable MemoryRecord lifecycle states."""


class PipelineExtractionError(PipelineError):
    """Raised when fact extraction fails while preserving the failed MemoryRecord."""

    def __init__(self, memory_record: MemoryRecord, cause: BaseException) -> None:
        self.memory_record = memory_record
        self.cause = cause
        super().__init__(
            f"Fact extraction failed for MemoryRecord {memory_record.id}: {cause}"
        )


class FactExtractorProtocol(Protocol):
    """Structural contract satisfied by FactExtractionService and offline test fakes."""

    def extract_facts(self, memory_record: MemoryRecord) -> list[ExtractedFact]:
        """Extract facts into memory_record and return the extracted list."""


class ConflictPipelineResult(BaseModel):
    """Immutable structured result returned by ConflictPipelineService."""

    model_config = ConfigDict(frozen=True)

    memory: MemoryRecord
    extracted_facts: tuple[ExtractedFact, ...] = ()
    detected_conflicts: tuple[ConflictRecord, ...] = ()
    resolution: BatchResolutionOutcome = BatchResolutionOutcome()
    used_cached_extraction: bool = False

    @property
    def resolved_conflicts(self) -> tuple[ConflictRecord, ...]:
        """Return ConflictRecords resolved automatically in this pipeline run."""
        return tuple(item.conflict for item in self.resolution.resolved)

    @property
    def open_conflicts(self) -> tuple[ConflictRecord, ...]:
        """Return ConflictRecords remaining OPEN for manual review."""
        return tuple(item.conflict for item in self.resolution.unresolved_open)

    @property
    def skipped_conflicts(self) -> tuple[SkippedConflict, ...]:
        """Return conflicts skipped cleanly due to snapshot staleness."""
        return self.resolution.skipped

    @property
    def resolution_errors(self) -> tuple[BatchResolutionError, ...]:
        """Return per-conflict resolution failures preserved from batch resolution."""
        return self.resolution.errors

    @property
    def has_open_conflicts(self) -> bool:
        """Return True if any detected conflict remains OPEN."""
        return bool(self.resolution.unresolved_open)

    @property
    def has_errors(self) -> bool:
        """Return True if any individual conflict failed during resolution."""
        return bool(self.resolution.errors)


def _materialize_memories(items: Iterable[MemoryRecord]) -> tuple[MemoryRecord, ...]:
    if isinstance(items, (str, bytes)):
        raise TypeError("existing_memories must be an iterable of MemoryRecord, not str or bytes.")

    by_id: dict[UUID, MemoryRecord] = {}
    ordered: list[MemoryRecord] = []
    for item in items:
        if not isinstance(item, MemoryRecord):
            raise TypeError("Each item in existing_memories must be a MemoryRecord instance.")
        existing = by_id.get(item.id)
        if existing is not None:
            if existing is not item:
                raise InvalidPipelineInputError(
                    f"Duplicate MemoryRecord id {item.id} refers to distinct instances."
                )
            continue
        by_id[item.id] = item
        ordered.append(item)
    return tuple(ordered)


def _materialize_conflicts(items: Iterable[ConflictRecord]) -> tuple[ConflictRecord, ...]:
    if isinstance(items, (str, bytes)):
        raise TypeError("existing_conflicts must be an iterable of ConflictRecord, not str or bytes.")

    deduped: dict[UUID, ConflictRecord] = {}
    for item in items:
        if not isinstance(item, ConflictRecord):
            raise TypeError("Each item in existing_conflicts must be a ConflictRecord instance.")
        deduped.setdefault(item.id, item)
    return tuple(deduped.values())


def _filter_previously_addressed_conflicts(
    detected: list[ConflictRecord],
    existing_conflicts: tuple[ConflictRecord, ...],
) -> tuple[ConflictRecord, ...]:
    """Filter out detected conflicts whose pair and category already exist in history."""
    if not detected or not existing_conflicts:
        return tuple(detected)

    prior_keys: set[tuple[UUID, UUID, ConflictType]] = set()
    for record in existing_conflicts:
        pair_key = (
            record.existing_fact.fact_id,
            record.incoming_fact.fact_id,
            record.conflict_type,
        )
        prior_keys.add(pair_key)
        if record.conflict_type in _SYMMETRIC_TYPES:
            prior_keys.add(
                (
                    record.incoming_fact.fact_id,
                    record.existing_fact.fact_id,
                    record.conflict_type,
                )
            )

    return tuple(
        record
        for record in detected
        if (
            record.existing_fact.fact_id,
            record.incoming_fact.fact_id,
            record.conflict_type,
        )
        not in prior_keys
    )


class ConflictPipelineService:
    """Stateless orchestrator linking ingestion, extraction, detection, and resolution."""

    def __init__(
        self,
        *,
        ingestion_service: MemoryIngestionService | None = None,
        extraction_service: FactExtractorProtocol | None = None,
        conflict_detector: ConflictDetectionService | None = None,
        conflict_resolver: ConflictResolutionService | None = None,
    ) -> None:
        """Initialize the pipeline with injected or default domain services."""
        self._ingestion = (
            MemoryIngestionService() if ingestion_service is None else ingestion_service
        )
        self._extractor = extraction_service
        self._detector = (
            ConflictDetectionService() if conflict_detector is None else conflict_detector
        )
        self._resolver = (
            ConflictResolutionService() if conflict_resolver is None else conflict_resolver
        )

    def _get_extractor(self) -> FactExtractorProtocol:
        """Lazily construct FactExtractionService only when extraction actually runs."""
        if self._extractor is None:
            from app.memory.extraction import FactExtractionService

            self._extractor = FactExtractionService()
        return self._extractor

    def process_text(
        self,
        original_text: str,
        *,
        source: MemorySource | None = None,
        metadata: dict[str, Any] | None = None,
        existing_memories: Iterable[MemoryRecord] = (),
        existing_conflicts: Iterable[ConflictRecord] = (),
        include_intra_memory: bool = True,
    ) -> ConflictPipelineResult:
        """Ingest raw text, extract facts, detect conflicts, and run automatic resolution."""
        materialized_memories = _materialize_memories(existing_memories)
        materialized_conflicts = _materialize_conflicts(existing_conflicts)

        memory = self._ingestion.ingest_memory(
            original_text=original_text,
            source=source,
            metadata=metadata,
        )
        return self._run_pipeline_for_memory(
            memory_record=memory,
            existing_memories=materialized_memories,
            existing_conflicts=materialized_conflicts,
            include_intra_memory=include_intra_memory,
        )

    def process_memory(
        self,
        memory_record: MemoryRecord,
        *,
        existing_memories: Iterable[MemoryRecord] = (),
        existing_conflicts: Iterable[ConflictRecord] = (),
        include_intra_memory: bool = True,
    ) -> ConflictPipelineResult:
        """Process an existing MemoryRecord through extraction (if PENDING), detection, and resolution."""
        if not isinstance(memory_record, MemoryRecord):
            raise TypeError("memory_record must be a MemoryRecord instance.")

        materialized_memories = _materialize_memories(existing_memories)
        materialized_conflicts = _materialize_conflicts(existing_conflicts)

        return self._run_pipeline_for_memory(
            memory_record=memory_record,
            existing_memories=materialized_memories,
            existing_conflicts=materialized_conflicts,
            include_intra_memory=include_intra_memory,
        )

    def _run_pipeline_for_memory(
        self,
        *,
        memory_record: MemoryRecord,
        existing_memories: tuple[MemoryRecord, ...],
        existing_conflicts: tuple[ConflictRecord, ...],
        include_intra_memory: bool,
    ) -> ConflictPipelineResult:
        if any(existing.id == memory_record.id for existing in existing_memories):
            raise InvalidPipelineInputError(
                f"MemoryRecord {memory_record.id} is already present in existing_memories."
            )

        if memory_record.extraction_status in {
            ExtractionStatus.FAILED,
            ExtractionStatus.SKIPPED,
        }:
            raise InvalidPipelineInputError(
                f"Cannot process MemoryRecord {memory_record.id} with extraction_status "
                f"{memory_record.extraction_status.value!r}."
            )

        used_cached_extraction = (
            memory_record.extraction_status is ExtractionStatus.COMPLETED
        )
        if not used_cached_extraction:
            try:
                self._get_extractor().extract_facts(memory_record)
            except Exception as exc:
                memory_record.extracted_facts = []
                memory_record.extraction_status = ExtractionStatus.FAILED
                raise PipelineExtractionError(memory_record, exc) from exc

        extracted_facts = tuple(memory_record.extracted_facts)
        if not extracted_facts:
            return ConflictPipelineResult(
                memory=memory_record,
                extracted_facts=(),
                detected_conflicts=(),
                resolution=BatchResolutionOutcome(),
                used_cached_extraction=used_cached_extraction,
            )

        raw_detected = self._detector.detect_for_memory(
            memory_record,
            existing_memories,
            include_intra_memory=include_intra_memory,
        )
        detected_conflicts = _filter_previously_addressed_conflicts(
            raw_detected, existing_conflicts
        )

        if not detected_conflicts:
            return ConflictPipelineResult(
                memory=memory_record,
                extracted_facts=extracted_facts,
                detected_conflicts=(),
                resolution=BatchResolutionOutcome(),
                used_cached_extraction=used_cached_extraction,
            )

        prior_non_open = tuple(
            record
            for record in existing_conflicts
            if record.status is not ConflictStatus.OPEN
        )
        all_memories = (*existing_memories, memory_record)
        resolution = self._resolver.resolve_batch(
            detected_conflicts,
            all_memories,
            resolved_conflicts=prior_non_open,
        )
        return ConflictPipelineResult(
            memory=memory_record,
            extracted_facts=extracted_facts,
            detected_conflicts=detected_conflicts,
            resolution=resolution,
            used_cached_extraction=used_cached_extraction,
        )
