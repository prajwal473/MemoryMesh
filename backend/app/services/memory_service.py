"""Stage 5.4 persistent application service connecting MemoryMesh domain pipelines to SQLite."""

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.conflict.detector import normalize_subject_key
from app.conflict.resolver import (
    BatchResolutionError,
    BatchResolutionOutcome,
    ConflictResolutionService,
    ResolutionOutcome,
    SkippedConflict,
)
from app.memory.ingestion import MemoryIngestionService
from app.models.conflict import (
    ConflictRecord,
    ConflictStatus,
    ResolutionAction,
)
from app.models.memory import (
    AwareDatetime,
    ExtractedFact,
    ExtractionStatus,
    FactStatus,
    MemoryRecord,
    MemorySource,
)
from app.pipeline.orchestrator import (
    ConflictPipelineResult,
    ConflictPipelineService,
    FactExtractorProtocol,
    InvalidPipelineInputError,
    PipelineExtractionError,
)
from app.storage.exceptions import (
    DuplicateMemoryError,
    OptimisticLockError,
    RecordNotFoundError,
    StorageError,
)
from app.storage.repositories import FactStatusActor, FactStatusEvent, UnitOfWork
from app.storage.unit_of_work import SQLiteDatabase


class PersistentMemoryError(Exception):
    """Base application exception raised by PersistentMemoryService."""


class PersistentMemoryConcurrencyError(PersistentMemoryError):
    """Raised when concurrent updates invalidate loaded candidate versions."""


class PersistentMemoryProcessingError(PersistentMemoryError):
    """Raised when persistence attribution or pipeline coordination fails safely."""


class PersistentMemoryResult(BaseModel):
    """Immutable result returned after persistent ingestion, detection, resolution, and storage."""

    model_config = ConfigDict(frozen=True)

    memory: MemoryRecord
    extracted_facts: tuple[ExtractedFact, ...] = ()
    detected_conflicts: tuple[ConflictRecord, ...] = ()
    resolution: BatchResolutionOutcome = BatchResolutionOutcome()
    persisted_conflict_ids: tuple[UUID, ...] = ()
    skipped_conflict_ids: tuple[UUID, ...] = ()
    status_history_events: tuple[FactStatusEvent, ...] = ()
    idempotent_replay: bool = False
    recorded_at: AwareDatetime

    @property
    def resolved_conflicts(self) -> tuple[ConflictRecord, ...]:
        """Return ConflictRecords resolved automatically during this run."""
        return tuple(item.conflict for item in self.resolution.resolved)

    @property
    def open_conflicts(self) -> tuple[ConflictRecord, ...]:
        """Return ConflictRecords remaining OPEN for manual review."""
        return tuple(item.conflict for item in self.resolution.unresolved_open)

    @property
    def skipped_conflicts(self) -> tuple[SkippedConflict, ...]:
        """Return stale conflicts skipped cleanly without DB persistence."""
        return self.resolution.skipped

    @property
    def resolution_errors(self) -> tuple[BatchResolutionError, ...]:
        """Return per-conflict resolution failures surfaced from batch resolution."""
        return self.resolution.errors

    @property
    def has_open_conflicts(self) -> bool:
        """Return True if any conflict remains OPEN."""
        return bool(self.resolution.unresolved_open)

    @property
    def has_errors(self) -> bool:
        """Return True if any individual conflict failed during resolution."""
        return bool(self.resolution.errors)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _outcome_transition_timestamp(outcome: ResolutionOutcome) -> datetime:
    if outcome.conflict.decision is not None:
        return outcome.conflict.decision.decided_at
    return outcome.conflict.detected_at


def _outcome_rationale(outcome: ResolutionOutcome) -> str:
    if outcome.conflict.decision is not None:
        return outcome.conflict.decision.rationale
    return outcome.rationale


def _resolve_outcome_for_mutated_fact(
    fact_id: UUID,
    outcomes: tuple[ResolutionOutcome, ...],
) -> ResolutionOutcome:
    """Resolve the originating ResolutionOutcome for a mutated fact without silent loss.

    Primary matching uses ``outcome.mutated_fact_ids``. If a custom resolver omitted
    ``mutated_fact_ids``, falls back safely to an unambiguous outcome whose
    ``decision.affected_fact_ids`` or single conflict endpoint identifies ``fact_id``.
    """
    primary_matches = [
        outcome for outcome in outcomes if fact_id in outcome.mutated_fact_ids
    ]
    if len(primary_matches) == 1:
        return primary_matches[0]
    if len(primary_matches) > 1:
        raise PersistentMemoryProcessingError(
            f"Ambiguous multiple resolution outcomes mutated fact {fact_id}."
        )

    decision_matches = [
        outcome
        for outcome in outcomes
        if outcome.conflict.decision is not None
        and fact_id in outcome.conflict.decision.affected_fact_ids
    ]
    if len(decision_matches) == 1:
        return decision_matches[0]

    endpoint_matches = [
        outcome
        for outcome in outcomes
        if fact_id
        in {
            outcome.conflict.existing_fact.fact_id,
            outcome.conflict.incoming_fact.fact_id,
        }
    ]
    if len(endpoint_matches) == 1:
        return endpoint_matches[0]

    raise PersistentMemoryProcessingError(
        f"Cannot attribute lifecycle mutation for fact {fact_id} to a resolution outcome."
    )


class PersistentMemoryService:
    """Application coordinator persisting MemoryMesh ingestion, extraction, conflicts, and audits."""

    def __init__(
        self,
        *,
        database: SQLiteDatabase | None = None,
        unit_of_work_factory: Callable[[], UnitOfWork] | None = None,
        pipeline_service: ConflictPipelineService | None = None,
        extraction_service: FactExtractorProtocol | None = None,
        ingestion_service: MemoryIngestionService | None = None,
        resolution_service: ConflictResolutionService | None = None,
        auto_initialize: bool = True,
    ) -> None:
        """Initialize persistent orchestration with optional injected infrastructure/services."""
        if database is not None and unit_of_work_factory is not None:
            raise ValueError(
                "Pass either database or unit_of_work_factory, not both."
            )

        self._database: SQLiteDatabase | None
        if database is not None:
            self._database = database
            self._uow_factory = database.unit_of_work
        elif unit_of_work_factory is not None:
            self._database = None
            self._uow_factory = unit_of_work_factory
        else:
            default_db = SQLiteDatabase()
            self._database = default_db
            self._uow_factory = default_db.unit_of_work

        self._auto_initialize = auto_initialize
        self._db_initialized = False

        self._ingestion = (
            MemoryIngestionService() if ingestion_service is None else ingestion_service
        )
        self._extractor = extraction_service
        self._resolution = (
            ConflictResolutionService()
            if resolution_service is None
            else resolution_service
        )
        self._custom_pipeline_without_extractor = (
            pipeline_service is not None and extraction_service is None
        )
        self._pipeline = (
            ConflictPipelineService(
                ingestion_service=self._ingestion,
                extraction_service=self._extractor,
                conflict_resolver=self._resolution,
            )
            if pipeline_service is None
            else pipeline_service
        )

    def initialize(self) -> tuple[str, ...]:
        """Initialize backing SQLite migrations idempotently when database is managed here."""
        if self._database is None:
            return ()
        applied = self._database.initialize()
        self._db_initialized = True
        return applied

    def _ensure_initialized(self) -> None:
        if self._database is not None and self._auto_initialize and not self._db_initialized:
            self.initialize()

    def _get_extractor(self) -> FactExtractorProtocol:
        """Lazily construct FactExtractionService only when extraction runs."""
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
        idempotency_key: str | None = None,
        include_intra_memory: bool = True,
    ) -> PersistentMemoryResult:
        """Ingest text, extract outside DB locks, resolve conflicts, and persist atomically."""
        if idempotency_key is not None and (
            not isinstance(idempotency_key, str) or not idempotency_key.strip()
        ):
            raise ValueError("idempotency_key must be a non-empty string when provided.")

        self._ensure_initialized()

        # Step 1 & 2: Validate and ingest raw text first (no DB lock, no Gemini call).
        ingested_memory = self._ingestion.ingest_memory(
            original_text=original_text,
            source=source,
            metadata=metadata,
        )

        # Idempotent replay short-circuits before Gemini extraction if key already persisted.
        if idempotency_key is not None:
            replay = self._find_idempotent_replay(idempotency_key)
            if replay is not None:
                return replay

        if self._custom_pipeline_without_extractor:
            # Custom ConflictPipelineService without an injected standalone extractor:
            # load candidates in a short Read UoW, close it, then delegate extraction+pipeline.
            (
                candidates,
                candidate_versions,
                pre_existing_states,
                relevant_conflicts,
            ) = self._load_all_candidates_and_conflicts()
            pipeline_result = self._pipeline.process_text(
                original_text,
                source=source,
                metadata=metadata,
                existing_memories=candidates,
                existing_conflicts=relevant_conflicts,
                include_intra_memory=include_intra_memory,
            )
            observation_time = _utc_now()
        else:
            # Step 3: Extract facts strictly outside any SQLite transaction.
            self._run_extraction_outside_db(ingested_memory)
            observation_time = _utc_now()

            # Step 5: Load subject-matched historical and active candidate facts in Read UoW.
            (
                candidates,
                candidate_versions,
                pre_existing_states,
                relevant_conflicts,
            ) = self._load_subject_candidates_and_conflicts(ingested_memory)

            # Step 6 & 7: Reuse ConflictPipelineService on already-COMPLETED memory cleanly.
            pipeline_result = self._pipeline.process_memory(
                ingested_memory,
                existing_memories=candidates,
                existing_conflicts=relevant_conflicts,
                include_intra_memory=include_intra_memory,
            )

        return self._persist_with_candidates(
            pipeline_result=pipeline_result,
            candidates=candidates,
            candidate_versions=candidate_versions,
            pre_existing_states=pre_existing_states,
            idempotency_key=idempotency_key,
            baseline_event_timestamp=observation_time,
            baseline_rationale="Initial extracted fact state.",
        )

    def process_memory(
        self,
        memory_record: MemoryRecord,
        *,
        idempotency_key: str | None = None,
        include_intra_memory: bool = True,
    ) -> PersistentMemoryResult:
        """Process an incoming PENDING or COMPLETED MemoryRecord and persist atomically."""
        if not isinstance(memory_record, MemoryRecord):
            raise TypeError("memory_record must be a MemoryRecord instance.")
        if idempotency_key is not None and (
            not isinstance(idempotency_key, str) or not idempotency_key.strip()
        ):
            raise ValueError("idempotency_key must be a non-empty string when provided.")

        self._ensure_initialized()

        if memory_record.extraction_status in {
            ExtractionStatus.FAILED,
            ExtractionStatus.SKIPPED,
        }:
            raise InvalidPipelineInputError(
                f"Cannot process MemoryRecord {memory_record.id} with extraction_status "
                f"{memory_record.extraction_status.value!r}."
            )

        if idempotency_key is not None:
            replay = self._find_idempotent_replay(idempotency_key)
            if replay is not None:
                return replay

        with self._uow_factory() as read_uow:
            if read_uow.memories.exists(memory_record.id):
                raise DuplicateMemoryError(
                    f"MemoryRecord {memory_record.id} is already persisted."
                )

        if memory_record.extraction_status is ExtractionStatus.PENDING:
            if self._custom_pipeline_without_extractor:
                (
                    candidates,
                    candidate_versions,
                    pre_existing_states,
                    relevant_conflicts,
                ) = self._load_all_candidates_and_conflicts()
                pipeline_result = self._pipeline.process_memory(
                    memory_record,
                    existing_memories=candidates,
                    existing_conflicts=relevant_conflicts,
                    include_intra_memory=include_intra_memory,
                )
                observation_time = _utc_now()
                baseline_rationale = "Initial extracted fact state."
            else:
                self._run_extraction_outside_db(memory_record)
                observation_time = _utc_now()
                baseline_rationale = "Initial extracted fact state."
                (
                    candidates,
                    candidate_versions,
                    pre_existing_states,
                    relevant_conflicts,
                ) = self._load_subject_candidates_and_conflicts(memory_record)
                pipeline_result = self._pipeline.process_memory(
                    memory_record,
                    existing_memories=candidates,
                    existing_conflicts=relevant_conflicts,
                    include_intra_memory=include_intra_memory,
                )
        else:
            observation_time = _utc_now()
            baseline_rationale = "Initial persisted pre-extracted fact state."
            (
                candidates,
                candidate_versions,
                pre_existing_states,
                relevant_conflicts,
            ) = self._load_subject_candidates_and_conflicts(memory_record)
            pipeline_result = self._pipeline.process_memory(
                memory_record,
                existing_memories=candidates,
                existing_conflicts=relevant_conflicts,
                include_intra_memory=include_intra_memory,
            )

        return self._persist_with_candidates(
            pipeline_result=pipeline_result,
            candidates=candidates,
            candidate_versions=candidate_versions,
            pre_existing_states=pre_existing_states,
            idempotency_key=idempotency_key,
            baseline_event_timestamp=observation_time,
            baseline_rationale=baseline_rationale,
        )

    # --- Persistent Read Operations ---

    def get_memory(self, memory_id: UUID) -> MemoryRecord | None:
        """Retrieve a persisted MemoryRecord and ordered facts by UUID."""
        self._ensure_initialized()
        with self._uow_factory() as uow:
            return uow.memories.get_by_id(memory_id)

    def get_memory_facts(self, memory_id: UUID) -> list[ExtractedFact]:
        """Retrieve all persisted ExtractedFacts for memory_id in extraction order."""
        self._ensure_initialized()
        with self._uow_factory() as uow:
            return uow.facts.list_by_memory(memory_id)

    def get_memory_conflicts(self, memory_id: UUID) -> list[ConflictRecord]:
        """Retrieve all persisted ConflictRecords involving facts in memory_id."""
        self._ensure_initialized()
        with self._uow_factory() as uow:
            return uow.conflicts.list_by_memories([memory_id])

    def get_fact_conflict_history(self, fact_id: UUID) -> list[ConflictRecord]:
        """Retrieve all ConflictRecords involving fact_id in deterministic order."""
        self._ensure_initialized()
        with self._uow_factory() as uow:
            return uow.conflicts.list_by_fact(fact_id)

    def get_fact_status_history(self, fact_id: UUID) -> list[FactStatusEvent]:
        """Retrieve append-only FactStatusEvents for fact_id in chronological order."""
        self._ensure_initialized()
        with self._uow_factory() as uow:
            return uow.status_history.list_by_fact(fact_id)

    def list_recent_memories(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[MemoryRecord]:
        """List persisted MemoryRecords in reverse chronological creation order."""
        self._ensure_initialized()
        with self._uow_factory() as uow:
            return uow.memories.list_memories(
                limit=limit, offset=offset, descending=True
            )

    def list_open_conflicts(self) -> list[ConflictRecord]:
        """List persisted ConflictRecords still awaiting review."""
        self._ensure_initialized()
        with self._uow_factory() as uow:
            return uow.conflicts.list_by_status(ConflictStatus.OPEN)

    # --- Manual Resolution & Dismissal ---

    def resolve_conflict_manually(
        self,
        conflict_id: UUID,
        *,
        action: ResolutionAction,
        rationale: str,
        winning_fact_id: UUID | None = None,
    ) -> ResolutionOutcome:
        """Manually resolve a persisted OPEN ConflictRecord inside a single transaction."""
        return self._apply_manual_transition(
            conflict_id=conflict_id,
            dismiss=False,
            action=action,
            rationale=rationale,
            winning_fact_id=winning_fact_id,
        )

    def dismiss_conflict(
        self,
        conflict_id: UUID,
        *,
        rationale: str,
    ) -> ResolutionOutcome:
        """Dismiss a persisted OPEN ConflictRecord inside a single transaction."""
        return self._apply_manual_transition(
            conflict_id=conflict_id,
            dismiss=True,
            action=ResolutionAction.NO_ACTION,
            rationale=rationale,
            winning_fact_id=None,
        )

    # --- Internal Helpers ---

    def _run_extraction_outside_db(self, memory_record: MemoryRecord) -> None:
        try:
            self._get_extractor().extract_facts(memory_record)
        except Exception as exc:
            memory_record.extracted_facts = []
            memory_record.extraction_status = ExtractionStatus.FAILED
            raise PipelineExtractionError(memory_record, exc) from exc

        if memory_record.extraction_status is not ExtractionStatus.COMPLETED:
            memory_record.extracted_facts = []
            memory_record.extraction_status = ExtractionStatus.FAILED
            err = RuntimeError(
                "Extractor returned without setting MemoryRecord.extraction_status to COMPLETED."
            )
            raise PipelineExtractionError(memory_record, err) from err

    def _find_idempotent_replay(
        self, idempotency_key: str
    ) -> PersistentMemoryResult | None:
        with self._uow_factory() as uow:
            existing = uow.memories.get_by_idempotency_key(idempotency_key)
            if existing is None:
                return None
            conflicts = uow.conflicts.list_by_memories([existing.id])
            return PersistentMemoryResult(
                memory=existing,
                extracted_facts=tuple(existing.extracted_facts),
                detected_conflicts=tuple(conflicts),
                resolution=BatchResolutionOutcome(),
                persisted_conflict_ids=tuple(c.id for c in conflicts),
                skipped_conflict_ids=(),
                status_history_events=(),
                idempotent_replay=True,
                recorded_at=_utc_now(),
            )

    def _load_subject_candidates_and_conflicts(
        self, incoming_memory: MemoryRecord
    ) -> tuple[
        list[MemoryRecord],
        dict[UUID, int],
        dict[UUID, tuple[FactStatus, bool | None]],
        list[ConflictRecord],
    ]:
        if not incoming_memory.extracted_facts:
            return [], {}, {}, []

        subjects = tuple(
            dict.fromkeys(
                normalize_subject_key(fact.subject)
                for fact in incoming_memory.extracted_facts
            )
        )
        with self._uow_factory() as uow:
            candidates = uow.memories.list_by_subjects(subjects)
            return self._snapshot_candidates_in_uow(uow, candidates)

    def _load_all_candidates_and_conflicts(
        self,
    ) -> tuple[
        list[MemoryRecord],
        dict[UUID, int],
        dict[UUID, tuple[FactStatus, bool | None]],
        list[ConflictRecord],
    ]:
        with self._uow_factory() as uow:
            candidates = uow.memories.list_memories()
            return self._snapshot_candidates_in_uow(uow, candidates)

    def _snapshot_candidates_in_uow(
        self,
        uow: UnitOfWork,
        candidates: list[MemoryRecord],
    ) -> tuple[
        list[MemoryRecord],
        dict[UUID, int],
        dict[UUID, tuple[FactStatus, bool | None]],
        list[ConflictRecord],
    ]:
        if not candidates:
            return [], {}, {}, []

        versions: dict[UUID, int] = {}
        pre_states: dict[UUID, tuple[FactStatus, bool | None]] = {}
        memory_ids: list[UUID] = []
        for mem in candidates:
            memory_ids.append(mem.id)
            for fact in mem.extracted_facts:
                ver = uow.facts.get_version(fact.id)
                if ver is None:
                    raise PersistentMemoryConcurrencyError(
                        f"Candidate fact {fact.id} disappeared while loading snapshot."
                    )
                versions[fact.id] = ver
                pre_states[fact.id] = (fact.status, fact.is_ongoing)

        relevant_conflicts = uow.conflicts.list_by_memories(memory_ids)
        return candidates, versions, pre_states, relevant_conflicts

    def _persist_with_candidates(
        self,
        *,
        pipeline_result: ConflictPipelineResult,
        candidates: list[MemoryRecord],
        candidate_versions: dict[UUID, int],
        pre_existing_states: dict[UUID, tuple[FactStatus, bool | None]],
        idempotency_key: str | None,
        baseline_event_timestamp: datetime,
        baseline_rationale: str,
    ) -> PersistentMemoryResult:
        memory = pipeline_result.memory
        incoming_ids = {fact.id for fact in memory.extracted_facts}
        outcomes_to_persist: tuple[ResolutionOutcome, ...] = (
            *pipeline_result.resolution.resolved,
            *pipeline_result.resolution.unresolved_open,
        )

        initial_incoming_states: dict[UUID, tuple[FactStatus, bool | None]] = {}
        for conflict in pipeline_result.detected_conflicts:
            for ref in (conflict.existing_fact, conflict.incoming_fact):
                if (
                    ref.fact_id in incoming_ids
                    and ref.fact_id not in initial_incoming_states
                ):
                    initial_incoming_states[ref.fact_id] = (
                        ref.fact_status,
                        ref.is_ongoing,
                    )

        incoming_transitions: list[
            tuple[ExtractedFact, FactStatus, bool | None, ResolutionOutcome]
        ] = []
        for fact in memory.extracted_facts:
            init_status, init_ongoing = initial_incoming_states.get(
                fact.id, (fact.status, fact.is_ongoing)
            )
            if (fact.status, fact.is_ongoing) != (init_status, init_ongoing):
                outcome = _resolve_outcome_for_mutated_fact(
                    fact.id, outcomes_to_persist
                )
                incoming_transitions.append((fact, init_status, init_ongoing, outcome))

        # Detect all existing candidate facts whose state changed during resolution.
        existing_transitions: list[
            tuple[UUID, ExtractedFact, FactStatus, bool | None, ResolutionOutcome]
        ] = []
        for cand_mem in candidates:
            for cand_fact in cand_mem.extracted_facts:
                old_status, old_ongoing = pre_existing_states[cand_fact.id]
                if (cand_fact.status, cand_fact.is_ongoing) != (
                    old_status,
                    old_ongoing,
                ):
                    outcome = _resolve_outcome_for_mutated_fact(
                        cand_fact.id, outcomes_to_persist
                    )
                    existing_transitions.append(
                        (
                            cand_mem.id,
                            cand_fact,
                            old_status,
                            old_ongoing,
                            outcome,
                        )
                    )

        referenced_existing_ids: set[UUID] = {
            item[1].id for item in existing_transitions
        }
        for outcome in outcomes_to_persist:
            for fid in (
                outcome.conflict.existing_fact.fact_id,
                outcome.conflict.incoming_fact.fact_id,
            ):
                if fid not in incoming_ids:
                    referenced_existing_ids.add(fid)

        recorded_events: list[FactStatusEvent] = []
        with self._uow_factory() as uow:
            try:
                # 1. Verify optimistic version parity for all referenced/mutated existing facts.
                for fid in sorted(referenced_existing_ids, key=str):
                    expected_ver = candidate_versions.get(fid)
                    live_ver = uow.facts.get_version(fid)
                    if expected_ver is None or live_ver is None:
                        raise PersistentMemoryConcurrencyError(
                            f"Referenced existing fact {fid} no longer exists."
                        )
                    if live_ver != expected_ver:
                        raise PersistentMemoryConcurrencyError(
                            f"Concurrent modification on fact {fid}: "
                            f"expected version {expected_ver}, found {live_ver}."
                        )

                # 2. Persist incoming MemoryRecord + initial facts.
                uow.memories.add(
                    memory,
                    idempotency_key=idempotency_key,
                    updated_at=baseline_event_timestamp,
                )

                # 3. Apply CAS updates on existing mutated facts.
                for (
                    _cand_mem_id,
                    cand_fact,
                    old_status,
                    _old_ongoing,
                    outcome,
                ) in existing_transitions:
                    transition_ts = _outcome_transition_timestamp(outcome)
                    exp_ver = candidate_versions[cand_fact.id]
                    if cand_fact.status is not old_status:
                        uow.facts.update_status(
                            cand_fact.id,
                            status=cand_fact.status,
                            expected_version=exp_ver,
                            is_ongoing=cand_fact.is_ongoing,
                            updated_at=transition_ts,
                        )
                    else:
                        uow.facts.update_is_ongoing(
                            cand_fact.id,
                            is_ongoing=cand_fact.is_ongoing,
                            expected_version=exp_ver,
                            updated_at=transition_ts,
                        )

                # 4. Persist AUTO_RESOLVED and OPEN conflicts (never persist stale-skipped or errored items).
                for outcome in outcomes_to_persist:
                    uow.conflicts.add(outcome.conflict)

                # 5. Append status history events (initial incoming -> incoming transitions -> existing transitions).
                incoming_transition_map = {
                    item[0].id: item for item in incoming_transitions
                }
                for fact in memory.extracted_facts:
                    init_status, init_ongoing = initial_incoming_states.get(
                        fact.id, (fact.status, fact.is_ongoing)
                    )
                    ev_initial = FactStatusEvent(
                        fact_id=fact.id,
                        memory_id=memory.id,
                        from_status=None,
                        to_status=init_status,
                        from_is_ongoing=None,
                        to_is_ongoing=init_ongoing,
                        conflict_id=None,
                        actor=FactStatusActor.EXTRACTION,
                        rationale=baseline_rationale,
                        changed_at=baseline_event_timestamp,
                    )
                    seq_id = uow.status_history.append(ev_initial)
                    recorded_events.append(ev_initial.model_copy(update={"id": seq_id}))

                    trans = incoming_transition_map.get(fact.id)
                    if trans is not None:
                        _, _, _, outcome = trans
                        ev_sys = FactStatusEvent(
                            fact_id=fact.id,
                            memory_id=memory.id,
                            from_status=init_status,
                            to_status=fact.status,
                            from_is_ongoing=init_ongoing,
                            to_is_ongoing=fact.is_ongoing,
                            conflict_id=outcome.conflict.id,
                            actor=FactStatusActor.SYSTEM,
                            rationale=_outcome_rationale(outcome),
                            changed_at=_outcome_transition_timestamp(outcome),
                        )
                        seq_sys = uow.status_history.append(ev_sys)
                        recorded_events.append(
                            ev_sys.model_copy(update={"id": seq_sys})
                        )

                for (
                    cand_mem_id,
                    cand_fact,
                    old_status,
                    old_ongoing,
                    outcome,
                ) in existing_transitions:
                    ev_ex = FactStatusEvent(
                        fact_id=cand_fact.id,
                        memory_id=cand_mem_id,
                        from_status=old_status,
                        to_status=cand_fact.status,
                        from_is_ongoing=old_ongoing,
                        to_is_ongoing=cand_fact.is_ongoing,
                        conflict_id=outcome.conflict.id,
                        actor=FactStatusActor.SYSTEM,
                        rationale=_outcome_rationale(outcome),
                        changed_at=_outcome_transition_timestamp(outcome),
                    )
                    seq_ex = uow.status_history.append(ev_ex)
                    recorded_events.append(ev_ex.model_copy(update={"id": seq_ex}))

                uow.commit()
            except PersistentMemoryError:
                raise
            except OptimisticLockError as exc:
                raise PersistentMemoryConcurrencyError(str(exc)) from exc
            except DuplicateMemoryError:
                raise
            except StorageError as exc:
                raise PersistentMemoryProcessingError(
                    f"Persistence failed for MemoryRecord {memory.id}: {exc}"
                ) from exc

        return PersistentMemoryResult(
            memory=memory,
            extracted_facts=tuple(memory.extracted_facts),
            detected_conflicts=pipeline_result.detected_conflicts,
            resolution=pipeline_result.resolution,
            persisted_conflict_ids=tuple(
                outcome.conflict.id for outcome in outcomes_to_persist
            ),
            skipped_conflict_ids=tuple(
                skipped.conflict.id for skipped in pipeline_result.skipped_conflicts
            ),
            status_history_events=tuple(recorded_events),
            idempotent_replay=False,
            recorded_at=baseline_event_timestamp,
        )

    def _apply_manual_transition(
        self,
        *,
        conflict_id: UUID,
        dismiss: bool,
        action: ResolutionAction,
        rationale: str,
        winning_fact_id: UUID | None,
    ) -> ResolutionOutcome:
        self._ensure_initialized()

        with self._uow_factory() as uow:
            conflict = uow.conflicts.get_by_id(conflict_id)
            if conflict is None:
                raise RecordNotFoundError(
                    f"ConflictRecord {conflict_id} does not exist."
                )

            existing_mem = uow.memories.get_by_id(conflict.existing_fact.memory_id)
            incoming_mem = (
                existing_mem
                if conflict.incoming_fact.memory_id == conflict.existing_fact.memory_id
                else uow.memories.get_by_id(conflict.incoming_fact.memory_id)
            )
            participating_memories = [
                mem for mem in (existing_mem, incoming_mem) if mem is not None
            ]

            pre_states: dict[UUID, tuple[UUID, FactStatus, bool | None, int]] = {}
            for mem in participating_memories:
                for fact in mem.extracted_facts:
                    if fact.id in {
                        conflict.existing_fact.fact_id,
                        conflict.incoming_fact.fact_id,
                    }:
                        ver = uow.facts.get_version(fact.id)
                        if ver is None:
                            raise PersistentMemoryConcurrencyError(
                                f"Fact {fact.id} disappeared during manual resolution."
                            )
                        pre_states[fact.id] = (mem.id, fact.status, fact.is_ongoing, ver)

            peer_conflicts: dict[UUID, ConflictRecord] = {}
            for ref_fid in (
                conflict.existing_fact.fact_id,
                conflict.incoming_fact.fact_id,
            ):
                for peer in uow.conflicts.list_by_fact(ref_fid):
                    if peer.id != conflict.id and peer.status is ConflictStatus.OPEN:
                        peer_conflicts[peer.id] = peer

            if dismiss:
                outcome = self._resolution.dismiss_conflict(
                    conflict,
                    participating_memories,
                    rationale=rationale,
                    other_open_conflicts=peer_conflicts.values(),
                )
            else:
                outcome = self._resolution.resolve_manually(
                    conflict,
                    participating_memories,
                    action=action,
                    rationale=rationale,
                    winning_fact_id=winning_fact_id,
                    other_open_conflicts=peer_conflicts.values(),
                )

            decision = outcome.conflict.decision
            assert decision is not None

            try:
                uow.decisions.add(
                    conflict.id,
                    decision,
                    target_status=outcome.conflict.status,
                )

                live_fact_map = {
                    fact.id: fact
                    for mem in participating_memories
                    for fact in mem.extracted_facts
                    if fact.id in pre_states
                }
                for fid, (mem_id, old_status, old_ongoing, exp_ver) in pre_states.items():
                    live_fact = live_fact_map[fid]
                    if (live_fact.status, live_fact.is_ongoing) == (
                        old_status,
                        old_ongoing,
                    ):
                        continue
                    if live_fact.status is not old_status:
                        uow.facts.update_status(
                            fid,
                            status=live_fact.status,
                            expected_version=exp_ver,
                            is_ongoing=live_fact.is_ongoing,
                            updated_at=decision.decided_at,
                        )
                    else:
                        uow.facts.update_is_ongoing(
                            fid,
                            is_ongoing=live_fact.is_ongoing,
                            expected_version=exp_ver,
                            updated_at=decision.decided_at,
                        )
                    uow.status_history.append(
                        FactStatusEvent(
                            fact_id=fid,
                            memory_id=mem_id,
                            from_status=old_status,
                            to_status=live_fact.status,
                            from_is_ongoing=old_ongoing,
                            to_is_ongoing=live_fact.is_ongoing,
                            conflict_id=conflict.id,
                            actor=FactStatusActor.USER,
                            rationale=decision.rationale,
                            changed_at=decision.decided_at,
                        )
                    )

                uow.commit()
            except OptimisticLockError as exc:
                raise PersistentMemoryConcurrencyError(str(exc)) from exc
            except StorageError as exc:
                raise PersistentMemoryProcessingError(
                    f"Failed to persist resolution for conflict {conflict_id}: {exc}"
                ) from exc

            return outcome
