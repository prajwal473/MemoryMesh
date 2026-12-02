"""Stage 4.4 conflict resolution engine with atomicity and provenance preservation."""

from collections.abc import Iterable
from typing import TypeVar
from uuid import UUID

from pydantic import BaseModel, ConfigDict, ValidationError

from app.conflict.detector import RetractionScope, classify_retraction_scope
from app.models.conflict import (
    ConflictRecord,
    ConflictStatus,
    ConflictType,
    FactReference,
    ResolutionAction,
    ResolutionActor,
    ResolutionDecision,
)
from app.models.memory import (
    AwareDatetime,
    ClaimIntent,
    ExtractedFact,
    FactStatus,
    MemoryRecord,
    NonEmptyTerm,
    NonEmptyText,
    TemporalBound,
    TemporalPrecision,
)
from app.temporal.intervals import OverlapCertainty

_T = TypeVar("_T")

_CONFLICT_TYPE_PRIORITY: dict[ConflictType, int] = {
    ConflictType.RETRACTION: 0,
    ConflictType.TERMINATION: 1,
    ConflictType.UPDATE: 2,
    ConflictType.HISTORICAL_CHANGE: 3,
    ConflictType.DUPLICATE: 4,
    ConflictType.CONTRADICTION: 5,
}


class ConflictResolutionError(Exception):
    """Base exception for Stage 4.4 conflict resolution failures."""


class StaleConflictError(ConflictResolutionError):
    """Raised when live memory facts no longer match a ConflictRecord snapshot."""


class InvalidResolutionError(ConflictResolutionError):
    """Raised when a resolution action, status transition, or input violates invariants."""


class ResolutionApplicationError(ConflictResolutionError):
    """Raised when staged state application fails and live mutations are rolled back."""


class ResolutionOutcome(BaseModel):
    """Immutable record of applying automatic, manual, or dismissal resolution."""

    model_config = ConfigDict(frozen=True)

    conflict: ConflictRecord
    applied_action: ResolutionAction
    mutated_fact_ids: tuple[UUID, ...] = ()
    rationale: NonEmptyText


class SkippedConflict(BaseModel):
    """Record of a batch conflict skipped safely due to snapshot staleness."""

    model_config = ConfigDict(frozen=True)

    conflict: ConflictRecord
    reason: NonEmptyText


class BatchResolutionError(BaseModel):
    """Record of an individual batch conflict error isolated from other items."""

    model_config = ConfigDict(frozen=True)

    conflict: ConflictRecord
    error_type: NonEmptyTerm
    message: NonEmptyText


class BatchResolutionOutcome(BaseModel):
    """Aggregated immutable report of deterministic batch conflict resolution."""

    model_config = ConfigDict(frozen=True)

    resolved: tuple[ResolutionOutcome, ...] = ()
    unresolved_open: tuple[ResolutionOutcome, ...] = ()
    skipped: tuple[SkippedConflict, ...] = ()
    errors: tuple[BatchResolutionError, ...] = ()


def _materialize_collection(
    items: Iterable[_T],
    *,
    name: str,
    expected_type: type[_T],
) -> tuple[_T, ...]:
    """Materialize any Iterable once, rejecting str/bytes and invalid element types."""
    if isinstance(items, (str, bytes)):
        raise TypeError(
            f"{name} must be an iterable of {expected_type.__name__}, not str or bytes."
        )

    collected: list[_T] = []
    for item in items:
        if not isinstance(item, expected_type):
            raise TypeError(
                f"Each item in {name} must be a {expected_type.__name__} instance."
            )
        collected.append(item)
    return tuple(collected)


def _index_memories(memories: tuple[MemoryRecord, ...]) -> dict[UUID, MemoryRecord]:
    """Index MemoryRecords by UUID while rejecting conflicting duplicate memory IDs."""
    index: dict[UUID, MemoryRecord] = {}
    for memory in memories:
        existing = index.get(memory.id)
        if existing is not None and existing is not memory:
            raise InvalidResolutionError(
                f"Duplicate MemoryRecord id {memory.id} refers to distinct instances."
            )
        index[memory.id] = memory
    return index


def _verify_fact_freshness(
    ref: FactReference,
    memory_index: dict[UUID, MemoryRecord],
    *,
    allow_conflicting_from_active: bool = True,
) -> ExtractedFact:
    """Verify all immutable FactReference snapshot fields against live memory state."""
    memory = memory_index.get(ref.memory_id)
    if memory is None:
        raise StaleConflictError(
            f"MemoryRecord {ref.memory_id} for fact {ref.fact_id} was not provided."
        )

    matches = [item for item in memory.extracted_facts if item.id == ref.fact_id]
    if not matches:
        raise StaleConflictError(
            f"ExtractedFact {ref.fact_id} no longer exists in MemoryRecord {ref.memory_id}."
        )
    if len(matches) > 1:
        raise StaleConflictError(
            f"Duplicate ExtractedFact id {ref.fact_id} found in MemoryRecord {ref.memory_id}."
        )

    live = matches[0]
    expected_evidence = (
        live.evidence
        if live.evidence is not None and live.evidence.strip()
        else memory.original_text
    )
    immutable_checks = (
        ("memory_created_at", memory.created_at, ref.memory_created_at),
        ("evidence", expected_evidence, ref.evidence),
        ("subject", live.subject, ref.subject),
        ("predicate", live.predicate, ref.predicate),
        ("value", live.value, ref.value),
        ("confidence", live.confidence, ref.confidence),
        ("valid_from", live.valid_from, ref.valid_from),
        ("valid_until", live.valid_until, ref.valid_until),
        ("temporal_start", live.temporal_start, ref.temporal_start),
        ("temporal_end", live.temporal_end, ref.temporal_end),
        ("intent", live.intent, ref.fact_intent),
        ("is_ongoing", live.is_ongoing, ref.is_ongoing),
    )
    for field_name, live_val, snap_val in immutable_checks:
        if live_val != snap_val:
            raise StaleConflictError(
                f"Live fact {ref.fact_id} field {field_name!r} diverged from snapshot."
            )

    status_matches = live.status is ref.fact_status or (
        allow_conflicting_from_active
        and live.status is FactStatus.CONFLICTING
        and ref.fact_status is FactStatus.ACTIVE
    )
    if not status_matches:
        raise StaleConflictError(
            f"Live fact {ref.fact_id} status changed from {ref.fact_status.value!r} "
            f"to {live.status.value!r}."
        )

    return live


def _ensure_intent_status_compatible(
    intent: ClaimIntent,
    target_status: FactStatus,
    *,
    role_label: str,
) -> None:
    """Reject status transitions forbidden by ExtractedFact intent/status invariants."""
    if intent is ClaimIntent.TERMINATE and target_status in {
        FactStatus.ACTIVE,
        FactStatus.RETRACTED,
        FactStatus.TENTATIVE,
    }:
        raise InvalidResolutionError(
            f"Cannot transition {role_label} fact with TERMINATE intent to {target_status.value}."
        )
    if intent is ClaimIntent.RETRACT and target_status in {
        FactStatus.ACTIVE,
        FactStatus.EXPIRED,
        FactStatus.SUPERSEDED,
        FactStatus.TENTATIVE,
    }:
        raise InvalidResolutionError(
            f"Cannot transition {role_label} fact with RETRACT intent to {target_status.value}."
        )


def _bound_richness(bound: TemporalBound | None, fallback_dt: AwareDatetime | None) -> int:
    """Rank temporal precision specificity deterministically without invented values."""
    if bound is not None and bound.precision is not TemporalPrecision.UNKNOWN:
        if bound.precision is TemporalPrecision.EXACT:
            if (
                bound.earliest is not None
                and bound.latest is not None
                and bound.earliest == bound.latest
            ):
                return 6
            return 5
        if bound.precision is TemporalPrecision.MONTH:
            return 4 if bound.covers_full_unit else 3
        if bound.precision is TemporalPrecision.YEAR:
            return 2 if bound.covers_full_unit else 1

    if fallback_dt is not None:
        return 6

    return 0


def _reference_temporal_richness(ref: FactReference) -> tuple[int, int, int]:
    """Return a deterministic richness tuple (total_precision, bounded_ends, ongoing_known)."""
    start_score = _bound_richness(ref.temporal_start, ref.valid_from)
    end_score = _bound_richness(ref.temporal_end, ref.valid_until)
    bounded_ends = (1 if start_score > 0 else 0) + (1 if end_score > 0 else 0)
    ongoing_known = 1 if ref.is_ongoing is not None else 0
    return (start_score + end_score, bounded_ends, ongoing_known)


def _select_duplicate_winner(conflict: ConflictRecord) -> UUID:
    """Select canonical fact ID for MERGE_DUPLICATE without confidence or created_at."""
    existing_score = _reference_temporal_richness(conflict.existing_fact)
    incoming_score = _reference_temporal_richness(conflict.incoming_fact)
    if incoming_score > existing_score:
        return conflict.incoming_fact.fact_id
    return conflict.existing_fact.fact_id


def _collect_user_protected_fact_ids(
    resolved_conflicts: tuple[ConflictRecord, ...],
) -> set[UUID]:
    """Collect fact IDs confirmed as winners or kept by prior manual decisions."""
    protected: set[UUID] = set()
    for record in resolved_conflicts:
        if record.status is not ConflictStatus.MANUALLY_RESOLVED or record.decision is None:
            continue
        if record.decision.winning_fact_id is not None:
            protected.add(record.decision.winning_fact_id)
        if record.decision.action is ResolutionAction.KEEP_BOTH:
            protected.add(record.existing_fact.fact_id)
            protected.add(record.incoming_fact.fact_id)
    return protected


def _facts_in_other_open_conflicts(
    conflict: ConflictRecord,
    other_open_conflicts: tuple[ConflictRecord, ...],
) -> set[UUID]:
    """Return fact IDs referenced by any other still-OPEN conflict."""
    held: set[UUID] = set()
    for other in other_open_conflicts:
        if other.id == conflict.id or other.status is not ConflictStatus.OPEN:
            continue
        held.add(other.existing_fact.fact_id)
        held.add(other.incoming_fact.fact_id)
    return held


def _dedupe_conflicts_preserving_first(
    conflicts: tuple[ConflictRecord, ...],
) -> tuple[ConflictRecord, ...]:
    deduped: dict[UUID, ConflictRecord] = {}
    for record in conflicts:
        deduped.setdefault(record.id, record)
    return tuple(deduped.values())


def _batch_sort_key(conflict: ConflictRecord) -> tuple[int, str]:
    """Order batch conflicts deterministically by category priority then conflict UUID."""
    return (_CONFLICT_TYPE_PRIORITY[conflict.conflict_type], str(conflict.id))


class ConflictResolutionService:
    """Deterministic Stage 4.4 resolver enforcing safety, atomicity, and audit integrity."""

    def resolve_automatically(
        self,
        conflict: ConflictRecord,
        memories: Iterable[MemoryRecord],
        *,
        peer_conflicts: Iterable[ConflictRecord] = (),
        resolved_conflicts: Iterable[ConflictRecord] = (),
    ) -> ResolutionOutcome:
        """Apply conservative automatic resolution to a single OPEN ConflictRecord."""
        if not isinstance(conflict, ConflictRecord):
            raise TypeError("conflict must be a ConflictRecord instance.")

        materialized_memories = _materialize_collection(
            memories, name="memories", expected_type=MemoryRecord
        )
        materialized_peers = _materialize_collection(
            peer_conflicts, name="peer_conflicts", expected_type=ConflictRecord
        )
        materialized_resolved = _materialize_collection(
            resolved_conflicts, name="resolved_conflicts", expected_type=ConflictRecord
        )

        if conflict.status is not ConflictStatus.OPEN:
            raise InvalidResolutionError(
                f"Only OPEN conflicts can be resolved automatically; got {conflict.status.value!r}."
            )

        memory_index = _index_memories(materialized_memories)
        live_existing = _verify_fact_freshness(conflict.existing_fact, memory_index)
        live_incoming = _verify_fact_freshness(conflict.incoming_fact, memory_index)

        all_open_peers = _dedupe_conflicts_preserving_first((conflict, *materialized_peers))
        protected_fact_ids = _collect_user_protected_fact_ids(materialized_resolved)

        return self._execute_automatic_resolution(
            conflict=conflict,
            live_existing=live_existing,
            live_incoming=live_incoming,
            open_peers=all_open_peers,
            protected_fact_ids=protected_fact_ids,
        )

    def resolve_batch(
        self,
        conflicts: Iterable[ConflictRecord],
        memories: Iterable[MemoryRecord],
        *,
        resolved_conflicts: Iterable[ConflictRecord] = (),
    ) -> BatchResolutionOutcome:
        """Resolve a batch of conflicts deterministically with per-conflict atomicity."""
        materialized_conflicts = _materialize_collection(
            conflicts, name="conflicts", expected_type=ConflictRecord
        )
        materialized_memories = _materialize_collection(
            memories, name="memories", expected_type=MemoryRecord
        )
        materialized_resolved = _materialize_collection(
            resolved_conflicts, name="resolved_conflicts", expected_type=ConflictRecord
        )

        memory_index = _index_memories(materialized_memories)
        deduped_conflicts = _dedupe_conflicts_preserving_first(materialized_conflicts)
        ordered_conflicts = tuple(sorted(deduped_conflicts, key=_batch_sort_key))

        open_peers = tuple(
            record for record in ordered_conflicts if record.status is ConflictStatus.OPEN
        )
        protected_fact_ids = _collect_user_protected_fact_ids(materialized_resolved)

        resolved: list[ResolutionOutcome] = []
        unresolved_open: list[ResolutionOutcome] = []
        skipped: list[SkippedConflict] = []
        errors: list[BatchResolutionError] = []

        for record in ordered_conflicts:
            if record.status is not ConflictStatus.OPEN:
                errors.append(
                    BatchResolutionError(
                        conflict=record,
                        error_type="InvalidResolutionError",
                        message=(
                            f"Conflict {record.id} has status {record.status.value!r}; "
                            "only OPEN conflicts can be resolved."
                        ),
                    )
                )
                continue

            try:
                live_existing = _verify_fact_freshness(record.existing_fact, memory_index)
                live_incoming = _verify_fact_freshness(record.incoming_fact, memory_index)
                outcome = self._execute_automatic_resolution(
                    conflict=record,
                    live_existing=live_existing,
                    live_incoming=live_incoming,
                    open_peers=open_peers,
                    protected_fact_ids=protected_fact_ids,
                )
            except StaleConflictError as exc:
                skipped.append(SkippedConflict(conflict=record, reason=str(exc)))
                continue
            except ConflictResolutionError as exc:
                errors.append(
                    BatchResolutionError(
                        conflict=record,
                        error_type=type(exc).__name__,
                        message=str(exc),
                    )
                )
                continue

            if outcome.conflict.status is ConflictStatus.AUTO_RESOLVED:
                resolved.append(outcome)
            else:
                unresolved_open.append(outcome)

        return BatchResolutionOutcome(
            resolved=tuple(resolved),
            unresolved_open=tuple(unresolved_open),
            skipped=tuple(skipped),
            errors=tuple(errors),
        )

    def resolve_manually(
        self,
        conflict: ConflictRecord,
        memories: Iterable[MemoryRecord],
        *,
        action: ResolutionAction,
        rationale: str,
        winning_fact_id: UUID | None = None,
        other_open_conflicts: Iterable[ConflictRecord] = (),
    ) -> ResolutionOutcome:
        """Apply a user-authorized resolution decision to an OPEN ConflictRecord."""
        if not isinstance(conflict, ConflictRecord):
            raise TypeError("conflict must be a ConflictRecord instance.")
        if not isinstance(action, ResolutionAction):
            raise TypeError("action must be a ResolutionAction instance.")
        if not isinstance(rationale, str) or not rationale.strip():
            raise InvalidResolutionError("Resolution rationale must be non-empty.")

        materialized_memories = _materialize_collection(
            memories, name="memories", expected_type=MemoryRecord
        )
        materialized_other_open = _materialize_collection(
            other_open_conflicts,
            name="other_open_conflicts",
            expected_type=ConflictRecord,
        )

        if conflict.status is not ConflictStatus.OPEN:
            raise InvalidResolutionError(
                f"Cannot manually resolve conflict {conflict.id} in status "
                f"{conflict.status.value!r}; existing ResolutionDecisions cannot be overwritten."
            )

        memory_index = _index_memories(materialized_memories)
        live_existing = _verify_fact_freshness(conflict.existing_fact, memory_index)
        live_incoming = _verify_fact_freshness(conflict.incoming_fact, memory_index)
        held_fact_ids = _facts_in_other_open_conflicts(conflict, materialized_other_open)

        existing_id = conflict.existing_fact.fact_id
        incoming_id = conflict.incoming_fact.fact_id
        if winning_fact_id is not None and winning_fact_id not in {existing_id, incoming_id}:
            raise InvalidResolutionError(
                "winning_fact_id must match existing_fact.fact_id or incoming_fact.fact_id."
            )

        mutations, resolved_winner, affected_ids = self._plan_manual_mutations(
            conflict=conflict,
            live_existing=live_existing,
            live_incoming=live_incoming,
            action=action,
            winning_fact_id=winning_fact_id,
            held_fact_ids=held_fact_ids,
        )

        decision = ResolutionDecision(
            action=action,
            decided_by=ResolutionActor.USER,
            winning_fact_id=resolved_winner,
            affected_fact_ids=affected_ids,
            rationale=rationale,
        )
        return self._apply_plan_atomically(
            conflict=conflict,
            target_status=ConflictStatus.MANUALLY_RESOLVED,
            decision=decision,
            applied_action=action,
            rationale=rationale,
            live_facts_by_id={existing_id: live_existing, incoming_id: live_incoming},
            mutations=mutations,
        )

    def dismiss_conflict(
        self,
        conflict: ConflictRecord,
        memories: Iterable[MemoryRecord],
        *,
        rationale: str,
        other_open_conflicts: Iterable[ConflictRecord] = (),
    ) -> ResolutionOutcome:
        """Dismiss an OPEN conflict as non-actionable and safely restore escalated facts."""
        if not isinstance(conflict, ConflictRecord):
            raise TypeError("conflict must be a ConflictRecord instance.")
        if not isinstance(rationale, str) or not rationale.strip():
            raise InvalidResolutionError("Dismissal rationale must be non-empty.")

        materialized_memories = _materialize_collection(
            memories, name="memories", expected_type=MemoryRecord
        )
        materialized_other_open = _materialize_collection(
            other_open_conflicts,
            name="other_open_conflicts",
            expected_type=ConflictRecord,
        )

        if conflict.status is not ConflictStatus.OPEN:
            raise InvalidResolutionError(
                f"Cannot dismiss conflict {conflict.id} in status "
                f"{conflict.status.value!r}; only OPEN conflicts can be dismissed."
            )

        memory_index = _index_memories(materialized_memories)
        live_existing = _verify_fact_freshness(conflict.existing_fact, memory_index)
        live_incoming = _verify_fact_freshness(conflict.incoming_fact, memory_index)
        held_fact_ids = _facts_in_other_open_conflicts(conflict, materialized_other_open)

        mutations: dict[UUID, tuple[FactStatus, bool | None]] = {}
        self._maybe_restore_active(
            ref=conflict.existing_fact,
            live=live_existing,
            held_fact_ids=held_fact_ids,
            mutations=mutations,
        )
        self._maybe_restore_active(
            ref=conflict.incoming_fact,
            live=live_incoming,
            held_fact_ids=held_fact_ids,
            mutations=mutations,
        )

        decision = ResolutionDecision(
            action=ResolutionAction.NO_ACTION,
            decided_by=ResolutionActor.USER,
            winning_fact_id=None,
            affected_fact_ids=(),
            rationale=rationale,
        )
        return self._apply_plan_atomically(
            conflict=conflict,
            target_status=ConflictStatus.DISMISSED,
            decision=decision,
            applied_action=ResolutionAction.NO_ACTION,
            rationale=rationale,
            live_facts_by_id={
                conflict.existing_fact.fact_id: live_existing,
                conflict.incoming_fact.fact_id: live_incoming,
            },
            mutations=mutations,
        )

    def _execute_automatic_resolution(
        self,
        *,
        conflict: ConflictRecord,
        live_existing: ExtractedFact,
        live_incoming: ExtractedFact,
        open_peers: tuple[ConflictRecord, ...],
        protected_fact_ids: set[UUID],
    ) -> ResolutionOutcome:
        existing_id = conflict.existing_fact.fact_id
        incoming_id = conflict.incoming_fact.fact_id
        live_facts = {existing_id: live_existing, incoming_id: live_incoming}

        live_any_conflicting = (
            live_existing.status is FactStatus.CONFLICTING
            or live_incoming.status is FactStatus.CONFLICTING
        )
        either_protected = (
            existing_id in protected_fact_ids or incoming_id in protected_fact_ids
        )

        mutations: dict[UUID, tuple[FactStatus, bool | None]] = {}
        target_status = ConflictStatus.OPEN
        decision: ResolutionDecision | None = None
        applied_action = ResolutionAction.NO_ACTION
        rationale = "Left conflict OPEN for review."

        ctype = conflict.conflict_type
        if ctype is ConflictType.UPDATE:
            if live_any_conflicting or either_protected:
                rationale = (
                    "Left UPDATE OPEN because one or more live facts are CONFLICTING "
                    "or protected by a prior manual resolution."
                )
            elif (
                live_existing.status is FactStatus.ACTIVE
                and live_incoming.status is FactStatus.ACTIVE
            ):
                _ensure_intent_status_compatible(
                    live_existing.intent, FactStatus.SUPERSEDED, role_label="existing"
                )
                mutations[existing_id] = (
                    FactStatus.SUPERSEDED,
                    False if live_existing.is_ongoing is True else live_existing.is_ongoing,
                )
                applied_action = ResolutionAction.SUPERSEDE_EXISTING
                target_status = ConflictStatus.AUTO_RESOLVED
                rationale = (
                    "Superseded earlier ACTIVE fact with clearly later ACTIVE assertion."
                )
                decision = ResolutionDecision(
                    action=applied_action,
                    decided_by=ResolutionActor.SYSTEM,
                    winning_fact_id=incoming_id,
                    affected_fact_ids=(existing_id,),
                    rationale=rationale,
                )
            elif live_existing.status in {
                FactStatus.EXPIRED,
                FactStatus.SUPERSEDED,
            } and live_incoming.status in {
                FactStatus.ACTIVE,
                FactStatus.EXPIRED,
                FactStatus.SUPERSEDED,
            }:
                applied_action = ResolutionAction.KEEP_BOTH
                target_status = ConflictStatus.AUTO_RESOLVED
                rationale = (
                    "Preserved historical earlier fact alongside later fact using KEEP_BOTH."
                )
                decision = ResolutionDecision(
                    action=applied_action,
                    decided_by=ResolutionActor.SYSTEM,
                    winning_fact_id=None,
                    affected_fact_ids=(existing_id, incoming_id),
                    rationale=rationale,
                )
            else:
                rationale = (
                    "Left UPDATE OPEN because incoming historical/non-active fact cannot "
                    "automatically supersede an ACTIVE fact."
                )

        elif ctype is ConflictType.HISTORICAL_CHANGE:
            if (
                live_any_conflicting
                or either_protected
                or live_existing.status is FactStatus.RETRACTED
                or live_incoming.status is FactStatus.RETRACTED
            ):
                rationale = (
                    "Left HISTORICAL_CHANGE OPEN due to CONFLICTING, RETRACTED, "
                    "or manually protected fact state."
                )
            else:
                applied_action = ResolutionAction.KEEP_BOTH
                target_status = ConflictStatus.AUTO_RESOLVED
                rationale = "Preserved non-overlapping earlier historical period via KEEP_BOTH."
                decision = ResolutionDecision(
                    action=applied_action,
                    decided_by=ResolutionActor.SYSTEM,
                    winning_fact_id=None,
                    affected_fact_ids=(existing_id, incoming_id),
                    rationale=rationale,
                )

        elif ctype is ConflictType.TERMINATION:
            matching_targets = sum(
                1
                for peer in open_peers
                if peer.status is ConflictStatus.OPEN
                and peer.conflict_type is ConflictType.TERMINATION
                and peer.incoming_fact.fact_id == incoming_id
            )
            if (
                matching_targets == 1
                and not live_any_conflicting
                and not either_protected
                and live_existing.status is FactStatus.ACTIVE
                and live_existing.intent in {ClaimIntent.ASSERT, ClaimIntent.TERMINATE}
            ):
                mutations[existing_id] = (
                    FactStatus.EXPIRED,
                    False if live_existing.is_ongoing is True else live_existing.is_ongoing,
                )
                applied_action = ResolutionAction.EXPIRE_EXISTING
                target_status = ConflictStatus.AUTO_RESOLVED
                rationale = "Expired single plausible ACTIVE target matching termination claim."
                decision = ResolutionDecision(
                    action=applied_action,
                    decided_by=ResolutionActor.SYSTEM,
                    winning_fact_id=None,
                    affected_fact_ids=(existing_id,),
                    rationale=rationale,
                )
            else:
                rationale = (
                    "Left TERMINATION OPEN due to multiple plausible targets, "
                    "non-ACTIVE/CONFLICTING target status, or manual protection."
                )

        elif ctype is ConflictType.RETRACTION:
            matching_targets = sum(
                1
                for peer in open_peers
                if peer.status is ConflictStatus.OPEN
                and peer.conflict_type is ConflictType.RETRACTION
                and peer.incoming_fact.fact_id == incoming_id
            )
            retraction_scope = classify_retraction_scope(conflict.incoming_fact)
            scope_permits_auto = (
                retraction_scope is RetractionScope.UNSCOPED
                or conflict.temporal_comparison.certainty is OverlapCertainty.DEFINITE
            )
            if (
                matching_targets == 1
                and scope_permits_auto
                and not live_any_conflicting
                and not either_protected
                and live_existing.status is not FactStatus.RETRACTED
                and live_existing.intent in {ClaimIntent.ASSERT, ClaimIntent.RETRACT}
            ):
                mutations[existing_id] = (
                    FactStatus.RETRACTED,
                    False if live_existing.is_ongoing is True else live_existing.is_ongoing,
                )
                applied_action = ResolutionAction.RETRACT_EXISTING
                target_status = ConflictStatus.AUTO_RESOLVED
                rationale = "Retracted single unambiguous target assertion."
                decision = ResolutionDecision(
                    action=applied_action,
                    decided_by=ResolutionActor.SYSTEM,
                    winning_fact_id=None,
                    affected_fact_ids=(existing_id,),
                    rationale=rationale,
                )
            else:
                rationale = (
                    "Left RETRACTION OPEN due to ambiguous target count, uncertain scope, "
                    "CONFLICTING/RETRACTED state, or incompatible TERMINATE intent."
                )

        elif ctype is ConflictType.DUPLICATE:
            if live_any_conflicting:
                rationale = "Left DUPLICATE OPEN while an underlying CONFLICTING state exists."
            else:
                applied_action = ResolutionAction.MERGE_DUPLICATE
                target_status = ConflictStatus.AUTO_RESOLVED
                winner_id = _select_duplicate_winner(conflict)
                rationale = (
                    "Linked duplicate assertions via MERGE_DUPLICATE while preserving "
                    "both original records and evidence."
                )
                decision = ResolutionDecision(
                    action=applied_action,
                    decided_by=ResolutionActor.SYSTEM,
                    winning_fact_id=winner_id,
                    affected_fact_ids=(existing_id, incoming_id),
                    rationale=rationale,
                )

        elif ctype is ConflictType.CONTRADICTION:
            if live_existing.status is FactStatus.ACTIVE:
                mutations[existing_id] = (FactStatus.CONFLICTING, live_existing.is_ongoing)
            if live_incoming.status is FactStatus.ACTIVE:
                mutations[incoming_id] = (FactStatus.CONFLICTING, live_incoming.is_ongoing)
            applied_action = ResolutionAction.MARK_CONFLICTING
            target_status = ConflictStatus.OPEN
            decision = None
            rationale = (
                "Left CONTRADICTION OPEN and flagged eligible ACTIVE assertions as CONFLICTING."
            )

        return self._apply_plan_atomically(
            conflict=conflict,
            target_status=target_status,
            decision=decision,
            applied_action=applied_action,
            rationale=rationale,
            live_facts_by_id=live_facts,
            mutations=mutations,
        )

    def _plan_manual_mutations(
        self,
        *,
        conflict: ConflictRecord,
        live_existing: ExtractedFact,
        live_incoming: ExtractedFact,
        action: ResolutionAction,
        winning_fact_id: UUID | None,
        held_fact_ids: set[UUID],
    ) -> tuple[dict[UUID, tuple[FactStatus, bool | None]], UUID | None, tuple[UUID, ...]]:
        existing_id = conflict.existing_fact.fact_id
        incoming_id = conflict.incoming_fact.fact_id
        mutations: dict[UUID, tuple[FactStatus, bool | None]] = {}

        if action is ResolutionAction.SUPERSEDE_EXISTING:
            if winning_fact_id is not None and winning_fact_id != incoming_id:
                raise InvalidResolutionError(
                    "SUPERSEDE_EXISTING requires winning_fact_id to be incoming_fact or None."
                )
            _ensure_intent_status_compatible(
                live_existing.intent, FactStatus.SUPERSEDED, role_label="existing"
            )
            mutations[existing_id] = (
                FactStatus.SUPERSEDED,
                False if live_existing.is_ongoing is True else live_existing.is_ongoing,
            )
            self._maybe_restore_active(
                ref=conflict.incoming_fact,
                live=live_incoming,
                held_fact_ids=held_fact_ids,
                mutations=mutations,
            )
            affected = (
                (existing_id, incoming_id) if incoming_id in mutations else (existing_id,)
            )
            return mutations, incoming_id, affected

        if action is ResolutionAction.EXPIRE_EXISTING:
            if winning_fact_id is not None:
                raise InvalidResolutionError(
                    "EXPIRE_EXISTING does not accept a winning_fact_id."
                )
            _ensure_intent_status_compatible(
                live_existing.intent, FactStatus.EXPIRED, role_label="existing"
            )
            mutations[existing_id] = (
                FactStatus.EXPIRED,
                False if live_existing.is_ongoing is True else live_existing.is_ongoing,
            )
            return mutations, None, (existing_id,)

        if action is ResolutionAction.RETRACT_EXISTING:
            if winning_fact_id == existing_id:
                raise InvalidResolutionError(
                    "RETRACT_EXISTING cannot designate existing_fact as winning_fact_id."
                )
            _ensure_intent_status_compatible(
                live_existing.intent, FactStatus.RETRACTED, role_label="existing"
            )
            if live_existing.status is not FactStatus.RETRACTED:
                mutations[existing_id] = (
                    FactStatus.RETRACTED,
                    False if live_existing.is_ongoing is True else live_existing.is_ongoing,
                )
            if (
                winning_fact_id == incoming_id
                or conflict.conflict_type is ConflictType.CONTRADICTION
            ):
                self._maybe_restore_active(
                    ref=conflict.incoming_fact,
                    live=live_incoming,
                    held_fact_ids=held_fact_ids,
                    mutations=mutations,
                )
            affected = tuple(
                fid for fid in (existing_id, incoming_id) if fid in mutations
            ) or (existing_id,)
            resolved_winner = (
                winning_fact_id
                if winning_fact_id is not None
                else (
                    incoming_id
                    if conflict.conflict_type is ConflictType.CONTRADICTION
                    and live_incoming.status is not FactStatus.RETRACTED
                    else None
                )
            )
            return mutations, resolved_winner, affected

        if action is ResolutionAction.RETRACT_INCOMING:
            if winning_fact_id == incoming_id:
                raise InvalidResolutionError(
                    "RETRACT_INCOMING cannot designate incoming_fact as winning_fact_id."
                )
            _ensure_intent_status_compatible(
                live_incoming.intent, FactStatus.RETRACTED, role_label="incoming"
            )
            if live_incoming.status is not FactStatus.RETRACTED:
                mutations[incoming_id] = (
                    FactStatus.RETRACTED,
                    False if live_incoming.is_ongoing is True else live_incoming.is_ongoing,
                )
            self._maybe_restore_active(
                ref=conflict.existing_fact,
                live=live_existing,
                held_fact_ids=held_fact_ids,
                mutations=mutations,
            )
            affected = tuple(
                fid for fid in (existing_id, incoming_id) if fid in mutations
            ) or (incoming_id,)
            default_winner = (
                existing_id if live_existing.status is not FactStatus.RETRACTED else None
            )
            resolved_winner = (
                winning_fact_id if winning_fact_id is not None else default_winner
            )
            return mutations, resolved_winner, affected

        if action is ResolutionAction.KEEP_BOTH:
            if winning_fact_id is not None:
                raise InvalidResolutionError(
                    "KEEP_BOTH does not accept a winning_fact_id."
                )
            self._maybe_restore_active(
                ref=conflict.existing_fact,
                live=live_existing,
                held_fact_ids=held_fact_ids,
                mutations=mutations,
            )
            self._maybe_restore_active(
                ref=conflict.incoming_fact,
                live=live_incoming,
                held_fact_ids=held_fact_ids,
                mutations=mutations,
            )
            return mutations, None, (existing_id, incoming_id)

        if action is ResolutionAction.MARK_CONFLICTING:
            if winning_fact_id is not None:
                raise InvalidResolutionError(
                    "MARK_CONFLICTING does not accept a winning_fact_id."
                )
            if live_existing.status is FactStatus.ACTIVE:
                mutations[existing_id] = (FactStatus.CONFLICTING, live_existing.is_ongoing)
            if live_incoming.status is FactStatus.ACTIVE:
                mutations[incoming_id] = (FactStatus.CONFLICTING, live_incoming.is_ongoing)
            return mutations, None, (existing_id, incoming_id)

        if action is ResolutionAction.MERGE_DUPLICATE:
            resolved_winner = (
                winning_fact_id
                if winning_fact_id is not None
                else _select_duplicate_winner(conflict)
            )
            return mutations, resolved_winner, (existing_id, incoming_id)

        # ResolutionAction.NO_ACTION
        if winning_fact_id is not None:
            raise InvalidResolutionError("NO_ACTION does not accept a winning_fact_id.")
        return mutations, None, ()

    def _maybe_restore_active(
        self,
        *,
        ref: FactReference,
        live: ExtractedFact,
        held_fact_ids: set[UUID],
        mutations: dict[UUID, tuple[FactStatus, bool | None]],
    ) -> None:
        """Restore CONFLICTING -> ACTIVE only when snapshot was ACTIVE and no OPEN peer remains."""
        if (
            live.status is FactStatus.CONFLICTING
            and ref.fact_status is FactStatus.ACTIVE
            and live.intent is ClaimIntent.ASSERT
            and live.id not in held_fact_ids
        ):
            mutations[live.id] = (FactStatus.ACTIVE, live.is_ongoing)

    def _apply_plan_atomically(
        self,
        *,
        conflict: ConflictRecord,
        target_status: ConflictStatus,
        decision: ResolutionDecision | None,
        applied_action: ResolutionAction,
        rationale: str,
        live_facts_by_id: dict[UUID, ExtractedFact],
        mutations: dict[UUID, tuple[FactStatus, bool | None]],
    ) -> ResolutionOutcome:
        """Prevalidate all proposed states, snapshot originals, and commit or roll back."""
        # Step 1 & 2: Validate intent/status and prevalidate full ExtractedFact copies
        for fact_id, (new_status, new_ongoing) in mutations.items():
            live_fact = live_facts_by_id[fact_id]
            _ensure_intent_status_compatible(
                live_fact.intent, new_status, role_label=str(fact_id)
            )
            payload = live_fact.model_dump()
            payload["status"] = new_status
            payload["is_ongoing"] = new_ongoing
            try:
                ExtractedFact.model_validate(payload)
            except ValidationError as exc:
                raise ResolutionApplicationError(
                    f"Prevalidation failed for fact {fact_id}: {exc}"
                ) from exc

        # Step 3: Prevalidate ConflictRecord transition before touching live facts
        if target_status is ConflictStatus.OPEN:
            updated_conflict = conflict
        else:
            if decision is None:
                raise ResolutionApplicationError(
                    f"Non-OPEN target status {target_status.value!r} requires a decision."
                )
            try:
                updated_conflict = conflict.with_decision(target_status, decision)
            except ValidationError as exc:
                raise ResolutionApplicationError(
                    f"ConflictRecord prevalidation failed for {conflict.id}: {exc}"
                ) from exc

        # Step 4: Snapshot live values strictly in mutation order
        snapshots: list[tuple[ExtractedFact, FactStatus, bool | None]] = []
        actually_mutated: list[UUID] = []
        for fact_id, (new_status, new_ongoing) in mutations.items():
            live_fact = live_facts_by_id[fact_id]
            if live_fact.status is not new_status or live_fact.is_ongoing != new_ongoing:
                snapshots.append((live_fact, live_fact.status, live_fact.is_ongoing))
                actually_mutated.append(fact_id)

        # Step 5: Apply live mutations via Pydantic-validated attribute assignment with rollback
        try:
            for fact, _, _ in snapshots:
                target_fact_status, target_fact_ongoing = mutations[fact.id]
                if fact.is_ongoing != target_fact_ongoing:
                    fact.is_ongoing = target_fact_ongoing
                if fact.status is not target_fact_status:
                    fact.status = target_fact_status
        except Exception as exc:
            for fact, orig_status, orig_ongoing in reversed(snapshots):
                fact.status = orig_status
                fact.is_ongoing = orig_ongoing
            raise ResolutionApplicationError(
                f"Failed to apply conflict resolution for {conflict.id}; rolled back live facts."
            ) from exc

        return ResolutionOutcome(
            conflict=updated_conflict,
            applied_action=applied_action,
            mutated_fact_ids=tuple(actually_mutated),
            rationale=rationale,
        )
