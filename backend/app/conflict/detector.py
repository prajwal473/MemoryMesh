"""Stage 4.3 deterministic conflict detection engine."""

from collections.abc import Iterable
from enum import StrEnum
import re
import unicodedata
from uuid import UUID

from app.conflict.registry import DEFAULT_PREDICATE_REGISTRY, PredicateCardinality, PredicateRegistry
from app.models.conflict import ConflictRecord, ConflictStatus, ConflictType, FactReference
from app.models.memory import ClaimIntent, ExtractedFact, FactStatus, MemoryRecord, TemporalBound, TemporalPrecision
from app.temporal.intervals import TemporalComparison, TemporalIntervalService, TemporalRelation

_WHITESPACE_RE = re.compile(r"\s+")


class RetractionScope(StrEnum):
    """Temporal scope of a RETRACT claim derived solely from temporal metadata."""

    UNSCOPED = "unscoped"
    SCOPED_BOUNDED = "scoped_bounded"
    SCOPED_UNPARSED = "scoped_unparsed"


def normalize_subject_key(raw: str) -> str:
    """Normalize a subject term consistently with ConflictRecord.subject invariants."""
    if not isinstance(raw, str):
        raise TypeError("Subject must be a string.")
    normalized = raw.strip().casefold()
    if not normalized:
        raise ValueError("Subject cannot be empty or whitespace-only.")
    return normalized


def normalize_fact_value(raw: str) -> str:
    """Normalize a fact value deterministically (NFKC, collapsed whitespace, casefold)."""
    if not isinstance(raw, str):
        raise TypeError("Value must be a string.")
    collapsed = _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", raw).strip())
    normalized = collapsed.casefold()
    if not normalized:
        raise ValueError("Value cannot be empty or whitespace-only.")
    return normalized


def _has_known_bound(bound: TemporalBound | None) -> bool:
    return bound is not None and bound.precision is not TemporalPrecision.UNKNOWN


def _has_unparsed_raw_expression(bound: TemporalBound | None) -> bool:
    return (
        bound is not None
        and bound.raw_expression is not None
        and bool(bound.raw_expression.strip())
    )


def classify_retraction_scope(reference: FactReference) -> RetractionScope:
    """Classify a fact reference's temporal scope strictly from bound metadata."""
    if not isinstance(reference, FactReference):
        raise TypeError("reference must be a FactReference instance.")

    if (
        reference.valid_from is not None
        or reference.valid_until is not None
        or _has_known_bound(reference.temporal_start)
        or _has_known_bound(reference.temporal_end)
    ):
        return RetractionScope.SCOPED_BOUNDED

    if _has_unparsed_raw_expression(reference.temporal_start) or _has_unparsed_raw_expression(
        reference.temporal_end
    ):
        return RetractionScope.SCOPED_UNPARSED

    return RetractionScope.UNSCOPED


def fact_reference_to_extracted_fact(reference: FactReference) -> ExtractedFact:
    """Convert an immutable FactReference into an ExtractedFact for TemporalIntervalService."""
    if not isinstance(reference, FactReference):
        raise TypeError("reference must be a FactReference instance.")

    return ExtractedFact(
        id=reference.fact_id,
        subject=reference.subject,
        predicate=reference.predicate,
        value=reference.value,
        valid_from=reference.valid_from,
        valid_until=reference.valid_until,
        temporal_start=reference.temporal_start,
        temporal_end=reference.temporal_end,
        confidence=reference.confidence,
        status=reference.fact_status,
        intent=reference.fact_intent,
        is_ongoing=reference.is_ongoing,
        evidence=reference.evidence,
    )


def _ensure_not_text_iterable(value: object, *, name: str) -> None:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of domain objects, not str or bytes.")


def _collect_references_from_memories(
    existing_memories: Iterable[MemoryRecord],
    existing_references: Iterable[FactReference],
) -> list[FactReference]:
    _ensure_not_text_iterable(existing_memories, name="existing_memories")
    _ensure_not_text_iterable(existing_references, name="existing_references")

    collected: list[FactReference] = []
    for memory in existing_memories:
        if not isinstance(memory, MemoryRecord):
            raise TypeError("Each item in existing_memories must be a MemoryRecord.")
        for fact in memory.extracted_facts:
            collected.append(FactReference.from_record(memory, fact))

    for ref in existing_references:
        if not isinstance(ref, FactReference):
            raise TypeError("Each item in existing_references must be a FactReference.")
        collected.append(ref)

    return collected


def _is_paired_intra_memory_transition(
    left: FactReference,
    right: FactReference,
    *,
    values_equal: bool,
) -> bool:
    """Return True when distinct-value same-memory facts form a SUPERSEDED+ACTIVE pair."""
    if values_equal or left.memory_id != right.memory_id or left.fact_id == right.fact_id:
        return False

    left_is_superseded_term = (
        left.fact_intent is ClaimIntent.TERMINATE
        and left.fact_status is FactStatus.SUPERSEDED
    )
    right_is_superseded_term = (
        right.fact_intent is ClaimIntent.TERMINATE
        and right.fact_status is FactStatus.SUPERSEDED
    )
    left_is_active_assert = (
        left.fact_intent is ClaimIntent.ASSERT
        and left.fact_status is FactStatus.ACTIVE
    )
    right_is_active_assert = (
        right.fact_intent is ClaimIntent.ASSERT
        and right.fact_status is FactStatus.ACTIVE
    )
    return (left_is_superseded_term and right_is_active_assert) or (
        right_is_superseded_term and left_is_active_assert
    )


def _safe_canonicalize_candidate(
    registry: PredicateRegistry,
    predicate: str,
) -> str | None:
    """Canonicalize an existing candidate predicate, returning None for punctuation-only noise."""
    try:
        return registry.canonicalize(predicate)
    except ValueError:
        return None


def _has_compatible_termination_timing(
    *,
    existing: FactReference,
    incoming: FactReference,
    comparison: TemporalComparison,
) -> bool:
    """Conservatively check whether two TERMINATE facts describe the same termination timing."""
    left_env = comparison.left_envelope
    right_env = comparison.right_envelope
    left_has_end = left_env.end_precision is not TemporalPrecision.UNKNOWN
    right_has_end = right_env.end_precision is not TemporalPrecision.UNKNOWN

    # Cannot reliably match an explicitly dated termination with an undated one.
    if left_has_end != right_has_end:
        return False

    if not left_has_end and not right_has_end:
        if (
            _has_unparsed_raw_expression(existing.temporal_end)
            or _has_unparsed_raw_expression(incoming.temporal_end)
            or _has_unparsed_raw_expression(existing.temporal_start)
            or _has_unparsed_raw_expression(incoming.temporal_start)
        ):
            return False
        return True

    if (
        left_env.end_earliest is None
        or left_env.end_latest is None
        or right_env.end_earliest is None
        or right_env.end_latest is None
    ):
        return False

    return max(left_env.end_earliest, right_env.end_earliest) <= min(
        left_env.end_latest, right_env.end_latest
    )


def _conflict_sort_key(record: ConflictRecord) -> tuple[str, str, str]:
    """Return a deterministic total sort key independent of created_at or input order."""
    return (
        str(record.incoming_fact.fact_id),
        str(record.existing_fact.fact_id),
        record.conflict_type.value,
    )


class ConflictDetectionService:
    """Pure, deterministic conflict detector comparing FactReferences."""

    def __init__(
        self,
        *,
        predicate_registry: PredicateRegistry | None = None,
        temporal_service: TemporalIntervalService | None = None,
    ) -> None:
        """Initialize the detector with predicate and temporal interval services."""
        self._predicate_registry = (
            DEFAULT_PREDICATE_REGISTRY
            if predicate_registry is None
            else predicate_registry
        )
        self._temporal_service = (
            TemporalIntervalService() if temporal_service is None else temporal_service
        )

    def detect(
        self,
        incoming_fact: FactReference,
        existing_references: Iterable[FactReference],
    ) -> list[ConflictRecord]:
        """Compare one incoming FactReference against existing FactReference snapshots."""
        if not isinstance(incoming_fact, FactReference):
            raise TypeError("incoming_fact must be a FactReference instance.")
        _ensure_not_text_iterable(existing_references, name="existing_references")

        deduped_existing: dict[UUID, FactReference] = {}
        for ref in existing_references:
            if not isinstance(ref, FactReference):
                raise TypeError(
                    "Each item in existing_references must be a FactReference."
                )
            deduped_existing.setdefault(ref.fact_id, ref)

        incoming_subject = normalize_subject_key(incoming_fact.subject)
        incoming_predicate = self._predicate_registry.canonicalize(incoming_fact.predicate)
        incoming_value = normalize_fact_value(incoming_fact.value)
        incoming_adapter = fact_reference_to_extracted_fact(incoming_fact)
        cardinality = self._predicate_registry.get_cardinality(incoming_predicate)

        conflicts: list[ConflictRecord] = []
        for existing_ref in deduped_existing.values():
            if existing_ref.fact_id == incoming_fact.fact_id:
                continue
            if normalize_subject_key(existing_ref.subject) != incoming_subject:
                continue
            if (
                _safe_canonicalize_candidate(
                    self._predicate_registry, existing_ref.predicate
                )
                != incoming_predicate
            ):
                continue

            values_equal = normalize_fact_value(existing_ref.value) == incoming_value
            if _is_paired_intra_memory_transition(
                existing_ref, incoming_fact, values_equal=values_equal
            ):
                continue

            conflict = self._evaluate_pair(
                existing_ref=existing_ref,
                incoming_ref=incoming_fact,
                canonical_predicate=incoming_predicate,
                values_equal=values_equal,
                cardinality=cardinality,
                incoming_adapter=incoming_adapter,
            )
            if conflict is not None:
                conflicts.append(conflict)

        conflicts.sort(key=_conflict_sort_key)
        return conflicts

    def _evaluate_pair(
        self,
        *,
        existing_ref: FactReference,
        incoming_ref: FactReference,
        canonical_predicate: str,
        values_equal: bool,
        cardinality: PredicateCardinality,
        incoming_adapter: ExtractedFact | None = None,
    ) -> ConflictRecord | None:
        comparison = self._temporal_service.compare_detailed(
            fact_reference_to_extracted_fact(existing_ref),
            (
                incoming_adapter
                if incoming_adapter is not None
                else fact_reference_to_extracted_fact(incoming_ref)
            ),
        )
        conflict_type = self._classify_pair(
            existing=existing_ref,
            incoming=incoming_ref,
            values_equal=values_equal,
            cardinality=cardinality,
            comparison=comparison,
        )
        if conflict_type is None:
            return None

        return ConflictRecord(
            conflict_type=conflict_type,
            status=ConflictStatus.OPEN,
            subject=incoming_ref.subject,
            predicate=canonical_predicate,
            existing_fact=existing_ref,
            incoming_fact=incoming_ref,
            temporal_comparison=comparison,
            decision=None,
        )

    def _orient_intra_memory_pair(
        self,
        first_ref: FactReference,
        second_ref: FactReference,
    ) -> tuple[FactReference, FactReference]:
        """Orient two same-memory facts deterministically without using list position."""
        # Canonical UUID order removes sensitivity to extracted_facts list order.
        low, high = (
            (first_ref, second_ref)
            if str(first_ref.fact_id) < str(second_ref.fact_id)
            else (second_ref, first_ref)
        )
        comparison = self._temporal_service.compare_detailed(
            fact_reference_to_extracted_fact(low),
            fact_reference_to_extracted_fact(high),
        )
        if comparison.relation is TemporalRelation.DISJOINT_BEFORE:
            return low, high
        if comparison.relation is TemporalRelation.DISJOINT_AFTER:
            return high, low

        # For non-disjoint pairs, orient RETRACT or TERMINATE actions as incoming.
        if low.fact_intent is ClaimIntent.RETRACT and high.fact_intent is not ClaimIntent.RETRACT:
            return high, low
        if high.fact_intent is ClaimIntent.RETRACT and low.fact_intent is not ClaimIntent.RETRACT:
            return low, high
        if low.fact_intent is ClaimIntent.TERMINATE and high.fact_intent is ClaimIntent.ASSERT:
            return high, low
        if high.fact_intent is ClaimIntent.TERMINATE and low.fact_intent is ClaimIntent.ASSERT:
            return low, high

        return low, high

    def detect_from_record(
        self,
        incoming_memory: MemoryRecord,
        incoming_fact: ExtractedFact,
        existing_memories: Iterable[MemoryRecord] = (),
        *,
        existing_references: Iterable[FactReference] = (),
    ) -> list[ConflictRecord]:
        """Build provenance-verified FactReferences from MemoryRecords and run detect()."""
        if not isinstance(incoming_memory, MemoryRecord):
            raise TypeError("incoming_memory must be a MemoryRecord instance.")
        if not isinstance(incoming_fact, ExtractedFact):
            raise TypeError("incoming_fact must be an ExtractedFact instance.")

        incoming_ref = FactReference.from_record(incoming_memory, incoming_fact)
        all_existing = _collect_references_from_memories(
            existing_memories, existing_references
        )
        return self.detect(incoming_ref, all_existing)

    def detect_for_memory(
        self,
        incoming_memory: MemoryRecord,
        existing_memories: Iterable[MemoryRecord] = (),
        *,
        existing_references: Iterable[FactReference] = (),
        include_intra_memory: bool = True,
    ) -> list[ConflictRecord]:
        """Detect conflicts for every extracted fact stored on incoming_memory."""
        if not isinstance(incoming_memory, MemoryRecord):
            raise TypeError("incoming_memory must be a MemoryRecord instance.")

        external_refs = _collect_references_from_memories(
            existing_memories, existing_references
        )
        incoming_refs = [
            FactReference.from_record(incoming_memory, fact)
            for fact in incoming_memory.extracted_facts
        ]

        conflicts: list[ConflictRecord] = []
        for incoming_ref in incoming_refs:
            conflicts.extend(self.detect(incoming_ref, external_refs))

        if include_intra_memory:
            # Deduplicate incoming facts by fact_id so duplicates inside extracted_facts remain safe
            unique_intra = list({ref.fact_id: ref for ref in incoming_refs}.values())
            unique_intra.sort(key=lambda ref: str(ref.fact_id))
            for idx, first_ref in enumerate(unique_intra):
                first_subject = normalize_subject_key(first_ref.subject)
                first_predicate = _safe_canonicalize_candidate(
                    self._predicate_registry, first_ref.predicate
                )
                if first_predicate is None:
                    continue
                first_value = normalize_fact_value(first_ref.value)
                cardinality = self._predicate_registry.get_cardinality(first_predicate)

                for second_ref in unique_intra[idx + 1 :]:
                    if normalize_subject_key(second_ref.subject) != first_subject:
                        continue
                    if (
                        _safe_canonicalize_candidate(
                            self._predicate_registry, second_ref.predicate
                        )
                        != first_predicate
                    ):
                        continue
                    values_equal = normalize_fact_value(second_ref.value) == first_value
                    if _is_paired_intra_memory_transition(
                        first_ref, second_ref, values_equal=values_equal
                    ):
                        continue

                    existing_side, incoming_side = self._orient_intra_memory_pair(
                        first_ref, second_ref
                    )
                    conflict = self._evaluate_pair(
                        existing_ref=existing_side,
                        incoming_ref=incoming_side,
                        canonical_predicate=first_predicate,
                        values_equal=values_equal,
                        cardinality=cardinality,
                    )
                    if conflict is not None:
                        conflicts.append(conflict)

        conflicts.sort(key=_conflict_sort_key)
        return conflicts

    def _classify_pair(
        self,
        *,
        existing: FactReference,
        incoming: FactReference,
        values_equal: bool,
        cardinality: PredicateCardinality,
        comparison: TemporalComparison,
    ) -> ConflictType | None:
        """Apply Stage 4.3 precedence rules for an aligned subject/predicate pair."""
        relation = comparison.relation
        is_disjoint = relation in {
            TemporalRelation.DISJOINT_BEFORE,
            TemporalRelation.DISJOINT_AFTER,
        }
        is_overlap_or_coarse = relation in {
            TemporalRelation.OVERLAPPING,
            TemporalRelation.SAME_COARSE_BUCKET,
        }

        # Rules R1-R3: Incoming RETRACT claims
        if incoming.fact_intent is ClaimIntent.RETRACT:
            return self._classify_retraction(
                existing=existing,
                incoming=incoming,
                values_equal=values_equal,
                relation=relation,
                is_overlap_or_coarse=is_overlap_or_coarse,
            )

        # Rules R4-R5: Tentative gating (after RETRACT so denials still withdraw plans)
        if (
            incoming.fact_status is FactStatus.TENTATIVE
            or existing.fact_status is FactStatus.TENTATIVE
        ):
            if (
                incoming.fact_status is FactStatus.TENTATIVE
                and existing.fact_status is FactStatus.TENTATIVE
                and values_equal
                and not is_disjoint
            ):
                return ConflictType.DUPLICATE
            return None

        # Rules R6-R8: Incoming TERMINATE claims
        if incoming.fact_intent is ClaimIntent.TERMINATE:
            if not values_equal or is_disjoint:
                return None
            if existing.fact_status in {FactStatus.ACTIVE, FactStatus.CONFLICTING}:
                return ConflictType.TERMINATION
            if (
                existing.fact_status in {FactStatus.EXPIRED, FactStatus.SUPERSEDED}
                and existing.fact_intent is ClaimIntent.TERMINATE
                and _has_compatible_termination_timing(
                    existing=existing,
                    incoming=incoming,
                    comparison=comparison,
                )
            ):
                return ConflictType.DUPLICATE
            return None

        if incoming.fact_status is FactStatus.RETRACTED:
            return None

        # Rules R9-R10: Confirmed ASSERT against an existing RETRACTED fact
        if existing.fact_status is FactStatus.RETRACTED:
            if not values_equal:
                return None
            existing_scope = classify_retraction_scope(existing)
            if is_overlap_or_coarse or (
                existing_scope is RetractionScope.UNSCOPED
                and relation is TemporalRelation.UNKNOWN
            ):
                return ConflictType.CONTRADICTION
            return None

        # Rules R11-R12: Same-value assertions
        if values_equal:
            return None if is_disjoint else ConflictType.DUPLICATE

        # Rule R13: Multi-valued predicates never produce value contradictions/updates
        if cardinality is PredicateCardinality.MULTI_VALUED:
            return None

        # Rules R14-R18: Single-valued incompatible assertions
        if is_overlap_or_coarse:
            return ConflictType.CONTRADICTION
        if relation is TemporalRelation.DISJOINT_BEFORE:
            return ConflictType.UPDATE
        if relation is TemporalRelation.DISJOINT_AFTER:
            return ConflictType.HISTORICAL_CHANGE
        return None

    def _classify_retraction(
        self,
        *,
        existing: FactReference,
        incoming: FactReference,
        values_equal: bool,
        relation: TemporalRelation,
        is_overlap_or_coarse: bool,
    ) -> ConflictType | None:
        if not values_equal:
            return None

        scope = classify_retraction_scope(incoming)
        matches_temporal_scope = is_overlap_or_coarse or (
            scope is RetractionScope.UNSCOPED and relation is TemporalRelation.UNKNOWN
        )
        if not matches_temporal_scope:
            return None

        if existing.fact_status is FactStatus.RETRACTED:
            return ConflictType.DUPLICATE
        return ConflictType.RETRACTION
