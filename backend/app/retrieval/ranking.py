"""Stage 6.2 temporal classification, resolved-conflict attribution, scoring, and ranking."""

from collections.abc import Iterable
from dataclasses import dataclass
import re
from typing import Any
import unicodedata
from uuid import UUID

from app.conflict.detector import normalize_subject_key
from app.conflict.registry import PredicateRegistry, normalize_predicate_key
from app.models.conflict import ConflictRecord, ConflictStatus, ResolutionAction
from app.models.memory import ExtractedFact, FactStatus, MemoryRecord, TemporalPrecision
from app.retrieval.models import (
    FactTemporalClassification,
    RetrievalQuery,
    RetrievedFactItem,
    ScoreBreakdown,
    TemporalIntent,
)
from app.temporal.intervals import (
    OverlapCertainty,
    TemporalComparison,
    TemporalEnvelope,
    TemporalIntervalService,
    TemporalRelation,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")
_WHITESPACE_RE = re.compile(r"\s+")

_CLASSIFICATION_PRIORITY: dict[TemporalIntent, dict[FactTemporalClassification, int]] = {
    TemporalIntent.CURRENT: {
        FactTemporalClassification.CURRENT_ACTIVE: 0,
        FactTemporalClassification.CURRENT_POSSIBLE: 1,
        FactTemporalClassification.CONFLICTING_UNRESOLVED: 2,
        FactTemporalClassification.UNKNOWN_TIME: 3,
        FactTemporalClassification.HISTORICAL: 4,
        FactTemporalClassification.TENTATIVE: 5,
        FactTemporalClassification.FUTURE: 6,
        FactTemporalClassification.RETRACTED: 7,
    },
    TemporalIntent.ANY: {
        FactTemporalClassification.CURRENT_ACTIVE: 0,
        FactTemporalClassification.CURRENT_POSSIBLE: 1,
        FactTemporalClassification.HISTORICAL: 2,
        FactTemporalClassification.CONFLICTING_UNRESOLVED: 3,
        FactTemporalClassification.UNKNOWN_TIME: 4,
        FactTemporalClassification.TENTATIVE: 5,
        FactTemporalClassification.FUTURE: 6,
        FactTemporalClassification.RETRACTED: 7,
    },
    TemporalIntent.HISTORICAL: {
        FactTemporalClassification.HISTORICAL: 0,
        FactTemporalClassification.CONFLICTING_UNRESOLVED: 1,
        FactTemporalClassification.CURRENT_POSSIBLE: 2,
        FactTemporalClassification.CURRENT_ACTIVE: 3,
        FactTemporalClassification.UNKNOWN_TIME: 4,
        FactTemporalClassification.TENTATIVE: 5,
        FactTemporalClassification.FUTURE: 6,
        FactTemporalClassification.RETRACTED: 7,
    },
    TemporalIntent.POINT_OR_RANGE: {
        FactTemporalClassification.HISTORICAL: 0,
        FactTemporalClassification.CURRENT_ACTIVE: 1,
        FactTemporalClassification.CURRENT_POSSIBLE: 2,
        FactTemporalClassification.CONFLICTING_UNRESOLVED: 3,
        FactTemporalClassification.UNKNOWN_TIME: 4,
        FactTemporalClassification.TENTATIVE: 5,
        FactTemporalClassification.FUTURE: 6,
        FactTemporalClassification.RETRACTED: 7,
    },
}


@dataclass(frozen=True)
class TemporalAssessment:
    """Result of classifying a single fact against a RetrievalQuery's temporal context."""

    classification: FactTemporalClassification
    comparison: TemporalComparison | None
    temporal_score: float
    include_in_confirmed: bool
    ongoing_without_start: bool = False


def make_as_of_envelope(query: RetrievalQuery) -> TemporalEnvelope:
    """Represent ``query.as_of`` as a zero-width exact point ``TemporalEnvelope``."""
    iso_str = query.as_of.isoformat()
    return TemporalEnvelope(
        start_earliest=query.as_of,
        start_latest=query.as_of,
        end_earliest=query.as_of,
        end_latest=query.as_of,
        start_precision=TemporalPrecision.EXACT,
        end_precision=TemporalPrecision.EXACT,
        start_raw=iso_str,
        end_raw=iso_str,
        start_covers_full_unit=False,
        end_covers_full_unit=False,
        is_open_ended=False,
    )


def tokenize_searchable_text(text: str) -> frozenset[str]:
    """Tokenize free text and snake_case identifiers into lowercase normalized terms."""
    normalized = _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", text)).casefold()
    tokens: set[str] = set()
    for raw_token in _TOKEN_RE.findall(normalized):
        tokens.add(raw_token)
        if "_" in raw_token:
            for part in raw_token.split("_"):
                if part:
                    tokens.add(part)
    return frozenset(tokens)


def collect_fact_lexical_tokens(fact: ExtractedFact, memory: MemoryRecord) -> frozenset[str]:
    """Collect normalized searchable tokens across fact fields and owning memory text."""
    parts = [
        fact.subject,
        fact.predicate,
        fact.value,
        memory.original_text,
    ]
    if fact.evidence is not None:
        parts.append(fact.evidence)
    tokens: set[str] = set()
    for part in parts:
        tokens.update(tokenize_searchable_text(part))
    return frozenset(tokens)


def conflict_loser_actions(
    fact_id: UUID,
    conflicts: Iterable[ConflictRecord],
) -> frozenset[ResolutionAction]:
    """Return all terminal resolution actions marking ``fact_id`` as a conflict loser."""
    actions: set[ResolutionAction] = set()
    for conflict in conflicts:
        if conflict.status is ConflictStatus.OPEN or conflict.decision is None:
            continue
        decision = conflict.decision
        action = decision.action

        if action in {
            ResolutionAction.SUPERSEDE_EXISTING,
            ResolutionAction.EXPIRE_EXISTING,
        }:
            if decision.winning_fact_id is not None and fact_id == decision.winning_fact_id:
                continue
            if decision.affected_fact_ids:
                if fact_id in decision.affected_fact_ids:
                    actions.add(action)
            elif decision.winning_fact_id is not None:
                if fact_id in {
                    conflict.existing_fact.fact_id,
                    conflict.incoming_fact.fact_id,
                }:
                    actions.add(action)
            elif fact_id == conflict.existing_fact.fact_id:
                actions.add(action)

        elif action is ResolutionAction.RETRACT_EXISTING:
            if decision.affected_fact_ids:
                if fact_id in decision.affected_fact_ids and fact_id != decision.winning_fact_id:
                    actions.add(action)
            elif fact_id == conflict.existing_fact.fact_id:
                actions.add(action)

        elif action is ResolutionAction.RETRACT_INCOMING:
            if decision.affected_fact_ids:
                if fact_id in decision.affected_fact_ids and fact_id != decision.winning_fact_id:
                    actions.add(action)
            elif fact_id == conflict.incoming_fact.fact_id:
                actions.add(action)

    return frozenset(actions)


def is_resolved_conflict_loser(
    fact_id: UUID,
    conflicts: Iterable[ConflictRecord],
) -> bool:
    """Return True iff a terminal ResolutionDecision explicitly marks ``fact_id`` a loser.

    Strictly follows Stage 6 decision semantics:
    - ``SUPERSEDE_EXISTING`` and ``EXPIRE_EXISTING``: non-winning endpoint /
      ``affected_fact_ids`` entry (or ``existing_fact``).
    - ``RETRACT_EXISTING`` / ``RETRACT_INCOMING``: retracted target fact.
    - ``KEEP_BOTH``, ``MERGE_DUPLICATE``, ``NO_ACTION``, ``MARK_CONFLICTING``:
      never produce a loser.
    """
    return bool(conflict_loser_actions(fact_id, conflicts))


def classify_fact_temporally(
    fact: ExtractedFact,
    query: RetrievalQuery,
    *,
    has_open_conflict: bool,
    temporal_service: TemporalIntervalService,
    is_loser: bool = False,
    loser_actions: frozenset[ResolutionAction] = frozenset(),
) -> TemporalAssessment:
    """Classify a fact temporally and lifecycle-wise against ``query``."""
    fact_env = temporal_service.to_envelope(fact)
    as_of_env = make_as_of_envelope(query)
    as_of_cmp = temporal_service.compare_detailed(fact_env, as_of_env)

    if fact.status is FactStatus.RETRACTED:
        target_cmp = (
            temporal_service.compare_detailed(fact_env, query.temporal_constraint.target_envelope)
            if (
                query.temporal_intent is TemporalIntent.POINT_OR_RANGE
                and query.temporal_constraint is not None
                and query.temporal_constraint.target_envelope is not None
            )
            else as_of_cmp
        )
        return TemporalAssessment(
            classification=FactTemporalClassification.RETRACTED,
            comparison=target_cmp,
            temporal_score=0.0,
            include_in_confirmed=False,
        )

    is_conflicting = has_open_conflict or fact.status is FactStatus.CONFLICTING
    is_superseded_loser = (
        fact.status is FactStatus.SUPERSEDED
        or ResolutionAction.SUPERSEDE_EXISTING in loser_actions
        or (
            is_loser
            and ResolutionAction.EXPIRE_EXISTING not in loser_actions
            and fact.status is not FactStatus.EXPIRED
        )
    )
    is_expired_or_ended_loser = (
        fact.status is FactStatus.EXPIRED
        or ResolutionAction.EXPIRE_EXISTING in loser_actions
    )

    if query.temporal_intent is TemporalIntent.POINT_OR_RANGE:
        return _classify_point_or_range(
            fact=fact,
            fact_env=fact_env,
            query=query,
            as_of_cmp=as_of_cmp,
            is_conflicting=is_conflicting,
            is_superseded_loser=is_superseded_loser,
            temporal_service=temporal_service,
        )

    if query.temporal_intent is TemporalIntent.HISTORICAL:
        return _classify_historical(
            fact=fact,
            fact_env=fact_env,
            as_of_cmp=as_of_cmp,
            is_conflicting=is_conflicting,
            is_superseded_loser=is_superseded_loser,
            is_expired_or_ended_loser=is_expired_or_ended_loser,
        )

    return _classify_current_or_any(
        fact=fact,
        fact_env=fact_env,
        query_intent=query.temporal_intent,
        as_of_cmp=as_of_cmp,
        is_conflicting=is_conflicting,
        is_superseded_loser=is_superseded_loser,
        is_expired_or_ended_loser=is_expired_or_ended_loser,
    )


def _classify_point_or_range(
    *,
    fact: ExtractedFact,
    fact_env: TemporalEnvelope,
    query: RetrievalQuery,
    as_of_cmp: TemporalComparison,
    is_conflicting: bool,
    is_superseded_loser: bool,
    temporal_service: TemporalIntervalService,
) -> TemporalAssessment:
    assert query.temporal_constraint is not None
    assert query.temporal_constraint.target_envelope is not None
    target_env = query.temporal_constraint.target_envelope
    target_cmp = temporal_service.compare_detailed(fact_env, target_env)

    if target_cmp.relation in {
        TemporalRelation.DISJOINT_BEFORE,
        TemporalRelation.DISJOINT_AFTER,
    }:
        return TemporalAssessment(
            classification=(
                FactTemporalClassification.FUTURE
                if as_of_cmp.relation is TemporalRelation.DISJOINT_AFTER
                else FactTemporalClassification.HISTORICAL
            ),
            comparison=target_cmp,
            temporal_score=0.0,
            include_in_confirmed=False,
        )

    if fact.status is FactStatus.TENTATIVE:
        return TemporalAssessment(
            classification=FactTemporalClassification.TENTATIVE,
            comparison=target_cmp,
            temporal_score=0.15 if target_cmp.relation is not TemporalRelation.UNKNOWN else 0.0,
            include_in_confirmed=True,
        )

    if is_conflicting:
        return TemporalAssessment(
            classification=FactTemporalClassification.CONFLICTING_UNRESOLVED,
            comparison=target_cmp,
            temporal_score=0.20 if target_cmp.relation is not TemporalRelation.UNKNOWN else 0.0,
            include_in_confirmed=True,
        )

    if target_cmp.relation is TemporalRelation.UNKNOWN:
        return TemporalAssessment(
            classification=FactTemporalClassification.UNKNOWN_TIME,
            comparison=target_cmp,
            temporal_score=0.0,
            include_in_confirmed=True,
        )

    # Known non-disjoint overlap (definite or possible/same coarse bucket).
    temporal_score = 1.0 if target_cmp.certainty is OverlapCertainty.DEFINITE else 0.12

    if is_superseded_loser or as_of_cmp.relation is TemporalRelation.DISJOINT_BEFORE:
        classification = FactTemporalClassification.HISTORICAL
    elif as_of_cmp.relation is TemporalRelation.DISJOINT_AFTER:
        classification = FactTemporalClassification.FUTURE
    elif (
        fact.status in {FactStatus.ACTIVE, FactStatus.EXPIRED}
        and as_of_cmp.relation is TemporalRelation.OVERLAPPING
        and as_of_cmp.certainty is OverlapCertainty.DEFINITE
    ):
        classification = FactTemporalClassification.CURRENT_ACTIVE
    else:
        classification = FactTemporalClassification.CURRENT_POSSIBLE

    return TemporalAssessment(
        classification=classification,
        comparison=target_cmp,
        temporal_score=temporal_score,
        include_in_confirmed=True,
    )


def _classify_historical(
    *,
    fact: ExtractedFact,
    fact_env: TemporalEnvelope,
    as_of_cmp: TemporalComparison,
    is_conflicting: bool,
    is_superseded_loser: bool,
    is_expired_or_ended_loser: bool,
) -> TemporalAssessment:
    if as_of_cmp.relation is TemporalRelation.DISJOINT_AFTER:
        return TemporalAssessment(
            classification=FactTemporalClassification.FUTURE,
            comparison=as_of_cmp,
            temporal_score=0.0,
            include_in_confirmed=False,
        )

    if fact.status is FactStatus.TENTATIVE:
        return TemporalAssessment(
            classification=FactTemporalClassification.TENTATIVE,
            comparison=as_of_cmp,
            temporal_score=0.15,
            include_in_confirmed=True,
        )

    ended_before_as_of = as_of_cmp.relation is TemporalRelation.DISJOINT_BEFORE
    still_valid_at_as_of = as_of_cmp.relation in {
        TemporalRelation.OVERLAPPING,
        TemporalRelation.SAME_COARSE_BUCKET,
    }
    historically_closed = is_superseded_loser or (
        (
            is_expired_or_ended_loser
            or (
                fact.is_ongoing is False
                and fact_env.start_precision is not TemporalPrecision.UNKNOWN
            )
        )
        and not still_valid_at_as_of
    )

    if is_conflicting:
        # Surface historical or ambiguous unresolved conflicts; exclude strictly future-only above.
        return TemporalAssessment(
            classification=FactTemporalClassification.CONFLICTING_UNRESOLVED,
            comparison=as_of_cmp,
            temporal_score=0.20,
            include_in_confirmed=True,
        )

    if ended_before_as_of:
        return TemporalAssessment(
            classification=FactTemporalClassification.HISTORICAL,
            comparison=as_of_cmp,
            temporal_score=1.0,
            include_in_confirmed=True,
        )

    if historically_closed:
        return TemporalAssessment(
            classification=FactTemporalClassification.HISTORICAL,
            comparison=as_of_cmp,
            temporal_score=0.70,
            include_in_confirmed=True,
        )

    if as_of_cmp.relation in {
        TemporalRelation.OVERLAPPING,
        TemporalRelation.SAME_COARSE_BUCKET,
    }:
        # Still ongoing/current at as_of: exclude from pure HISTORICAL answers.
        return TemporalAssessment(
            classification=FactTemporalClassification.CURRENT_ACTIVE,
            comparison=as_of_cmp,
            temporal_score=0.0,
            include_in_confirmed=False,
        )

    return TemporalAssessment(
        classification=FactTemporalClassification.UNKNOWN_TIME,
        comparison=as_of_cmp,
        temporal_score=0.0,
        include_in_confirmed=True,
    )


def _classify_current_or_any(
    *,
    fact: ExtractedFact,
    fact_env: TemporalEnvelope,
    query_intent: TemporalIntent,
    as_of_cmp: TemporalComparison,
    is_conflicting: bool,
    is_superseded_loser: bool,
    is_expired_or_ended_loser: bool,
) -> TemporalAssessment:
    if as_of_cmp.relation is TemporalRelation.DISJOINT_AFTER:
        return TemporalAssessment(
            classification=FactTemporalClassification.FUTURE,
            comparison=as_of_cmp,
            temporal_score=0.05 if query_intent is TemporalIntent.ANY else 0.0,
            include_in_confirmed=query_intent is TemporalIntent.ANY,
        )

    if as_of_cmp.relation is TemporalRelation.DISJOINT_BEFORE:
        return TemporalAssessment(
            classification=FactTemporalClassification.HISTORICAL,
            comparison=as_of_cmp,
            temporal_score=0.08,
            include_in_confirmed=True,
        )

    if fact.status is FactStatus.TENTATIVE:
        return TemporalAssessment(
            classification=FactTemporalClassification.TENTATIVE,
            comparison=as_of_cmp,
            temporal_score=0.10,
            include_in_confirmed=True,
        )

    if is_conflicting:
        return TemporalAssessment(
            classification=FactTemporalClassification.CONFLICTING_UNRESOLVED,
            comparison=as_of_cmp,
            temporal_score=0.20,
            include_in_confirmed=True,
        )

    if is_superseded_loser:
        return TemporalAssessment(
            classification=FactTemporalClassification.HISTORICAL,
            comparison=as_of_cmp,
            temporal_score=0.08,
            include_in_confirmed=True,
        )

    if fact.is_ongoing is True and fact_env.start_precision is TemporalPrecision.UNKNOWN:
        return TemporalAssessment(
            classification=FactTemporalClassification.CURRENT_POSSIBLE,
            comparison=as_of_cmp,
            temporal_score=0.15,
            include_in_confirmed=True,
            ongoing_without_start=True,
        )

    if as_of_cmp.relation is TemporalRelation.OVERLAPPING:
        if as_of_cmp.certainty is OverlapCertainty.DEFINITE:
            return TemporalAssessment(
                classification=FactTemporalClassification.CURRENT_ACTIVE,
                comparison=as_of_cmp,
                temporal_score=1.0,
                include_in_confirmed=True,
            )
        return TemporalAssessment(
            classification=FactTemporalClassification.CURRENT_POSSIBLE,
            comparison=as_of_cmp,
            temporal_score=0.15,
            include_in_confirmed=True,
        )

    if as_of_cmp.relation is TemporalRelation.SAME_COARSE_BUCKET:
        return TemporalAssessment(
            classification=FactTemporalClassification.CURRENT_POSSIBLE,
            comparison=as_of_cmp,
            temporal_score=0.15,
            include_in_confirmed=True,
        )

    if is_expired_or_ended_loser:
        return TemporalAssessment(
            classification=FactTemporalClassification.HISTORICAL,
            comparison=as_of_cmp,
            temporal_score=0.08,
            include_in_confirmed=True,
        )

    return TemporalAssessment(
        classification=FactTemporalClassification.UNKNOWN_TIME,
        comparison=as_of_cmp,
        temporal_score=0.0,
        include_in_confirmed=True,
    )


def compute_subject_score(fact: ExtractedFact, query: RetrievalQuery) -> float:
    """Compute normalized subject match score in ``[0.0, 1.0]``."""
    if not query.subject_hints:
        return 0.0
    fact_subject = normalize_subject_key(fact.subject)
    if fact_subject in query.subject_hints:
        return 1.0
    fact_tokens = tokenize_searchable_text(fact.subject)
    for hint in query.subject_hints:
        hint_tokens = tokenize_searchable_text(hint)
        if hint_tokens and (fact_tokens & hint_tokens):
            return 0.5
    return 0.0


def compute_predicate_score(
    fact: ExtractedFact,
    query: RetrievalQuery,
    *,
    predicate_registry: PredicateRegistry,
) -> float:
    """Compute normalized predicate match score in ``[0.0, 1.0]``, honoring aliases."""
    fact_pred_norm = normalize_predicate_key(fact.predicate)
    fact_canonical = predicate_registry.canonicalize(fact.predicate)

    if query.predicate_hints:
        if (
            fact_canonical in query.predicate_hints
            or fact_pred_norm in query.predicate_surface_keys
        ):
            return 1.0

        fact_parts = set(fact_pred_norm.split("_"))
        hint_parts: set[str] = set()
        for key in (*query.predicate_hints, *query.predicate_surface_keys):
            hint_parts.update(part for part in key.split("_") if part)
        if fact_parts and hint_parts:
            overlap = len(fact_parts & hint_parts)
            if overlap > 0:
                return min(0.7, overlap / max(len(fact_parts), len(hint_parts)))
        return 0.0

    # Unregistered/open query: allow predicate words matching lexical tokens to contribute.
    if query.lexical_tokens:
        fact_parts = {part for part in fact_pred_norm.split("_") if part}
        query_token_set = set(query.lexical_tokens)
        overlap = len(fact_parts & query_token_set)
        if overlap > 0:
            return min(0.8, overlap / len(fact_parts))
    return 0.0


def compute_lexical_score(
    fact: ExtractedFact,
    memory: MemoryRecord,
    query: RetrievalQuery,
) -> float:
    """Compute normalized lexical token recall in ``[0.0, 1.0]``."""
    if not query.lexical_tokens:
        return 0.0
    fact_tokens = collect_fact_lexical_tokens(fact, memory)
    matched = sum(1 for token in query.lexical_tokens if token in fact_tokens)
    return matched / len(query.lexical_tokens)


def compute_status_score(
    fact: ExtractedFact,
    assessment: TemporalAssessment,
    *,
    query_intent: TemporalIntent,
) -> float:
    """Compute normalized status reliability score in ``[0.0, 1.0]``."""
    cls = assessment.classification
    if cls is FactTemporalClassification.RETRACTED or fact.status is FactStatus.RETRACTED:
        return 0.0
    if cls is FactTemporalClassification.CONFLICTING_UNRESOLVED:
        return 0.10
    if cls is FactTemporalClassification.TENTATIVE or fact.status is FactStatus.TENTATIVE:
        return 0.15

    if query_intent in {TemporalIntent.HISTORICAL, TemporalIntent.POINT_OR_RANGE}:
        if fact.status in {FactStatus.ACTIVE, FactStatus.EXPIRED, FactStatus.SUPERSEDED}:
            if assessment.temporal_score >= 0.50 and cls in {
                FactTemporalClassification.HISTORICAL,
                FactTemporalClassification.CURRENT_ACTIVE,
                FactTemporalClassification.CURRENT_POSSIBLE,
            }:
                return 0.90
            return 0.40
        return 0.40

    # CURRENT / ANY queries
    if cls is FactTemporalClassification.CURRENT_ACTIVE:
        return 1.0
    if cls is FactTemporalClassification.CURRENT_POSSIBLE:
        return 0.40
    if cls is FactTemporalClassification.UNKNOWN_TIME:
        return 0.40
    if cls is FactTemporalClassification.HISTORICAL:
        return 0.35
    return 0.15


def compute_conflict_score(
    attached_conflicts: Iterable[ConflictRecord],
    *,
    has_open_conflict: bool,
    is_loser: bool,
) -> float:
    """Compute normalized conflict health score in ``[0.0, 1.0]``."""
    if has_open_conflict:
        return 0.0
    if is_loser:
        return 0.25
    # Check whether any conflict was explicitly resolved positively or none existed.
    _ = attached_conflicts
    return 1.0


def build_score_breakdown(
    *,
    fact: ExtractedFact,
    memory: MemoryRecord,
    query: RetrievalQuery,
    assessment: TemporalAssessment,
    attached_conflicts: tuple[ConflictRecord, ...],
    has_open_conflict: bool,
    is_loser: bool,
    predicate_registry: PredicateRegistry,
) -> ScoreBreakdown:
    """Construct the bounded ``ScoreBreakdown`` for a candidate fact."""
    return ScoreBreakdown(
        subject=compute_subject_score(fact, query),
        predicate=compute_predicate_score(fact, query, predicate_registry=predicate_registry),
        lexical=compute_lexical_score(fact, memory, query),
        temporal=assessment.temporal_score,
        status=compute_status_score(fact, assessment, query_intent=query.temporal_intent),
        conflict=compute_conflict_score(
            attached_conflicts,
            has_open_conflict=has_open_conflict,
            is_loser=is_loser,
        ),
        confidence_tie_breaker=fact.confidence,
    )


def _valid_time_sort_key(
    fact: ExtractedFact,
    *,
    temporal_service: TemporalIntervalService,
) -> tuple[int, float, int, float, str, str]:
    """Build deterministic sort key from valid-time bounds ONLY (never created_at)."""
    env = temporal_service.to_envelope(fact)
    has_start = env.start_earliest is not None
    start_ts = -env.start_earliest.timestamp() if env.start_earliest is not None else 0.0
    has_end = env.end_latest is not None
    end_ts = -env.end_latest.timestamp() if env.end_latest is not None else 0.0
    return (
        0 if has_start else 1,
        start_ts,
        0 if has_end else 1,
        end_ts,
        env.start_precision.value,
        env.end_precision.value,
    )


def ranking_sort_key(
    item: RetrievedFactItem,
    *,
    query_intent: TemporalIntent,
    temporal_service: TemporalIntervalService,
) -> tuple[Any, ...]:
    """Return Stage 6 deterministic ordering key for ``RetrievedFactItem``.

    Order:
    1. Descending rounded ``total_score``
    2. Classification priority aligned with ``query_intent``
    3. Descending ``confidence`` (secondary tie-breaker only)
    4. Valid-time temporal key (never ``created_at`` or row order)
    5. Canonical predicate
    6. Fact UUID string
    """
    priority_map = _CLASSIFICATION_PRIORITY[query_intent]
    return (
        -round(item.score.total_score, 6),
        priority_map[item.classification],
        -round(item.score.confidence_tie_breaker, 9),
        _valid_time_sort_key(item.fact, temporal_service=temporal_service),
        item.canonical_predicate,
        str(item.fact.id),
    )


def sort_retrieved_items(
    items: Iterable[RetrievedFactItem],
    *,
    query_intent: TemporalIntent,
    temporal_service: TemporalIntervalService | None = None,
) -> tuple[RetrievedFactItem, ...]:
    """Deterministically sort retrieved fact items using Stage 6 precedence."""
    service = temporal_service or TemporalIntervalService()
    return tuple(
        sorted(
            items,
            key=lambda item: ranking_sort_key(
                item,
                query_intent=query_intent,
                temporal_service=service,
            ),
        )
    )
