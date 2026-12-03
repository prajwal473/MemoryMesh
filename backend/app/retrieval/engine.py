"""Stage 6.2 read-only candidate retrieval, conflict expansion, and retrieval engine."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Protocol
from uuid import UUID

from app.conflict.detector import normalize_subject_key
from app.conflict.registry import (
    DEFAULT_PREDICATE_REGISTRY,
    PredicateRegistry,
    normalize_predicate_key,
)
from app.models.conflict import ConflictRecord, ConflictStatus
from app.models.memory import ExtractedFact, FactStatus, MemoryRecord
from app.retrieval.models import (
    FactTemporalClassification,
    RetrievalAnswerability,
    RetrievalQuery,
    RetrievalResult,
    RetrievalWarning,
    RetrievedConflictContext,
    RetrievedFactItem,
    TemporalIntent,
)
from app.retrieval.query_parser import parse_retrieval_query
from app.retrieval.ranking import (
    TemporalAssessment,
    build_score_breakdown,
    classify_fact_temporally,
    collect_fact_lexical_tokens,
    compute_lexical_score,
    compute_predicate_score,
    conflict_loser_actions,
    sort_retrieved_items,
    tokenize_searchable_text,
)
from app.temporal.intervals import TemporalIntervalService

if TYPE_CHECKING:
    from app.storage.repositories import UnitOfWork
    from app.storage.unit_of_work import SQLiteDatabase


@dataclass(frozen=True)
class RetrievedCandidateFact:
    """Hydrated candidate fact paired with its owning MemoryRecord and normalized keys."""

    fact: ExtractedFact
    memory: MemoryRecord
    canonical_predicate: str
    predicate_norm: str
    subject_norm: str


@dataclass(frozen=True)
class CandidateBundle:
    """Read-only candidate facts and associated conflicts returned by CandidateRetriever."""

    candidates: tuple[RetrievedCandidateFact, ...]
    conflicts_by_fact_id: dict[UUID, tuple[ConflictRecord, ...]]
    all_facts_by_id: dict[UUID, RetrievedCandidateFact]
    total_facts_inspected: int


class CandidateRetriever(Protocol):
    """Read-only abstraction for loading query-relevant facts and conflict context."""

    def retrieve_candidates(
        self,
        query: RetrievalQuery,
        *,
        predicate_registry: PredicateRegistry,
    ) -> CandidateBundle:
        """Retrieve candidate facts, owning memories, and relevant conflicts without mutation."""


def _make_candidate_fact(
    memory: MemoryRecord,
    fact: ExtractedFact,
    *,
    predicate_registry: PredicateRegistry,
) -> RetrievedCandidateFact:
    return RetrievedCandidateFact(
        fact=fact,
        memory=memory,
        canonical_predicate=predicate_registry.canonicalize(fact.predicate),
        predicate_norm=normalize_predicate_key(fact.predicate),
        subject_norm=normalize_subject_key(fact.subject),
    )


def _matches_subject_hint(
    candidate: RetrievedCandidateFact,
    query: RetrievalQuery,
) -> bool:
    if not query.subject_hints:
        return True
    if candidate.subject_norm in query.subject_hints:
        return True
    subject_tokens = tokenize_searchable_text(candidate.fact.subject)
    return any(
        bool(subject_tokens & tokenize_searchable_text(hint))
        for hint in query.subject_hints
    )


def _matches_predicate_hint(
    candidate: RetrievedCandidateFact,
    query: RetrievalQuery,
) -> bool:
    if not query.predicate_hints:
        return False
    return (
        candidate.canonical_predicate in query.predicate_hints
        or candidate.predicate_norm in query.predicate_surface_keys
    )


def _has_non_subject_lexical_match(
    candidate: RetrievedCandidateFact,
    query: RetrievalQuery,
) -> bool:
    """Return True when a query lexical token outside ``subject_hints`` matches fact text."""
    subject_tokens: set[str] = set()
    for hint in query.subject_hints:
        subject_tokens.update(tokenize_searchable_text(hint))
    non_subject_tokens = {
        tok for tok in query.lexical_tokens if tok not in subject_tokens
    }
    if not non_subject_tokens:
        return False
    return bool(
        non_subject_tokens & collect_fact_lexical_tokens(candidate.fact, candidate.memory)
    )


def _is_candidate_match(
    candidate: RetrievedCandidateFact,
    query: RetrievalQuery,
    *,
    predicate_registry: PredicateRegistry,
    allow_lexical_cross_subject: bool = False,
) -> bool:
    """Determine deterministically whether a fact is relevant to ``query``."""
    subj_match = _matches_subject_hint(candidate, query)
    pred_exact = _matches_predicate_hint(candidate, query)
    pred_partial = (
        compute_predicate_score(
            candidate.fact,
            query,
            predicate_registry=predicate_registry,
        )
        > 0.0
    )
    lex_score = compute_lexical_score(candidate.fact, candidate.memory, query)

    if query.subject_hints:
        if subj_match:
            if query.predicate_hints:
                return (
                    pred_exact
                    or pred_partial
                    or _has_non_subject_lexical_match(candidate, query)
                )
            return pred_partial or lex_score > 0.0 or not query.lexical_tokens

        if allow_lexical_cross_subject and not query.predicate_hints and lex_score > 0.0:
            # Allow explicit entity mentions in lexical_tokens to override implicit "user".
            subject_tokens = tokenize_searchable_text(candidate.fact.subject)
            return bool(subject_tokens & set(query.lexical_tokens))
        return False

    if query.predicate_hints:
        return pred_exact or pred_partial or lex_score > 0.0

    return lex_score > 0.0


def _index_memory_facts(
    memory: MemoryRecord,
    facts_by_id: dict[UUID, RetrievedCandidateFact],
    *,
    predicate_registry: PredicateRegistry,
) -> None:
    for fact in memory.extracted_facts:
        facts_by_id.setdefault(
            fact.id,
            _make_candidate_fact(memory, fact, predicate_registry=predicate_registry),
        )


def _open_conflict_matches_query(
    conflict: ConflictRecord,
    query: RetrievalQuery,
    *,
    predicate_registry: PredicateRegistry,
) -> bool:
    """Check whether an OPEN conflict's subject/predicate aligns with ``query``."""
    conflict_subj = normalize_subject_key(conflict.subject)
    conflict_pred_norm = normalize_predicate_key(conflict.predicate)
    conflict_canon = predicate_registry.canonicalize(conflict.predicate)

    if query.subject_hints:
        subj_ok = conflict_subj in query.subject_hints or any(
            bool(
                tokenize_searchable_text(conflict.subject)
                & tokenize_searchable_text(hint)
            )
            for hint in query.subject_hints
        )
        if not subj_ok:
            return False

    if query.predicate_hints:
        return (
            conflict_canon in query.predicate_hints
            or conflict_pred_norm in query.predicate_surface_keys
        )

    snapshot_tokens = tokenize_searchable_text(
        f"{conflict.subject} {conflict.predicate} "
        f"{conflict.existing_fact.value} {conflict.incoming_fact.value} "
        f"{conflict.existing_fact.evidence} {conflict.incoming_fact.evidence}"
    )
    return bool(snapshot_tokens & set(query.lexical_tokens))


class SQLiteCandidateRetriever:
    """Read-only CandidateRetriever backed by UnitOfWork and Stage 5 repositories."""

    def __init__(
        self,
        *,
        database: "SQLiteDatabase | None" = None,
        unit_of_work_factory: "Callable[[], UnitOfWork] | None" = None,
    ) -> None:
        if database is not None and unit_of_work_factory is not None:
            raise ValueError(
                "Pass either database or unit_of_work_factory, not both."
            )
        if database is not None:
            self._uow_factory = database.unit_of_work
        elif unit_of_work_factory is not None:
            self._uow_factory = unit_of_work_factory
        else:
            from app.storage.unit_of_work import SQLiteDatabase

            self._uow_factory = SQLiteDatabase().unit_of_work

    def retrieve_candidates(
        self,
        query: RetrievalQuery,
        *,
        predicate_registry: PredicateRegistry = DEFAULT_PREDICATE_REGISTRY,
    ) -> CandidateBundle:
        """Load candidate facts and relevant conflicts inside a strictly read-only UoW."""
        with self._uow_factory() as uow:
            memories_by_id: dict[UUID, MemoryRecord] = {}
            all_facts_by_id: dict[UUID, RetrievedCandidateFact] = {}
            candidates_by_id: dict[UUID, RetrievedCandidateFact] = {}
            inspected_fact_ids: set[UUID] = set()

            loaded_memories: list[MemoryRecord]
            fallback_used = False

            if query.subject_hints:
                loaded_memories = uow.memories.list_by_subjects(query.subject_hints)
                for memory in loaded_memories:
                    memories_by_id[memory.id] = memory
                    _index_memory_facts(
                        memory, all_facts_by_id, predicate_registry=predicate_registry
                    )
                    for fact in memory.extracted_facts:
                        inspected_fact_ids.add(fact.id)
                        cand = all_facts_by_id[fact.id]
                        if _is_candidate_match(
                            cand,
                            query,
                            predicate_registry=predicate_registry,
                        ):
                            candidates_by_id[fact.id] = cand

                if not candidates_by_id:
                    fallback_used = True
                    loaded_memories = uow.memories.list_memories()
            else:
                fallback_used = True
                loaded_memories = uow.memories.list_memories()

            if fallback_used:
                for memory in loaded_memories:
                    memories_by_id[memory.id] = memory
                    _index_memory_facts(
                        memory, all_facts_by_id, predicate_registry=predicate_registry
                    )
                    for fact in memory.extracted_facts:
                        inspected_fact_ids.add(fact.id)
                        cand = all_facts_by_id[fact.id]
                        if _is_candidate_match(
                            cand,
                            query,
                            predicate_registry=predicate_registry,
                            allow_lexical_cross_subject=True,
                        ):
                            candidates_by_id[fact.id] = cand

            # Retrieve all conflicts touching loaded candidate memories plus any relevant OPEN conflicts.
            relevant_conflicts_by_id: dict[UUID, ConflictRecord] = {}
            open_conflicts = uow.conflicts.list_by_status(ConflictStatus.OPEN)

            for conflict in open_conflicts:
                touches_candidate = (
                    conflict.existing_fact.fact_id in candidates_by_id
                    or conflict.incoming_fact.fact_id in candidates_by_id
                )
                if touches_candidate or _open_conflict_matches_query(
                    conflict,
                    query,
                    predicate_registry=predicate_registry,
                ):
                    relevant_conflicts_by_id[conflict.id] = conflict

            if memories_by_id:
                for conflict in uow.conflicts.list_by_memories(tuple(memories_by_id)):
                    if (
                        conflict.existing_fact.fact_id in candidates_by_id
                        or conflict.incoming_fact.fact_id in candidates_by_id
                    ):
                        relevant_conflicts_by_id[conflict.id] = conflict

            # Ensure both endpoints of every relevant conflict are hydrated in all_facts_by_id.
            missing_mem_ids: set[UUID] = set()
            for conflict in relevant_conflicts_by_id.values():
                for ref in (conflict.existing_fact, conflict.incoming_fact):
                    if ref.memory_id not in memories_by_id:
                        missing_mem_ids.add(ref.memory_id)

            for mem_id in sorted(missing_mem_ids, key=str):
                extra_memory = uow.memories.get_by_id(mem_id)
                if extra_memory is not None:
                    memories_by_id[extra_memory.id] = extra_memory
                    _index_memory_facts(
                        extra_memory,
                        all_facts_by_id,
                        predicate_registry=predicate_registry,
                    )

            conflicts_by_fact: dict[UUID, list[ConflictRecord]] = {}
            for conflict in relevant_conflicts_by_id.values():
                conflicts_by_fact.setdefault(conflict.existing_fact.fact_id, []).append(
                    conflict
                )
                conflicts_by_fact.setdefault(conflict.incoming_fact.fact_id, []).append(
                    conflict
                )

            frozen_conflicts_by_fact = {
                fact_id: tuple(
                    sorted(items, key=lambda c: (c.detected_at, str(c.id)))
                )
                for fact_id, items in conflicts_by_fact.items()
            }

            ordered_candidates = tuple(
                candidates_by_id[fid]
                for fid in sorted(candidates_by_id, key=str)
            )
            return CandidateBundle(
                candidates=ordered_candidates,
                conflicts_by_fact_id=frozen_conflicts_by_fact,
                all_facts_by_id=all_facts_by_id,
                total_facts_inspected=len(inspected_fact_ids),
            )


def _merge_conflict_ids(
    existing: tuple[UUID, ...],
    extra: tuple[UUID, ...],
) -> tuple[UUID, ...]:
    return tuple(dict.fromkeys([*existing, *extra]))


def _determine_answerability(
    query: RetrievalQuery,
    *,
    facts: tuple[RetrievedFactItem, ...],
    conflicts: tuple[RetrievedConflictContext, ...],
) -> RetrievalAnswerability:
    """Determine RetrievalAnswerability following strict Stage 6 Section 8 precedence."""
    if any(ctx.conflict.status is ConflictStatus.OPEN for ctx in conflicts):
        return RetrievalAnswerability.UNRESOLVED_CONTRADICTION

    if query.temporal_intent is TemporalIntent.CURRENT:
        if any(
            item.classification is FactTemporalClassification.CURRENT_ACTIVE
            for item in facts
        ):
            return RetrievalAnswerability.SUPPORTED_CURRENT
        if any(
            item.classification is FactTemporalClassification.CURRENT_POSSIBLE
            for item in facts
        ):
            return RetrievalAnswerability.POSSIBLE_CURRENT
        return RetrievalAnswerability.INSUFFICIENT_EVIDENCE

    if query.temporal_intent in {
        TemporalIntent.HISTORICAL,
        TemporalIntent.POINT_OR_RANGE,
    }:
        if any(
            item.fact.status is not FactStatus.TENTATIVE
            and item.classification
            in {
                FactTemporalClassification.HISTORICAL,
                FactTemporalClassification.CURRENT_ACTIVE,
                FactTemporalClassification.CURRENT_POSSIBLE,
            }
            for item in facts
        ):
            return RetrievalAnswerability.SUPPORTED_HISTORICAL
        return RetrievalAnswerability.INSUFFICIENT_EVIDENCE

    # TemporalIntent.ANY precedence: definite current -> possible current -> historical.
    if any(
        item.classification is FactTemporalClassification.CURRENT_ACTIVE
        for item in facts
    ):
        return RetrievalAnswerability.SUPPORTED_CURRENT
    if any(
        item.classification is FactTemporalClassification.CURRENT_POSSIBLE
        for item in facts
    ):
        return RetrievalAnswerability.POSSIBLE_CURRENT
    if any(
        item.classification is FactTemporalClassification.HISTORICAL
        for item in facts
    ):
        return RetrievalAnswerability.SUPPORTED_HISTORICAL
    return RetrievalAnswerability.INSUFFICIENT_EVIDENCE


class MemoryRetrievalService:
    """Stateless, read-only Stage 6.2 retrieval coordinator for persisted MemoryMesh facts."""

    def __init__(
        self,
        *,
        retriever: CandidateRetriever | None = None,
        database: "SQLiteDatabase | None" = None,
        unit_of_work_factory: "Callable[[], UnitOfWork] | None" = None,
        temporal_service: TemporalIntervalService | None = None,
        predicate_registry: PredicateRegistry = DEFAULT_PREDICATE_REGISTRY,
    ) -> None:
        if retriever is not None and (
            database is not None or unit_of_work_factory is not None
        ):
            raise ValueError(
                "Pass either retriever or database/unit_of_work_factory, not both."
            )
        self._retriever: CandidateRetriever = (
            retriever
            if retriever is not None
            else SQLiteCandidateRetriever(
                database=database,
                unit_of_work_factory=unit_of_work_factory,
            )
        )
        self._temporal_service = temporal_service or TemporalIntervalService()
        self._predicate_registry = predicate_registry

    def retrieve_text(
        self,
        query_text: str,
        *,
        as_of: datetime | None = None,
        subject: str | None = None,
        predicate: str | None = None,
        limit: int = 10,
        include_retracted_audit: bool = False,
    ) -> RetrievalResult:
        """Parse a natural-language query deterministically and run ``retrieve``."""
        parsed = parse_retrieval_query(
            query_text,
            as_of=as_of,
            subject=subject,
            predicate=predicate,
            limit=limit,
            include_retracted_audit=include_retracted_audit,
            predicate_registry=self._predicate_registry,
        )
        return self.retrieve(parsed)

    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        """Retrieve, classify, rank, expand OPEN conflicts, and assess answerability."""
        if not isinstance(query, RetrievalQuery):
            raise TypeError("query must be a RetrievalQuery instance.")

        bundle = self._retriever.retrieve_candidates(
            query,
            predicate_registry=self._predicate_registry,
        )

        confirmed_pool: dict[UUID, RetrievedFactItem] = {}
        retracted_pool: dict[UUID, RetrievedFactItem] = {}
        assessments_by_id: dict[UUID, TemporalAssessment] = {}
        retracted_open_conflicts: dict[UUID, ConflictRecord] = {}

        for cand in bundle.candidates:
            attached = bundle.conflicts_by_fact_id.get(cand.fact.id, ())
            has_open = any(c.status is ConflictStatus.OPEN for c in attached)
            item, assessment = self._build_item(
                cand=cand,
                query=query,
                attached=attached,
                has_open=has_open,
            )
            assessments_by_id[cand.fact.id] = assessment

            if cand.fact.status is FactStatus.RETRACTED:
                for conflict in attached:
                    if conflict.status is ConflictStatus.OPEN:
                        retracted_open_conflicts[conflict.id] = conflict
                if query.include_retracted_audit:
                    retracted_pool[cand.fact.id] = item
                continue

            if assessment.include_in_confirmed:
                confirmed_pool[cand.fact.id] = item

        # Step 1: Deterministic seed ranking bounded to query.limit.
        sorted_confirmed = sort_retrieved_items(
            confirmed_pool.values(),
            query_intent=query.temporal_intent,
            temporal_service=self._temporal_service,
        )
        seed_items = sorted_confirmed[: query.limit]
        final_facts_by_id: dict[UUID, RetrievedFactItem] = {
            item.fact.id: item for item in seed_items
        }

        # Step 2: Atomic expansion of relevant OPEN conflicts touching seeds (or retracted matches).
        conflicts_to_expand: dict[UUID, ConflictRecord] = dict(retracted_open_conflicts)
        for seed in seed_items:
            for conflict in bundle.conflicts_by_fact_id.get(seed.fact.id, ()):
                if conflict.status is ConflictStatus.OPEN:
                    conflicts_to_expand[conflict.id] = conflict

        # Include OPEN conflicts aligned with query predicates/tokens when confirmed seeds are
        # empty, unless all assessed endpoints were excluded temporally as non-matching/disjoint.
        if not seed_items:
            for conflict_list in bundle.conflicts_by_fact_id.values():
                for conflict in conflict_list:
                    if conflict.status is not ConflictStatus.OPEN:
                        continue
                    endpoint_ids = (
                        conflict.existing_fact.fact_id,
                        conflict.incoming_fact.fact_id,
                    )
                    if any(
                        (assess := assessments_by_id.get(eid)) is None
                        or assess.include_in_confirmed
                        or assess.classification is FactTemporalClassification.RETRACTED
                        for eid in endpoint_ids
                    ):
                        conflicts_to_expand[conflict.id] = conflict

        for conflict in conflicts_to_expand.values():
            for endpoint_id in (
                conflict.existing_fact.fact_id,
                conflict.incoming_fact.fact_id,
            ):
                partner_cand = bundle.all_facts_by_id.get(endpoint_id)
                if partner_cand is None:
                    continue

                partner_attached = bundle.conflicts_by_fact_id.get(
                    endpoint_id, (conflict,)
                )
                if conflict not in partner_attached:
                    partner_attached = (*partner_attached, conflict)

                if partner_cand.fact.status is FactStatus.RETRACTED:
                    existing_ret = retracted_pool.get(endpoint_id)
                    if existing_ret is None:
                        item, assessment = self._build_item(
                            cand=partner_cand,
                            query=query,
                            attached=partner_attached,
                            has_open=True,
                            force_contradiction_participant=True,
                        )
                        assessments_by_id[endpoint_id] = assessment
                        retracted_pool[endpoint_id] = item
                    else:
                        retracted_pool[endpoint_id] = existing_ret.model_copy(
                            update={
                                "is_contradiction_participant": True,
                                "conflict_ids": _merge_conflict_ids(
                                    existing_ret.conflict_ids, (conflict.id,)
                                ),
                            }
                        )
                    final_facts_by_id.pop(endpoint_id, None)
                    continue

                existing_conf = final_facts_by_id.get(endpoint_id)
                if existing_conf is None:
                    item, assessment = self._build_item(
                        cand=partner_cand,
                        query=query,
                        attached=partner_attached,
                        has_open=True,
                        force_contradiction_participant=True,
                    )
                    assessments_by_id[endpoint_id] = assessment
                    final_facts_by_id[endpoint_id] = item
                else:
                    final_facts_by_id[endpoint_id] = existing_conf.model_copy(
                        update={
                            "classification": FactTemporalClassification.CONFLICTING_UNRESOLVED,
                            "is_contradiction_participant": True,
                            "conflict_ids": _merge_conflict_ids(
                                existing_conf.conflict_ids, (conflict.id,)
                            ),
                        }
                    )

        final_facts = sort_retrieved_items(
            final_facts_by_id.values(),
            query_intent=query.temporal_intent,
            temporal_service=self._temporal_service,
        )
        final_retracted = sort_retrieved_items(
            retracted_pool.values(),
            query_intent=query.temporal_intent,
            temporal_service=self._temporal_service,
        )

        visible_fact_ids = set(final_facts_by_id) | set(retracted_pool)
        visible_conflicts: dict[UUID, ConflictRecord] = dict(conflicts_to_expand)
        for fid in visible_fact_ids:
            for conflict in bundle.conflicts_by_fact_id.get(fid, ()):
                if conflict.id in conflicts_to_expand or (
                    conflict.existing_fact.fact_id in visible_fact_ids
                    or conflict.incoming_fact.fact_id in visible_fact_ids
                ):
                    visible_conflicts[conflict.id] = conflict

        ordered_conflicts = tuple(
            RetrievedConflictContext(
                conflict=conflict,
                involved_in_top_results=(
                    conflict.existing_fact.fact_id in visible_fact_ids
                    or conflict.incoming_fact.fact_id in visible_fact_ids
                ),
            )
            for conflict in sorted(
                visible_conflicts.values(),
                key=lambda c: (0 if c.status is ConflictStatus.OPEN else 1, str(c.id)),
            )
        )

        warnings = _build_warnings(
            final_facts=final_facts,
            final_retracted=final_retracted,
            final_conflicts=ordered_conflicts,
            assessments_by_id=assessments_by_id,
        )
        answerability = _determine_answerability(
            query,
            facts=final_facts,
            conflicts=ordered_conflicts,
        )

        return RetrievalResult(
            query=query,
            answerability=answerability,
            facts=final_facts,
            retracted_facts=final_retracted,
            conflicts=ordered_conflicts,
            warnings=warnings,
            total_candidates_evaluated=bundle.total_facts_inspected,
        )

    def _build_item(
        self,
        *,
        cand: RetrievedCandidateFact,
        query: RetrievalQuery,
        attached: tuple[ConflictRecord, ...],
        has_open: bool,
        force_contradiction_participant: bool = False,
    ) -> tuple[RetrievedFactItem, TemporalAssessment]:
        loser_actions = conflict_loser_actions(cand.fact.id, attached)
        is_loser = bool(loser_actions)
        assessment = classify_fact_temporally(
            cand.fact,
            query,
            has_open_conflict=has_open,
            temporal_service=self._temporal_service,
            is_loser=is_loser,
            loser_actions=loser_actions,
        )
        score = build_score_breakdown(
            fact=cand.fact,
            memory=cand.memory,
            query=query,
            assessment=assessment,
            attached_conflicts=attached,
            has_open_conflict=has_open,
            is_loser=is_loser,
            predicate_registry=self._predicate_registry,
        )
        classification = assessment.classification
        if (
            force_contradiction_participant
            and cand.fact.status is not FactStatus.RETRACTED
        ):
            classification = FactTemporalClassification.CONFLICTING_UNRESOLVED

        item = RetrievedFactItem(
            fact=cand.fact,
            memory_id=cand.memory.id,
            memory_original_text=cand.memory.original_text,
            memory_created_at=cand.memory.created_at,
            memory_source=cand.memory.source,
            canonical_predicate=cand.canonical_predicate,
            classification=classification,
            temporal_comparison=assessment.comparison,
            conflict_ids=tuple(c.id for c in attached),
            is_contradiction_participant=(
                force_contradiction_participant
                or any(c.status is ConflictStatus.OPEN for c in attached)
            ),
            is_resolved_loser=is_loser,
            score=score,
        )
        return item, assessment


def _build_warnings(
    *,
    final_facts: tuple[RetrievedFactItem, ...],
    final_retracted: tuple[RetrievedFactItem, ...],
    final_conflicts: tuple[RetrievedConflictContext, ...],
    assessments_by_id: dict[UUID, TemporalAssessment],
) -> tuple[RetrievalWarning, ...]:
    warnings: list[RetrievalWarning] = []

    ongoing_no_start_ids = tuple(
        item.fact.id
        for item in final_facts
        if (
            (assess := assessments_by_id.get(item.fact.id)) is not None
            and assess.ongoing_without_start
        )
    )
    if ongoing_no_start_ids:
        warnings.append(
            RetrievalWarning(
                code="ongoing_without_start_bound",
                message=(
                    "One or more ongoing facts lack an explicit start boundary and "
                    "were classified as possible current support."
                ),
                related_fact_ids=ongoing_no_start_ids,
            )
        )

    open_conflict_ids = tuple(
        ctx.conflict.id
        for ctx in final_conflicts
        if ctx.conflict.status is ConflictStatus.OPEN
    )
    if open_conflict_ids:
        warnings.append(
            RetrievalWarning(
                code="open_conflicts_present",
                message="Unresolved OPEN conflicts affect the retrieved facts.",
                related_conflict_ids=open_conflict_ids,
            )
        )

    if final_retracted:
        warnings.append(
            RetrievalWarning(
                code="retracted_evidence_excluded_from_confirmed_facts",
                message=(
                    "Retracted facts were retained only in retracted_facts and "
                    "excluded from confirmed facts."
                ),
                related_fact_ids=tuple(item.fact.id for item in final_retracted),
            )
        )

    return tuple(warnings)
