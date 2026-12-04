"""Stage 7.1 deterministic EvidencePreparer bridging Stage 6 RetrievalResults to EvidenceBundle."""

from collections.abc import Sequence
from datetime import datetime
from uuid import UUID

from app.intelligence.models import (
    CLASSIFICATION_TO_EVIDENCE_ROLE,
    EvidenceBundle,
    EvidenceConflictEntry,
    EvidenceConflictParticipant,
    EvidenceFactEntry,
    EvidenceRole,
    QuestionPlan,
    SubQueryEvidence,
    SupportLevel,
    UntrustedMemoryText,
    compute_bundle_support_level,
)
from app.models.conflict import ConflictRecord, ConflictStatus, FactReference
from app.models.memory import (
    ClaimIntent,
    ExtractedFact,
    FactStatus,
    TemporalBound,
    TemporalPrecision,
)
from app.retrieval.models import (
    FactTemporalClassification,
    RetrievalAnswerability,
    RetrievalResult,
    RetrievalWarning,
    RetrievedConflictContext,
    RetrievedFactItem,
)

# Conservative classification precedence when the same non-retracted fact appears across
# multiple subqueries: unresolved conflict, tentative, and uncertain classifications always
# take precedence over more certain/confirmed classifications so uncertainty is never masked.
_CONSERVATIVE_CLASSIFICATION_PRIORITY: dict[FactTemporalClassification, int] = {
    FactTemporalClassification.RETRACTED: 0,
    FactTemporalClassification.CONFLICTING_UNRESOLVED: 1,
    FactTemporalClassification.TENTATIVE: 2,
    FactTemporalClassification.UNKNOWN_TIME: 3,
    FactTemporalClassification.CURRENT_POSSIBLE: 4,
    FactTemporalClassification.FUTURE: 5,
    FactTemporalClassification.HISTORICAL: 6,
    FactTemporalClassification.CURRENT_ACTIVE: 7,
}


def _conservative_merge_key(entry: EvidenceFactEntry) -> tuple[int, int]:
    if entry.role is EvidenceRole.RETRACTED_AUDIT:
        tier = 0
    elif entry.role is EvidenceRole.CONFLICTING_UNRESOLVED:
        tier = 1
    elif entry.is_contradiction_participant:
        tier = 2
    else:
        tier = 3
    return (tier, _CONSERVATIVE_CLASSIFICATION_PRIORITY[entry.classification])


def compute_subquery_support_level(result: RetrievalResult) -> SupportLevel:
    """Map Stage 6 ``RetrievalAnswerability`` of one subquery to ``SupportLevel``."""
    ans = result.answerability
    if ans is RetrievalAnswerability.UNRESOLVED_CONTRADICTION:
        return SupportLevel.UNRESOLVED_CONFLICT
    if ans in {
        RetrievalAnswerability.SUPPORTED_CURRENT,
        RetrievalAnswerability.SUPPORTED_HISTORICAL,
    }:
        return SupportLevel.SUPPORTED
    if ans is RetrievalAnswerability.POSSIBLE_CURRENT:
        return SupportLevel.PARTIALLY_SUPPORTED
    return SupportLevel.UNSUPPORTED


def aggregate_support_level(levels: Sequence[SupportLevel]) -> SupportLevel:
    """Aggregate per-subquery support levels without letting one conflict erase others."""
    return compute_bundle_support_level(levels)


def _format_single_bound(
    bound: TemporalBound | None,
    fallback_dt: datetime | None,
) -> str | None:
    """Format one precision-preserving temporal bound without inventing calendar details."""
    if bound is not None and bound.precision is not TemporalPrecision.UNKNOWN:
        if bound.raw_expression is not None and bound.raw_expression.strip():
            return bound.raw_expression.strip()
        if bound.precision is TemporalPrecision.YEAR and bound.earliest is not None:
            return f"{bound.earliest.year:04d}"
        if bound.precision is TemporalPrecision.MONTH and bound.earliest is not None:
            return f"{bound.earliest.year:04d}-{bound.earliest.month:02d}"
        if bound.asserted_date is not None:
            if (
                bound.earliest is not None
                and bound.latest is not None
                and bound.earliest != bound.latest
            ):
                return bound.asserted_date.date().isoformat()
            return bound.asserted_date.isoformat()
        if bound.earliest is not None:
            return bound.earliest.isoformat()

    if fallback_dt is not None:
        return fallback_dt.isoformat()

    return None


def format_temporal_label(fact: ExtractedFact | FactReference) -> str:
    """Render a deterministic human-readable temporal summary from temporal bounds."""
    start_str = _format_single_bound(fact.temporal_start, fact.valid_from)
    end_str = _format_single_bound(fact.temporal_end, fact.valid_until)

    if start_str is not None and end_str is not None:
        return start_str if start_str == end_str else f"{start_str} to {end_str}"
    if start_str is not None and fact.is_ongoing is True:
        return f"since {start_str} (ongoing)"
    if start_str is not None:
        return f"from {start_str} (end unspecified)"
    if end_str is not None:
        return f"until {end_str}"
    if fact.is_ongoing is True:
        return "ongoing (start unknown)"
    return "unknown valid time"


def _to_fact_entry(item: RetrievedFactItem) -> EvidenceFactEntry:
    fact = item.fact
    if (
        fact.status is FactStatus.RETRACTED
        or item.classification is FactTemporalClassification.RETRACTED
    ):
        role = EvidenceRole.RETRACTED_AUDIT
    else:
        role = CLASSIFICATION_TO_EVIDENCE_ROLE[item.classification]

    return EvidenceFactEntry(
        fact_id=fact.id,
        memory_id=item.memory_id,
        subject=fact.subject,
        predicate=fact.predicate,
        canonical_predicate=item.canonical_predicate,
        value=fact.value,
        role=role,
        fact_status=fact.status,
        fact_intent=fact.intent,
        classification=item.classification,
        valid_from=fact.valid_from,
        valid_until=fact.valid_until,
        temporal_start=fact.temporal_start,
        temporal_end=fact.temporal_end,
        is_ongoing=fact.is_ongoing,
        temporal_label=format_temporal_label(fact),
        temporal_comparison=item.temporal_comparison,
        confidence=fact.confidence,
        score_total=item.score.total_score,
        conflict_ids=item.conflict_ids,
        is_contradiction_participant=item.is_contradiction_participant,
        is_resolved_loser=item.is_resolved_loser,
        memory_created_at=item.memory_created_at,
        memory_source=item.memory_source,
        untrusted_text=UntrustedMemoryText(
            memory_original_text=item.memory_original_text,
            fact_evidence_text=fact.evidence,
        ),
    )


def _to_conflict_participant(ref: FactReference) -> EvidenceConflictParticipant:
    return EvidenceConflictParticipant(
        fact_id=ref.fact_id,
        memory_id=ref.memory_id,
        subject=ref.subject,
        predicate=ref.predicate,
        value=ref.value,
        fact_status=ref.fact_status,
        untrusted_evidence_text=ref.evidence,
        memory_created_at=ref.memory_created_at,
        temporal_label=format_temporal_label(ref),
    )


def _to_conflict_entry(ctx: RetrievedConflictContext) -> EvidenceConflictEntry:
    c: ConflictRecord = ctx.conflict
    return EvidenceConflictEntry(
        conflict_id=c.id,
        conflict_type=c.conflict_type,
        status=c.status,
        subject=c.subject,
        predicate=c.predicate,
        existing_participant=_to_conflict_participant(c.existing_fact),
        incoming_participant=_to_conflict_participant(c.incoming_fact),
        detected_at=c.detected_at,
        decision_action=None if c.decision is None else c.decision.action,
        winning_fact_id=None if c.decision is None else c.decision.winning_fact_id,
        decision_rationale=None if c.decision is None else c.decision.rationale,
        involved_in_top_results=ctx.involved_in_top_results,
    )


def _merge_conflict_ids(
    existing: tuple[UUID, ...], extra: tuple[UUID, ...]
) -> tuple[UUID, ...]:
    return tuple(dict.fromkeys([*existing, *extra]))


def _merge_fact_entries(
    current: EvidenceFactEntry,
    incoming: EvidenceFactEntry,
) -> EvidenceFactEntry:
    merged_conflicts = _merge_conflict_ids(current.conflict_ids, incoming.conflict_ids)
    preferred = (
        incoming
        if _conservative_merge_key(incoming) < _conservative_merge_key(current)
        else current
    )
    merged = preferred.model_copy(
        update={
            "conflict_ids": merged_conflicts,
            "is_contradiction_participant": (
                current.is_contradiction_participant
                or incoming.is_contradiction_participant
            ),
            "is_resolved_loser": current.is_resolved_loser or incoming.is_resolved_loser,
            "score_total": max(current.score_total, incoming.score_total),
        }
    )
    return merged.validate_role_status_invariants()


class EvidencePreparer:
    """Pure converter transforming Stage 6 RetrievalResults into an EvidenceBundle."""

    def prepare(
        self,
        plan: QuestionPlan,
        retrieval_results: Sequence[RetrievalResult],
    ) -> EvidenceBundle:
        """Organize ``retrieval_results`` cleanly by provenance, role, temporality, and conflicts."""
        if not isinstance(plan, QuestionPlan):
            raise TypeError("plan must be a QuestionPlan instance.")
        if isinstance(retrieval_results, (str, bytes)):
            raise TypeError("retrieval_results must be a sequence of RetrievalResult.")
        if len(retrieval_results) != len(plan.sub_queries):
            raise ValueError(
                f"Expected {len(plan.sub_queries)} RetrievalResult(s), "
                f"got {len(retrieval_results)}."
            )

        subquery_evidence: list[SubQueryEvidence] = []
        non_retracted_by_id: dict[UUID, EvidenceFactEntry] = {}
        retracted_by_id: dict[UUID, EvidenceFactEntry] = {}
        open_conflicts_by_id: dict[UUID, EvidenceConflictEntry] = {}
        resolved_conflicts_by_id: dict[UUID, EvidenceConflictEntry] = {}
        warnings_by_key: dict[
            tuple[str, str, tuple[UUID, ...], tuple[UUID, ...]], RetrievalWarning
        ] = {}

        for index, (spec, result) in enumerate(
            zip(plan.sub_queries, retrieval_results, strict=True)
        ):
            if not isinstance(result, RetrievalResult):
                raise TypeError("Each item in retrieval_results must be a RetrievalResult.")
            if result.query.as_of != plan.as_of:
                raise ValueError(
                    "RetrievalResult.query.as_of must match QuestionPlan.as_of."
                )
            if result.query != spec.retrieval_query:
                raise ValueError(
                    f"RetrievalResult.query at index {index} ({spec.sub_question!r}) "
                    "does not match SubQuerySpec.retrieval_query."
                )

            sq_support = compute_subquery_support_level(result)
            sq_open_ids: list[UUID] = []
            sq_resolved_ids: list[UUID] = []

            for item in result.facts:
                entry = _to_fact_entry(item)
                existing = non_retracted_by_id.get(entry.fact_id)
                non_retracted_by_id[entry.fact_id] = (
                    entry if existing is None else _merge_fact_entries(existing, entry)
                )

            for item in result.retracted_facts:
                entry = _to_fact_entry(item)
                existing = retracted_by_id.get(entry.fact_id)
                retracted_by_id[entry.fact_id] = (
                    entry if existing is None else _merge_fact_entries(existing, entry)
                )

            for ctx in result.conflicts:
                c_entry = _to_conflict_entry(ctx)
                if c_entry.status is ConflictStatus.OPEN:
                    sq_open_ids.append(c_entry.conflict_id)
                    existing_c = open_conflicts_by_id.get(c_entry.conflict_id)
                    if existing_c is None:
                        open_conflicts_by_id[c_entry.conflict_id] = c_entry
                    elif c_entry.involved_in_top_results and not existing_c.involved_in_top_results:
                        open_conflicts_by_id[c_entry.conflict_id] = c_entry
                else:
                    sq_resolved_ids.append(c_entry.conflict_id)
                    existing_r = resolved_conflicts_by_id.get(c_entry.conflict_id)
                    if existing_r is None:
                        resolved_conflicts_by_id[c_entry.conflict_id] = c_entry
                    elif c_entry.involved_in_top_results and not existing_r.involved_in_top_results:
                        resolved_conflicts_by_id[c_entry.conflict_id] = c_entry

            for warning in result.warnings:
                w_key = (
                    warning.code,
                    warning.message,
                    warning.related_fact_ids,
                    warning.related_conflict_ids,
                )
                warnings_by_key.setdefault(w_key, warning)

            subquery_evidence.append(
                SubQueryEvidence(
                    sub_question=spec.sub_question,
                    retrieval_query=result.query,
                    answerability=result.answerability,
                    support_level=sq_support,
                    fact_ids=tuple(item.fact.id for item in result.facts),
                    retracted_fact_ids=tuple(
                        item.fact.id for item in result.retracted_facts
                    ),
                    open_conflict_ids=tuple(dict.fromkeys(sq_open_ids)),
                    resolved_conflict_ids=tuple(dict.fromkeys(sq_resolved_ids)),
                    warning_codes=tuple(w.code for w in result.warnings),
                    total_candidates_evaluated=result.total_candidates_evaluated,
                )
            )

        confirmed_current: list[EvidenceFactEntry] = []
        historical: list[EvidenceFactEntry] = []
        uncertain: list[EvidenceFactEntry] = []
        tentative: list[EvidenceFactEntry] = []
        future: list[EvidenceFactEntry] = []
        conflicting: list[EvidenceFactEntry] = []

        role_buckets = {
            EvidenceRole.CONFIRMED_CURRENT: confirmed_current,
            EvidenceRole.HISTORICAL: historical,
            EvidenceRole.POSSIBLE_OR_UNCERTAIN: uncertain,
            EvidenceRole.TENTATIVE: tentative,
            EvidenceRole.FUTURE: future,
            EvidenceRole.CONFLICTING_UNRESOLVED: conflicting,
        }
        for entry in non_retracted_by_id.values():
            role_buckets[entry.role].append(entry)

        reconciled_subquery_evidence: list[SubQueryEvidence] = []
        for sq_ev in subquery_evidence:
            if (
                sq_ev.support_level in {SupportLevel.SUPPORTED, SupportLevel.PARTIALLY_SUPPORTED}
                and sq_ev.fact_ids
                and all(
                    non_retracted_by_id[fid].role is EvidenceRole.CONFLICTING_UNRESOLVED
                    for fid in sq_ev.fact_ids
                )
            ):
                reconciled_subquery_evidence.append(
                    sq_ev.model_copy(update={"support_level": SupportLevel.UNRESOLVED_CONFLICT})
                )
            else:
                reconciled_subquery_evidence.append(sq_ev)

        overall_support = aggregate_support_level(
            tuple(item.support_level for item in reconciled_subquery_evidence)
        )

        return EvidenceBundle(
            plan=plan,
            subquery_evidence=tuple(reconciled_subquery_evidence),
            support_level=overall_support,
            confirmed_current_facts=tuple(confirmed_current),
            historical_facts=tuple(historical),
            uncertain_facts=tuple(uncertain),
            tentative_facts=tuple(tentative),
            future_facts=tuple(future),
            conflicting_facts=tuple(conflicting),
            retracted_audit_facts=tuple(retracted_by_id.values()),
            open_conflicts=tuple(open_conflicts_by_id.values()),
            resolved_conflicts=tuple(resolved_conflicts_by_id.values()),
            warnings=tuple(warnings_by_key.values()),
        )
