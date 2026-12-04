"""Stage 7.2.2 deterministic GroundedAnswer constructor using validated/trusted fields only."""

from collections.abc import Sequence
from uuid import UUID

from app.intelligence.models import (
    AnswerCitation,
    ClaimKind,
    ClaimTemporalStatus,
    EvidenceBundle,
    EvidenceConflictEntry,
    EvidenceFactEntry,
    EvidenceRole,
    GroundedAnswer,
    GroundedAnswerStatus,
    PartialTemporalCoverageNote,
    ProviderResponseMetadata,
    QuestionPlan,
    RejectedClaim,
    SubQueryAnswer,
    SubQueryEvidence,
    SubQuerySpec,
    SupportLevel,
    ValidatedClaim,
    ValidationReport,
    compute_bundle_support_level,
)
from app.intelligence.prompts import (
    _conflict_involves_retracted,
    detect_bundle_partial_temporal_gaps,
    determine_llm_eligibility,
)
from app.models.conflict import ConflictStatus

_INSUFFICIENT_MESSAGE = "I couldn't establish that from the available memories."
_REJECTED_CLAIMS_MESSAGE = (
    "I couldn't verify a grounded answer from the available memories."
)


def _subject_nominative(subject: str) -> str:
    return "You" if subject.casefold() == "user" else subject


def _subject_possessive(subject: str) -> str:
    if subject.casefold() == "user":
        return "Your"
    if subject.endswith(("s", "S")):
        return f"{subject}'"
    return f"{subject}'s"


def _subject_label_in_about(subject: str) -> str:
    return "your" if subject.casefold() == "user" else f"{subject}'s"


def _predicate_words(canonical_predicate: str) -> str:
    return canonical_predicate.replace("_", " ")


def _render_modality_sentence(
    *,
    subject: str,
    canonical_predicate: str,
    value: str,
    temporal_label: str,
    temporal_status: ClaimTemporalStatus,
    is_tentative: bool,
) -> str:
    """Render one atomic structured fact/tentative claim without raw LLM prose."""
    subj_nom = _subject_nominative(subject)
    subj_poss = _subject_possessive(subject)
    pred_words = _predicate_words(canonical_predicate)
    is_user = subject.casefold() == "user"
    be_present = "are" if is_user else "is"

    if is_tentative or temporal_status is ClaimTemporalStatus.TENTATIVE:
        if canonical_predicate == "employer":
            return f"Tentative note: {subj_nom} may work at {value} ({temporal_label})."
        if canonical_predicate == "location":
            return f"Tentative note: {subj_nom} may be considering or based in {value} ({temporal_label})."
        return f"Tentative note: {subj_poss} {pred_words} may be {value} ({temporal_label})."

    if temporal_status is ClaimTemporalStatus.UNCERTAIN_TIME:
        if canonical_predicate == "employer":
            return f"Possibly {subj_nom} work{'s' if not is_user else ''} at {value}, though the timing is uncertain ({temporal_label})."
        if canonical_predicate == "location":
            return f"Possibly {subj_nom} live{'s' if not is_user else ''} in {value}, though the timing is uncertain ({temporal_label})."
        return f"Possibly {subj_poss.casefold() if is_user else subj_poss} {pred_words} is {value}, though the timing is uncertain ({temporal_label})."

    if temporal_status is ClaimTemporalStatus.FUTURE:
        if canonical_predicate == "employer":
            return f"{subj_nom} {be_present} recorded to work at {value} in the future ({temporal_label})."
        if canonical_predicate == "location":
            return f"{subj_nom} {be_present} recorded to live in {value} in the future ({temporal_label})."
        return f"{subj_poss} planned or future {pred_words} is {value} ({temporal_label})."

    if temporal_status is ClaimTemporalStatus.HISTORICAL:
        if canonical_predicate == "employer":
            return f"{subj_nom} previously worked at {value} ({temporal_label})."
        if canonical_predicate == "location":
            return f"{subj_nom} previously lived in {value} ({temporal_label})."
        if canonical_predicate == "role":
            return f"{subj_nom} previously held the role {value} ({temporal_label})."
        return f"{subj_poss} previous {pred_words} was {value} ({temporal_label})."

    # CURRENT
    if canonical_predicate == "employer":
        return f"{subj_poss} current employer is {value} ({temporal_label})."
    if canonical_predicate == "location":
        return f"{subj_poss} current location is {value} ({temporal_label})."
    if canonical_predicate == "role":
        return f"{subj_poss} current role is {value} ({temporal_label})."
    return f"{subj_poss} current {pred_words} is {value} ({temporal_label})."


def _render_conflict_sentence(conflict: EvidenceConflictEntry) -> str:
    """Render an unresolved conflict neutrally without endorsing either side."""
    subj_about = _subject_label_in_about(conflict.subject)
    pred_words = _predicate_words(conflict.predicate)
    left = conflict.existing_participant
    right = conflict.incoming_participant
    left_label = left.temporal_label or "unknown valid time"
    right_label = right.temporal_label or "unknown valid time"
    return (
        f"Your stored memories contain conflicting information about {subj_about} {pred_words}: "
        f"records report {left.value!r} ({left_label}) versus {right.value!r} ({right_label}), "
        "and the conflict remains unresolved."
    )


def _to_citation(entry: EvidenceFactEntry) -> AnswerCitation:
    return AnswerCitation(
        fact_id=entry.fact_id,
        memory_id=entry.memory_id,
        memory_source=entry.memory_source,
        memory_created_at=entry.memory_created_at,
        role=entry.role,
        canonical_predicate=entry.canonical_predicate,
        value=entry.value,
        temporal_label=entry.temporal_label,
    )


def _dedupe_citations(citations: Sequence[AnswerCitation]) -> tuple[AnswerCitation, ...]:
    seen: set[UUID] = set()
    ordered: list[AnswerCitation] = []
    for cit in citations:
        if cit.fact_id in seen:
            continue
        seen.add(cit.fact_id)
        ordered.append(cit)
    return tuple(ordered)


def _dedupe_texts(items: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(items))


def _entry_to_modality(entry: EvidenceFactEntry) -> tuple[ClaimTemporalStatus, bool]:
    if entry.role is EvidenceRole.CONFIRMED_CURRENT:
        return ClaimTemporalStatus.CURRENT, False
    if entry.role is EvidenceRole.HISTORICAL:
        return ClaimTemporalStatus.HISTORICAL, False
    if entry.role is EvidenceRole.FUTURE:
        return ClaimTemporalStatus.FUTURE, False
    if entry.role is EvidenceRole.TENTATIVE:
        return ClaimTemporalStatus.TENTATIVE, True
    if entry.role is EvidenceRole.POSSIBLE_OR_UNCERTAIN:
        return ClaimTemporalStatus.UNCERTAIN_TIME, True
    return ClaimTemporalStatus.NOT_APPLICABLE, False


class DeterministicAnswerConstructor:
    """Stateless builder assembling GroundedAnswer purely from validated claims & trusted fields."""

    def construct(
        self,
        plan: QuestionPlan,
        evidence_bundle: EvidenceBundle,
        *,
        validation_report: ValidationReport | None = None,
        partial_temporal_gaps: Sequence[PartialTemporalCoverageNote] | None = None,
        provider_metadata: ProviderResponseMetadata | None = None,
        llm_calls_made: int = 0,
    ) -> GroundedAnswer:
        """Assemble a provenance-verified GroundedAnswer deterministically."""
        if not isinstance(plan, QuestionPlan):
            raise TypeError("plan must be a QuestionPlan instance.")
        if not isinstance(evidence_bundle, EvidenceBundle):
            raise TypeError("evidence_bundle must be an EvidenceBundle instance.")
        if evidence_bundle.plan != plan:
            raise ValueError("evidence_bundle.plan must match QuestionPlan.")
        if validation_report is not None and not isinstance(
            validation_report, ValidationReport
        ):
            raise TypeError("validation_report must be a ValidationReport instance or None.")
        if provider_metadata is not None and not isinstance(
            provider_metadata, ProviderResponseMetadata
        ):
            raise TypeError(
                "provider_metadata must be a ProviderResponseMetadata instance or None."
            )
        if type(llm_calls_made) is not int or llm_calls_made not in (0, 1):
            raise ValueError("llm_calls_made must be int 0 or 1.")

        used_fallback = (
            provider_metadata is not None and provider_metadata.used_fallback
        )
        status = self._determine_status(
            llm_calls_made=llm_calls_made,
            used_fallback=used_fallback,
            validation_report=validation_report,
        )

        gap_map = self._resolve_gaps(plan=plan, partial_temporal_gaps=partial_temporal_gaps)
        eligible_indices = frozenset(determine_llm_eligibility(plan, evidence_bundle))
        retracted_ids = evidence_bundle.retracted_fact_ids

        fact_map: dict[UUID, EvidenceFactEntry] = {
            entry.fact_id: entry
            for entry in (
                *evidence_bundle.confirmed_current_facts,
                *evidence_bundle.historical_facts,
                *evidence_bundle.uncertain_facts,
                *evidence_bundle.tentative_facts,
                *evidence_bundle.future_facts,
                *evidence_bundle.conflicting_facts,
            )
        }
        safe_open_conflict_map: dict[UUID, EvidenceConflictEntry] = {
            conflict.conflict_id: conflict
            for conflict in evidence_bundle.open_conflicts
            if conflict.status is ConflictStatus.OPEN
            and not _conflict_involves_retracted(conflict, retracted_ids)
        }

        validated_by_idx: dict[int, list[ValidatedClaim]] = {
            i: [] for i in range(len(plan.sub_queries))
        }
        rejected_by_idx: dict[int, list[RejectedClaim]] = {
            i: [] for i in range(len(plan.sub_queries))
        }
        all_rejected: tuple[RejectedClaim, ...] = ()

        if validation_report is not None:
            for claim in validation_report.validated_claims:
                idx = claim.sub_question_index
                if idx >= len(plan.sub_queries):
                    raise ValueError(
                        f"ValidatedClaim.sub_question_index {idx} exceeds subquery count."
                    )
                sub_ev = evidence_bundle.subquery_evidence[idx]
                sub_facts = set(sub_ev.fact_ids)
                sub_open = set(sub_ev.open_conflict_ids)
                for fid in claim.cited_fact_ids:
                    if fid in retracted_ids or fid not in fact_map or fid not in sub_facts:
                        raise ValueError(
                            f"ValidatedClaim references invalid or retracted fact {fid}."
                        )
                for cid in claim.cited_conflict_ids:
                    if cid not in safe_open_conflict_map or cid not in sub_open:
                        raise ValueError(
                            f"ValidatedClaim references invalid or retracted conflict {cid}."
                        )
                validated_by_idx[idx].append(claim)

            all_rejected = validation_report.rejected_claims
            for rej in all_rejected:
                r_idx = rej.proposed_claim.sub_question_index
                if 0 <= r_idx < len(plan.sub_queries):
                    rejected_by_idx[r_idx].append(rej)

        is_llm_mode = status in {
            GroundedAnswerStatus.COMPLETED,
            GroundedAnswerStatus.ALL_ELIGIBLE_CLAIMS_REJECTED,
        }

        subquery_answers: list[SubQueryAnswer] = []
        top_warnings: list[str] = []
        if status is GroundedAnswerStatus.DEGRADED_PROVIDER_FALLBACK:
            top_warnings.append(
                "LLM answer proposal unavailable; constructed conservative deterministic answer from trusted evidence."
            )
        if plan.truncated_sub_queries:
            top_warnings.append(
                f"Question exceeded maximum subquery limit and was bounded to {len(plan.sub_queries)} subqueries."
            )

        for idx, (spec, sub_ev) in enumerate(
            zip(plan.sub_queries, evidence_bundle.subquery_evidence, strict=True)
        ):
            sq_answer = self._build_subquery_answer(
                index=idx,
                spec=spec,
                sub_ev=sub_ev,
                gap=gap_map.get(idx),
                is_llm_mode=is_llm_mode,
                is_eligible=(idx in eligible_indices),
                validated_claims=tuple(validated_by_idx[idx]),
                rejected_claims=tuple(rejected_by_idx[idx]),
                fact_map=fact_map,
                retracted_ids=retracted_ids,
                safe_open_conflict_map=safe_open_conflict_map,
                bundle_warnings=evidence_bundle.warnings,
            )
            subquery_answers.append(sq_answer)
            top_warnings.extend(sq_answer.warnings)

        all_citations = _dedupe_citations(
            [cit for sq in subquery_answers for cit in sq.citations]
        )
        overall_support = compute_bundle_support_level(
            tuple(sq.support_level for sq in subquery_answers)
        )
        answer_text = self._render_overall_answer_text(subquery_answers)

        return GroundedAnswer(
            question=plan.original_question,
            as_of=plan.as_of,
            status=status,
            overall_support_level=overall_support,
            answer_text=answer_text,
            plan=plan,
            evidence_bundle=evidence_bundle,
            subquery_answers=tuple(subquery_answers),
            citations=all_citations,
            rejected_claims=all_rejected,
            warnings=_dedupe_texts(top_warnings),
            llm_calls_made=llm_calls_made,
            provider_metadata=provider_metadata,
        )

    @staticmethod
    def _determine_status(
        *,
        llm_calls_made: int,
        used_fallback: bool,
        validation_report: ValidationReport | None,
    ) -> GroundedAnswerStatus:
        if llm_calls_made == 0:
            if used_fallback:
                raise ValueError(
                    "used_fallback=True requires llm_calls_made == 1."
                )
            if validation_report is not None and (
                validation_report.validated_claims
                or validation_report.rejected_claims
                or validation_report.all_eligible_claims_rejected
            ):
                raise ValueError(
                    "Cannot supply LLM validation results when llm_calls_made == 0."
                )
            return GroundedAnswerStatus.COMPLETED_DETERMINISTIC

        if used_fallback:
            if validation_report is not None and validation_report.validated_claims:
                raise ValueError(
                    "DEGRADED_PROVIDER_FALLBACK cannot carry validated LLM claims."
                )
            return GroundedAnswerStatus.DEGRADED_PROVIDER_FALLBACK

        if validation_report is not None and validation_report.all_eligible_claims_rejected:
            return GroundedAnswerStatus.ALL_ELIGIBLE_CLAIMS_REJECTED

        return GroundedAnswerStatus.COMPLETED

    @staticmethod
    def _resolve_gaps(
        *,
        plan: QuestionPlan,
        partial_temporal_gaps: Sequence[PartialTemporalCoverageNote] | None,
    ) -> dict[int, PartialTemporalCoverageNote]:
        if partial_temporal_gaps is None:
            gaps = detect_bundle_partial_temporal_gaps(plan)
        else:
            gaps = partial_temporal_gaps
        subquery_count = len(plan.sub_queries)
        gap_map: dict[int, PartialTemporalCoverageNote] = {}
        for gap in gaps:
            if not isinstance(gap, PartialTemporalCoverageNote):
                raise TypeError(
                    "partial_temporal_gaps entries must be PartialTemporalCoverageNote instances."
                )
            if gap.sub_question_index >= subquery_count:
                raise ValueError(
                    f"partial_temporal_gaps index {gap.sub_question_index} out of range."
                )
            if gap.sub_question_index in gap_map:
                raise ValueError(
                    f"Duplicate partial_temporal_gaps entry for index {gap.sub_question_index}."
                )
            gap_map[gap.sub_question_index] = gap
        return gap_map

    def _build_subquery_answer(
        self,
        *,
        index: int,
        spec: SubQuerySpec,
        sub_ev: SubQueryEvidence,
        gap: PartialTemporalCoverageNote | None,
        is_llm_mode: bool,
        is_eligible: bool,
        validated_claims: tuple[ValidatedClaim, ...],
        rejected_claims: tuple[RejectedClaim, ...],
        fact_map: dict[UUID, EvidenceFactEntry],
        retracted_ids: frozenset[UUID],
        safe_open_conflict_map: dict[UUID, EvidenceConflictEntry],
        bundle_warnings: Sequence[object],
    ) -> SubQueryAnswer:
        warnings: list[str] = []
        for w in bundle_warnings:
            if getattr(w, "code", None) in sub_ev.warning_codes:
                msg = getattr(w, "message", None)
                if isinstance(msg, str) and msg.strip():
                    warnings.append(msg.strip())
        if gap is not None:
            warnings.append(gap.message)

        # 1. Ambiguous follow-up subqueries remain unresolved/unsupported
        if spec.is_ambiguous_follow_up:
            note = spec.ambiguity_note or "Clarification required before answering this follow-up."
            warnings.append(note)
            return SubQueryAnswer(
                sub_question_index=index,
                sub_question=spec.sub_question,
                support_level=SupportLevel.UNSUPPORTED,
                summary_text=f"{_INSUFFICIENT_MESSAGE} ({note})",
                validated_claims=(),
                rejected_claims=rejected_claims,
                open_conflicts=(),
                citations=(),
                warnings=_dedupe_texts(warnings),
                partial_temporal_gap=gap,
            )

        safe_sub_conflicts = tuple(
            safe_open_conflict_map[cid]
            for cid in sub_ev.open_conflict_ids
            if cid in safe_open_conflict_map
        )

        # 2. Eligible subquery evaluated via LLM + GroundingValidator
        if is_llm_mode and is_eligible:
            return self._build_validated_subquery_answer(
                index=index,
                spec=spec,
                sub_ev=sub_ev,
                gap=gap,
                validated_claims=validated_claims,
                rejected_claims=rejected_claims,
                fact_map=fact_map,
                retracted_ids=retracted_ids,
                safe_sub_conflicts=safe_sub_conflicts,
                safe_open_conflict_map=safe_open_conflict_map,
                warnings=warnings,
            )

        # 3. Deterministic-only subquery or degraded provider fallback
        return self._build_deterministic_subquery_answer(
            index=index,
            spec=spec,
            sub_ev=sub_ev,
            gap=gap,
            rejected_claims=rejected_claims,
            fact_map=fact_map,
            retracted_ids=retracted_ids,
            safe_sub_conflicts=safe_sub_conflicts,
            warnings=warnings,
        )

    def _build_validated_subquery_answer(
        self,
        *,
        index: int,
        spec: SubQuerySpec,
        sub_ev: SubQueryEvidence,
        gap: PartialTemporalCoverageNote | None,
        validated_claims: tuple[ValidatedClaim, ...],
        rejected_claims: tuple[RejectedClaim, ...],
        fact_map: dict[UUID, EvidenceFactEntry],
        retracted_ids: frozenset[UUID],
        safe_sub_conflicts: tuple[EvidenceConflictEntry, ...],
        safe_open_conflict_map: dict[UUID, EvidenceConflictEntry],
        warnings: list[str],
    ) -> SubQueryAnswer:
        if not validated_claims:
            if not rejected_claims and safe_sub_conflicts:
                # Gemini declined to assert (e.g., via insufficient_subquery_indices), so preserve
                # safe unresolved OPEN conflicts deterministically without fabricating facts.
                safe_participant_ids = {
                    p.fact_id
                    for c in safe_sub_conflicts
                    for p in (c.existing_participant, c.incoming_participant)
                }
                conflict_citations = _dedupe_citations(
                    [
                        _to_citation(fact_map[fid])
                        for fid in sub_ev.fact_ids
                        if fid not in retracted_ids
                        and fid in fact_map
                        and fid in safe_participant_ids
                        and fact_map[fid].role is EvidenceRole.CONFLICTING_UNRESOLVED
                    ]
                )
                conflict_sentences = [_render_conflict_sentence(c) for c in safe_sub_conflicts]
                if gap is not None:
                    conflict_sentences.append(f"Temporal coverage caveat: {gap.message}")
                return SubQueryAnswer(
                    sub_question_index=index,
                    sub_question=spec.sub_question,
                    support_level=SupportLevel.UNRESOLVED_CONFLICT,
                    summary_text=" ".join(_dedupe_texts(conflict_sentences)),
                    validated_claims=(),
                    rejected_claims=(),
                    open_conflicts=safe_sub_conflicts,
                    citations=conflict_citations,
                    warnings=_dedupe_texts(warnings),
                    partial_temporal_gap=gap,
                )

            summary = _REJECTED_CLAIMS_MESSAGE if rejected_claims else _INSUFFICIENT_MESSAGE
            if gap is not None:
                summary = f"{summary} {gap.message}"
            return SubQueryAnswer(
                sub_question_index=index,
                sub_question=spec.sub_question,
                support_level=SupportLevel.UNSUPPORTED,
                summary_text=summary,
                validated_claims=(),
                rejected_claims=rejected_claims,
                open_conflicts=(),
                citations=(),
                warnings=_dedupe_texts(warnings),
                partial_temporal_gap=gap,
            )

        sentences: list[str] = []
        raw_citations: list[AnswerCitation] = []
        conflict_entries: dict[UUID, EvidenceConflictEntry] = {}

        for claim in validated_claims:
            raw_citations.extend(claim.citations)
            if claim.claim_kind is ClaimKind.UNRESOLVED_CONFLICT_NOTICE:
                for cid in claim.cited_conflict_ids:
                    if cid in safe_open_conflict_map:
                        conflict_obj = safe_open_conflict_map[cid]
                        conflict_entries[cid] = conflict_obj
                        sentences.append(_render_conflict_sentence(conflict_obj))
            else:
                sentences.append(
                    _render_modality_sentence(
                        subject=claim.subject,
                        canonical_predicate=claim.canonical_predicate,
                        value=claim.value,
                        temporal_label=claim.temporal_label,
                        temporal_status=claim.temporal_status,
                        is_tentative=(
                            claim.claim_kind is ClaimKind.TENTATIVE_ASSERTION
                        ),
                    )
                )

        # Also preserve any non-retracted open conflicts present in this subquery
        for conflict_obj in safe_sub_conflicts:
            if conflict_obj.conflict_id not in conflict_entries:
                conflict_entries[conflict_obj.conflict_id] = conflict_obj
                sentences.append(_render_conflict_sentence(conflict_obj))

        if gap is not None:
            sentences.append(f"Temporal coverage caveat: {gap.message}")

        non_conflict_assertions = [
            c
            for c in validated_claims
            if c.claim_kind is ClaimKind.FACT_ASSERTION
        ]
        tentative_assertions = [
            c
            for c in validated_claims
            if c.claim_kind is ClaimKind.TENTATIVE_ASSERTION
        ]

        if conflict_entries and not non_conflict_assertions and not tentative_assertions:
            sq_support = SupportLevel.UNRESOLVED_CONFLICT
        elif conflict_entries or tentative_assertions or gap is not None:
            sq_support = SupportLevel.PARTIALLY_SUPPORTED
        elif sub_ev.support_level is SupportLevel.PARTIALLY_SUPPORTED:
            sq_support = SupportLevel.PARTIALLY_SUPPORTED
        else:
            sq_support = SupportLevel.SUPPORTED

        return SubQueryAnswer(
            sub_question_index=index,
            sub_question=spec.sub_question,
            support_level=sq_support,
            summary_text=" ".join(_dedupe_texts(sentences)),
            validated_claims=validated_claims,
            rejected_claims=rejected_claims,
            open_conflicts=tuple(conflict_entries.values()),
            citations=_dedupe_citations(raw_citations),
            warnings=_dedupe_texts(warnings),
            partial_temporal_gap=gap,
        )

    def _build_deterministic_subquery_answer(
        self,
        *,
        index: int,
        spec: SubQuerySpec,
        sub_ev: SubQueryEvidence,
        gap: PartialTemporalCoverageNote | None,
        rejected_claims: tuple[RejectedClaim, ...],
        fact_map: dict[UUID, EvidenceFactEntry],
        retracted_ids: frozenset[UUID],
        safe_sub_conflicts: tuple[EvidenceConflictEntry, ...],
        warnings: list[str],
    ) -> SubQueryAnswer:
        sub_facts = [
            fact_map[fid]
            for fid in sub_ev.fact_ids
            if fid not in retracted_ids and fid in fact_map
        ]

        sentences: list[str] = []
        raw_citations: list[AnswerCitation] = []

        for conflict_obj in safe_sub_conflicts:
            sentences.append(_render_conflict_sentence(conflict_obj))

        non_conflict_entries: list[EvidenceFactEntry] = []
        conflict_fact_entries: list[EvidenceFactEntry] = []
        for entry in sub_facts:
            if (
                entry.role is EvidenceRole.CONFLICTING_UNRESOLVED
                or entry.is_contradiction_participant
            ):
                conflict_fact_entries.append(entry)
            else:
                non_conflict_entries.append(entry)

        # Cite safe conflict participants only when backed by a safe (non-retracted) open conflict
        safe_participant_ids = {
            p.fact_id
            for c in safe_sub_conflicts
            for p in (c.existing_participant, c.incoming_participant)
        }
        for entry in conflict_fact_entries:
            if entry.fact_id in safe_participant_ids:
                raw_citations.append(_to_citation(entry))

        confirmed_or_hist_count = 0
        tentative_or_uncertain_count = 0
        for entry in non_conflict_entries:
            t_status, is_tent = _entry_to_modality(entry)
            if t_status is ClaimTemporalStatus.NOT_APPLICABLE:
                continue
            if entry.role in {EvidenceRole.CONFIRMED_CURRENT, EvidenceRole.HISTORICAL}:
                confirmed_or_hist_count += 1
            else:
                tentative_or_uncertain_count += 1
            sentences.append(
                _render_modality_sentence(
                    subject=entry.subject,
                    canonical_predicate=entry.canonical_predicate,
                    value=entry.value,
                    temporal_label=entry.temporal_label,
                    temporal_status=t_status,
                    is_tentative=is_tent,
                )
            )
            raw_citations.append(_to_citation(entry))

        if not sentences:
            summary = _INSUFFICIENT_MESSAGE
            if gap is not None:
                summary = f"{summary} {gap.message}"
            return SubQueryAnswer(
                sub_question_index=index,
                sub_question=spec.sub_question,
                support_level=SupportLevel.UNSUPPORTED,
                summary_text=summary,
                validated_claims=(),
                rejected_claims=rejected_claims,
                open_conflicts=(),
                citations=(),
                warnings=_dedupe_texts(warnings),
                partial_temporal_gap=gap,
            )

        if gap is not None:
            sentences.append(f"Temporal coverage caveat: {gap.message}")

        if safe_sub_conflicts and confirmed_or_hist_count == 0 and tentative_or_uncertain_count == 0:
            sq_support = SupportLevel.UNRESOLVED_CONFLICT
        elif (
            safe_sub_conflicts
            or tentative_or_uncertain_count > 0
            or gap is not None
            or sub_ev.support_level is SupportLevel.PARTIALLY_SUPPORTED
        ):
            sq_support = SupportLevel.PARTIALLY_SUPPORTED
        elif confirmed_or_hist_count > 0 and sub_ev.support_level is SupportLevel.SUPPORTED:
            sq_support = SupportLevel.SUPPORTED
        elif confirmed_or_hist_count > 0:
            sq_support = SupportLevel.PARTIALLY_SUPPORTED
        else:
            sq_support = SupportLevel.UNSUPPORTED

        return SubQueryAnswer(
            sub_question_index=index,
            sub_question=spec.sub_question,
            support_level=sq_support,
            summary_text=" ".join(_dedupe_texts(sentences)),
            validated_claims=(),
            rejected_claims=rejected_claims,
            open_conflicts=safe_sub_conflicts,
            citations=_dedupe_citations(raw_citations),
            warnings=_dedupe_texts(warnings),
            partial_temporal_gap=gap,
        )

    @staticmethod
    def _render_overall_answer_text(subquery_answers: Sequence[SubQueryAnswer]) -> str:
        if len(subquery_answers) == 1:
            return subquery_answers[0].summary_text
        sections = [
            f"{sq.sub_question_index + 1}. {sq.sub_question}\n{sq.summary_text}"
            for sq in subquery_answers
        ]
        return "\n\n".join(sections)
