"""Stage 7.1 deterministic, bounded QuestionAnalyzer decomposing questions onto Stage 6 queries."""

from datetime import datetime, timezone
import re
import unicodedata

from app.conflict.registry import DEFAULT_PREDICATE_REGISTRY, PredicateRegistry
from app.intelligence.models import (
    MAX_SUB_QUERIES,
    ConversationContext,
    ConversationTurn,
    QuestionKind,
    QuestionPlan,
    SubQuerySpec,
)
from app.retrieval.models import RetrievalQuery, TemporalIntent
from app.retrieval.query_parser import parse_retrieval_query

_WHITESPACE_RE = re.compile(r"\s+")

_MONTH_NAME_PATTERN = (
    r"(?:january|jan|february|feb|march|mar|april|apr|may|june|jun|"
    r"july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec)"
)
_FULL_TEMPORAL_BOUND_PATTERN = (
    rf"(?:\d{{4}}-\d{{2}}-\d{{2}}(?:T\d{{2}}:\d{{2}}(?::\d{{2}}(?:\.\d{{1,6}})?)?(?:Z|[+-]\d{{2}}:\d{{2}}))?"
    rf"|\d{{4}}-\d{{2}}"
    rf"|{_MONTH_NAME_PATTERN},?\s+\d{{4}}"
    rf"|(?:19|20|21)\d{{2}})"
)
_TEMPORAL_BETWEEN_AND_RE = re.compile(
    rf"\bbetween\s+(?:{_FULL_TEMPORAL_BOUND_PATTERN}|{_MONTH_NAME_PATTERN})"
    rf"\s+and\s+{_FULL_TEMPORAL_BOUND_PATTERN}\b",
    re.IGNORECASE,
)

_HOW_COMPARE_RE = re.compile(
    r"^\s*how\s+(?:does|did|do|is|was|are|were)\s+(?P<left>.+?)\s+compare\s+(?:to|with)\s+(?P<right>.+?)[?.!\s]*$",
    re.IGNORECASE,
)
_COMPARE_VERB_RE = re.compile(
    r"^\s*compare\s+(?P<left>.+?)\s+(?:with|to|versus|vs\.?|and)\s+(?P<right>.+?)[?.!\s]*$",
    re.IGNORECASE,
)
_DIFF_BETWEEN_RE = re.compile(
    r"^\s*(?:what(?:'s|\s+is|\s+was)\s+the\s+difference\s+between|difference\s+between)\s+(?P<left>.+?)\s+and\s+(?P<right>.+?)[?.!\s]*$",
    re.IGNORECASE,
)
_VS_SPLIT_RE = re.compile(
    r"^(?P<left>.+?)\s+(?:vs\.?|versus)\s+(?P<right>.+?)[?.!\s]*$",
    re.IGNORECASE,
)

_QUESTION_MARK_SPLIT_RE = re.compile(r"\?\s+(?=\S)")
_SEMICOLON_SPLIT_RE = re.compile(r"\s*;\s*")
_CONJUNCTION_SPLIT_RE = re.compile(
    r"(?:,\s*(?:and|also|plus)\s+|\s+(?:and\s+also|and|also)\s+)",
    re.IGNORECASE,
)

_THIRD_PERSON_PRONOUN_RE = re.compile(
    r"\b(he|him|his|she|her|hers|they|them|their|theirs)\b",
    re.IGNORECASE,
)
_CLAUSE_STARTER_RE = re.compile(
    r"^(?:where|what|when|who|whom|which|why|how|do|did|does|is|are|was|were|has|have|had|can|tell|list|show)\b",
    re.IGNORECASE,
)
_ELLIPTICAL_PREFIX_RE = re.compile(
    r"^(?:(?:what|how)\s+about\b|(?:and(?:\s+also)?|also|or|plus)\b\s*)",
    re.IGNORECASE,
)
_LEADING_CONJUNCTION_RE = re.compile(
    r"^(?:and(?:\s+also)?|also|or|plus)\b[\s,:-]*(?=\S)",
    re.IGNORECASE,
)
_WHAT_HOW_ABOUT_RE = re.compile(r"^(?:what|how)\s+about\b", re.IGNORECASE)
_ONLY_TEMPORAL_OR_FILLER_RE = re.compile(
    r"^(?:(?:what|how)\s+about|and|or|in|on|at|since|during|for|before|after|previously|earlier|formerly|now|currently|today|that|it|this|more)+\s*[?.!]*$",
    re.IGNORECASE,
)


def _strip_leading_conjunction(clause: str) -> str:
    """Remove a discourse-only leading conjunction while keeping meaningful inner words."""
    stripped = _LEADING_CONJUNCTION_RE.sub("", clause.strip()).strip(" ,")
    return stripped if stripped else clause.strip()


def _normalize_question(raw: str) -> str:
    if not isinstance(raw, str):
        raise TypeError("question must be a string.")
    collapsed = _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", raw).strip())
    if not collapsed:
        raise ValueError("question cannot be empty or whitespace-only.")
    return collapsed


def _resolve_as_of(as_of: datetime | None) -> datetime:
    if as_of is None:
        return datetime.now(timezone.utc)
    if not isinstance(as_of, datetime):
        raise TypeError("as_of must be a timezone-aware datetime or None.")
    if as_of.tzinfo is None or as_of.tzinfo.utcoffset(as_of) is None:
        raise ValueError("as_of must be timezone-aware.")
    return as_of.astimezone(timezone.utc)


def _extract_comparative_sides(normalized: str) -> tuple[str, str] | None:
    """Detect comparative phrasing and return (left_clause, right_clause) when unambiguous."""
    # Guard against mistaking single temporal range ("between 2020 and 2023") for comparison.
    if _TEMPORAL_BETWEEN_AND_RE.search(normalized):
        match_between = _DIFF_BETWEEN_RE.match(normalized)
        if match_between:
            return None

    for pattern in (_HOW_COMPARE_RE, _COMPARE_VERB_RE, _DIFF_BETWEEN_RE, _VS_SPLIT_RE):
        match = pattern.match(normalized)
        if match:
            left = match.group("left").strip(" ,.?")
            right = match.group("right").strip(" ,.?")
            if left and right:
                return left, right
    return None


def _split_multi_clauses(normalized: str) -> tuple[str, ...]:
    """Split genuine multi-part clauses cleanly without breaking 'between X and Y' spans."""
    masked_spans: dict[str, str] = {}

    def _mask(match: re.Match[str]) -> str:
        token = f"__TEMP_SPAN_{len(masked_spans)}__"
        masked_spans[token] = match.group(0)
        return token

    protected = _TEMPORAL_BETWEEN_AND_RE.sub(_mask, normalized)

    # First split on explicit '?' boundaries or ';' boundaries.
    stage_one: list[str] = []
    for chunk in _QUESTION_MARK_SPLIT_RE.split(protected):
        for sub in _SEMICOLON_SPLIT_RE.split(chunk):
            cleaned = sub.strip()
            if cleaned:
                stage_one.append(cleaned)

    # Next split conjunction clauses inside each chunk when appropriate.
    final_clauses: list[str] = []
    for chunk in stage_one:
        parts = [p.strip(" ,?") for p in _CONJUNCTION_SPLIT_RE.split(chunk) if p.strip(" ,?")]
        if len(parts) <= 1:
            restored = chunk
            for token, original in masked_spans.items():
                restored = restored.replace(token, original)
            final_clauses.append(restored)
            continue

        restored_parts: list[str] = []
        for part in parts:
            restored = part
            for token, original in masked_spans.items():
                restored = restored.replace(token, original)
            restored_parts.append(restored)
        final_clauses.extend(restored_parts)

    return tuple(final_clauses)


def _should_accept_multi_split(
    clauses: tuple[str, ...],
    *,
    as_of: datetime,
    registry: PredicateRegistry,
) -> bool:
    """Confirm conjunction splits actually represent distinct sub-questions/targets."""
    if len(clauses) <= 1:
        return False

    if all(_CLAUSE_STARTER_RE.match(c) for c in clauses):
        return True

    parsed_parts: list[RetrievalQuery] = []
    for clause in clauses:
        try:
            parsed_parts.append(
                parse_retrieval_query(
                    _strip_leading_conjunction(clause),
                    as_of=as_of,
                    predicate_registry=registry,
                )
            )
        except ValueError:
            return False

    # Require every trailing clause after a conjunction to carry its own question starter,
    # explicit "what/how about" follow-up prefix, predicate, or temporal constraint rather
    # than a bare noun/entity tail (e.g. "Acme and Sons", "New York and San Francisco").
    for clause, parsed in zip(clauses[1:], parsed_parts[1:], strict=True):
        has_clause_signal = bool(
            _CLAUSE_STARTER_RE.match(clause)
            or _WHAT_HOW_ABOUT_RE.match(clause)
            or parsed.predicate_hints
            or parsed.temporal_intent is not TemporalIntent.ANY
        )
        if not has_clause_signal:
            return False

    if all(
        _CLAUSE_STARTER_RE.match(c) or _WHAT_HOW_ABOUT_RE.match(c)
        for c in clauses[1:]
    ):
        return True

    distinct_predicates = {p.predicate_hints for p in parsed_parts if p.predicate_hints}
    distinct_temporal = {
        (
            p.temporal_intent,
            None
            if p.temporal_constraint is None
            else p.temporal_constraint.raw_expression,
        )
        for p in parsed_parts
    }
    return len(distinct_predicates) >= 2 or len(distinct_temporal) >= 2


def _context_third_person_candidates(
    context: ConversationContext | None,
) -> tuple[str, ...]:
    """Return non-'user' candidate subjects from the most recent relevant turn."""
    if context is None or not context.turns:
        return ()
    for turn in reversed(context.turns):
        third_person = tuple(
            dict.fromkeys(
                subj for subj in turn.resolved_subjects if subj.casefold() != "user"
            )
        )
        if third_person:
            return third_person
    return ()


def _latest_turn(context: ConversationContext | None) -> ConversationTurn | None:
    return None if context is None else context.latest_turn


def _is_elliptical_followup(normalized: str, parsed: RetrievalQuery) -> bool:
    if _ELLIPTICAL_PREFIX_RE.match(normalized):
        return True
    if not parsed.predicate_hints and not parsed.subject_hints:
        if (
            parsed.temporal_intent
            in {
                TemporalIntent.CURRENT,
                TemporalIntent.HISTORICAL,
                TemporalIntent.POINT_OR_RANGE,
            }
            and not parsed.lexical_tokens
        ):
            return True
    return bool(_ONLY_TEMPORAL_OR_FILLER_RE.match(normalized))


class QuestionAnalyzer:
    """Deterministic Stage 7.1 analyzer converting questions into bounded QuestionPlans."""

    def __init__(
        self,
        *,
        predicate_registry: PredicateRegistry = DEFAULT_PREDICATE_REGISTRY,
        max_sub_queries: int = MAX_SUB_QUERIES,
    ) -> None:
        if type(max_sub_queries) is not int or not (1 <= max_sub_queries <= MAX_SUB_QUERIES):
            raise ValueError(
                f"max_sub_queries must be an int between 1 and {MAX_SUB_QUERIES}."
            )
        self._registry = predicate_registry
        self._max_sub_queries = max_sub_queries

    def analyze(
        self,
        question: str,
        *,
        as_of: datetime | None = None,
        context: ConversationContext | None = None,
        subject: str | None = None,
        predicate: str | None = None,
        limit_per_sub_query: int = 10,
        include_retracted_audit: bool = False,
    ) -> QuestionPlan:
        """Analyze ``question`` deterministically into a bounded ``QuestionPlan``."""
        normalized = _normalize_question(question)
        resolved_as_of = _resolve_as_of(as_of)
        notes: list[str] = []

        # 1. Comparative decomposition ("Compare X vs Y", "How does X compare to Y?")
        comparative = _extract_comparative_sides(normalized)
        if comparative is not None:
            specs, any_ambiguous = self._build_clause_specs(
                clauses=comparative,
                as_of=resolved_as_of,
                context=context,
                explicit_subject=subject,
                explicit_predicate=predicate,
                limit=limit_per_sub_query,
                include_retracted_audit=include_retracted_audit,
                notes=notes,
            )
            return QuestionPlan(
                original_question=question,
                normalized_question=normalized,
                question_kind=QuestionKind.COMPARATIVE,
                as_of=resolved_as_of,
                sub_queries=specs,
                is_ambiguous_follow_up=any_ambiguous,
                truncated_sub_queries=False,
                planning_notes=tuple(notes),
            )

        # 2. Multi-part decomposition (explicit ? / ; / validated conjunction splits)
        raw_clauses = _split_multi_clauses(normalized)
        if _QUESTION_MARK_SPLIT_RE.search(normalized) or ";" in normalized or _should_accept_multi_split(
            raw_clauses, as_of=resolved_as_of, registry=self._registry
        ):
            truncated = len(raw_clauses) > self._max_sub_queries
            selected_clauses = raw_clauses[: self._max_sub_queries]
            if truncated:
                notes.append(
                    f"Truncated {len(raw_clauses)} sub-questions to maximum {self._max_sub_queries}."
                )
            specs, any_ambiguous = self._build_clause_specs(
                clauses=selected_clauses,
                as_of=resolved_as_of,
                context=context,
                explicit_subject=subject,
                explicit_predicate=predicate,
                limit=limit_per_sub_query,
                include_retracted_audit=include_retracted_audit,
                notes=notes,
            )
            return QuestionPlan(
                original_question=question,
                normalized_question=normalized,
                question_kind=QuestionKind.MULTI_PART,
                as_of=resolved_as_of,
                sub_queries=specs,
                is_ambiguous_follow_up=any_ambiguous,
                truncated_sub_queries=truncated,
                planning_notes=tuple(notes),
            )

        # 3. Single or Follow-up question
        spec = self._analyze_single_clause(
            clause=normalized,
            as_of=resolved_as_of,
            context=context,
            prior_clause_query=None,
            explicit_subject=subject,
            explicit_predicate=predicate,
            limit=limit_per_sub_query,
            include_retracted_audit=include_retracted_audit,
        )
        if spec.ambiguity_note is not None:
            notes.append(spec.ambiguity_note)

        if spec.is_follow_up_resolved or spec.is_ambiguous_follow_up:
            kind = QuestionKind.FOLLOW_UP
        elif spec.retrieval_query.temporal_intent in {
            TemporalIntent.HISTORICAL,
            TemporalIntent.POINT_OR_RANGE,
        }:
            kind = QuestionKind.HISTORICAL
        else:
            kind = QuestionKind.SINGLE

        return QuestionPlan(
            original_question=question,
            normalized_question=normalized,
            question_kind=kind,
            as_of=resolved_as_of,
            sub_queries=(spec,),
            is_ambiguous_follow_up=spec.is_ambiguous_follow_up,
            truncated_sub_queries=False,
            planning_notes=tuple(notes),
        )

    def _build_clause_specs(
        self,
        *,
        clauses: tuple[str, ...],
        as_of: datetime,
        context: ConversationContext | None,
        explicit_subject: str | None,
        explicit_predicate: str | None,
        limit: int,
        include_retracted_audit: bool,
        notes: list[str],
    ) -> tuple[tuple[SubQuerySpec, ...], bool]:
        specs: list[SubQuerySpec] = []
        prior_query: RetrievalQuery | None = None
        any_ambiguous = False

        # First pass: locate any anchor clause that supplies explicit predicate/subject
        # so terse comparative clauses ("How does X compare to 2022?" or "Alice vs Bob's roles")
        # can inherit missing attribute without inventing new terms.
        anchor_subject: str | None = explicit_subject
        anchor_predicate: str | None = explicit_predicate
        for clause in clauses:
            probe = parse_retrieval_query(
                _strip_leading_conjunction(clause),
                as_of=as_of,
                subject=explicit_subject,
                predicate=explicit_predicate,
                limit=limit,
                include_retracted_audit=include_retracted_audit,
                predicate_registry=self._registry,
            )
            if anchor_subject is None and len(probe.subject_hints) == 1:
                anchor_subject = probe.subject_hints[0]
            if anchor_predicate is None and len(probe.predicate_hints) == 1:
                anchor_predicate = probe.predicate_hints[0]

        for clause in clauses:
            spec = self._analyze_single_clause(
                clause=clause,
                as_of=as_of,
                context=context,
                prior_clause_query=prior_query,
                anchor_subject=anchor_subject,
                anchor_predicate=anchor_predicate,
                explicit_subject=explicit_subject,
                explicit_predicate=explicit_predicate,
                limit=limit,
                include_retracted_audit=include_retracted_audit,
            )
            if spec.is_ambiguous_follow_up:
                any_ambiguous = True
            if spec.ambiguity_note is not None:
                notes.append(spec.ambiguity_note)
            specs.append(spec)
            prior_query = spec.retrieval_query

        return tuple(specs), any_ambiguous

    def _analyze_single_clause(
        self,
        *,
        clause: str,
        as_of: datetime,
        context: ConversationContext | None,
        prior_clause_query: RetrievalQuery | None,
        anchor_subject: str | None = None,
        anchor_predicate: str | None = None,
        explicit_subject: str | None = None,
        explicit_predicate: str | None = None,
        limit: int = 10,
        include_retracted_audit: bool = False,
    ) -> SubQuerySpec:
        parse_clause = _strip_leading_conjunction(clause)
        base_query = parse_retrieval_query(
            parse_clause,
            as_of=as_of,
            subject=explicit_subject,
            predicate=explicit_predicate,
            limit=limit,
            include_retracted_audit=include_retracted_audit,
            predicate_registry=self._registry,
        )

        resolved_subject = explicit_subject
        resolved_predicate = explicit_predicate
        is_follow_up_resolved = False
        is_ambiguous = False
        ambiguity_note: str | None = None

        has_pronoun = bool(_THIRD_PERSON_PRONOUN_RE.search(clause))
        elliptical = _is_elliptical_followup(clause, base_query)

        # Case 1: Third-person pronoun resolution within multi-clause or ConversationContext.
        if resolved_subject is None and not base_query.subject_hints and has_pronoun:
            if (
                prior_clause_query is not None
                and len(prior_clause_query.subject_hints) == 1
                and prior_clause_query.subject_hints[0].casefold() != "user"
            ):
                resolved_subject = prior_clause_query.subject_hints[0]
                is_follow_up_resolved = True
            else:
                candidates = _context_third_person_candidates(context)
                if len(candidates) == 1:
                    resolved_subject = candidates[0]
                    is_follow_up_resolved = True
                elif len(candidates) > 1:
                    is_ambiguous = True
                    ambiguity_note = (
                        "Follow-up pronoun is ambiguous across conversation subjects: "
                        + ", ".join(candidates)
                        + "."
                    )
                else:
                    is_ambiguous = True
                    ambiguity_note = (
                        "Follow-up pronoun has no unambiguous referent in conversation context."
                    )

        # Case 2: Terse intra-question carry-over (e.g., "Compare Alice and Bob's roles",
        # "How does my current role compare to 2022?").
        if (
            prior_clause_query is not None or anchor_predicate is not None
        ) and not is_ambiguous:
            if resolved_subject is None and not base_query.subject_hints and anchor_subject is not None:
                resolved_subject = anchor_subject
            if resolved_predicate is None and not base_query.predicate_hints and anchor_predicate is not None:
                # Only inherit predicate if the clause has a new subject or temporal focus.
                if (
                    base_query.subject_hints
                    or resolved_subject is not None
                    or base_query.temporal_intent is not TemporalIntent.ANY
                ):
                    resolved_predicate = anchor_predicate

        # Case 3: Elliptical conversation follow-up ("What about previously?", "And in 2022?",
        # "What about Alice?", "What about that?").
        elif elliptical and context is not None and not is_ambiguous:
            latest = _latest_turn(context)
            if latest is None:
                is_ambiguous = True
                ambiguity_note = "Follow-up question cannot be resolved: conversation context is empty."
            else:
                if resolved_subject is None and not base_query.subject_hints:
                    if len(latest.resolved_subjects) == 1:
                        resolved_subject = latest.resolved_subjects[0]
                        is_follow_up_resolved = True
                    elif len(latest.resolved_subjects) > 1:
                        is_ambiguous = True
                        ambiguity_note = (
                            "Follow-up subject is ambiguous across prior turn subjects: "
                            + ", ".join(latest.resolved_subjects)
                            + "."
                        )
                    else:
                        is_ambiguous = True
                        ambiguity_note = (
                            "Follow-up question has no prior subject in conversation context."
                        )

                if not is_ambiguous and resolved_predicate is None and not base_query.predicate_hints:
                    if len(latest.resolved_predicates) == 1:
                        resolved_predicate = latest.resolved_predicates[0]
                        is_follow_up_resolved = True
                    elif len(latest.resolved_predicates) > 1:
                        is_ambiguous = True
                        ambiguity_note = (
                            "Follow-up topic is ambiguous across prior predicates: "
                            + ", ".join(latest.resolved_predicates)
                            + "."
                        )
                    elif not base_query.lexical_tokens or _ONLY_TEMPORAL_OR_FILLER_RE.match(clause):
                        is_ambiguous = True
                        ambiguity_note = (
                            "Follow-up question has no unambiguous topic or predicate in context."
                        )

        elif elliptical and context is None and not is_ambiguous and prior_clause_query is None:
            if not base_query.predicate_hints and (
                not base_query.subject_hints or _ONLY_TEMPORAL_OR_FILLER_RE.match(clause)
            ):
                is_ambiguous = True
                ambiguity_note = (
                    "Elliptical follow-up cannot be resolved without conversation context."
                )

        if is_ambiguous:
            return SubQuerySpec(
                sub_question=clause,
                retrieval_query=base_query,
                is_follow_up_resolved=False,
                is_ambiguous_follow_up=True,
                ambiguity_note=ambiguity_note,
            )

        final_query = (
            base_query
            if resolved_subject == explicit_subject and resolved_predicate == explicit_predicate
            else parse_retrieval_query(
                parse_clause,
                as_of=as_of,
                subject=resolved_subject,
                predicate=resolved_predicate,
                limit=limit,
                include_retracted_audit=include_retracted_audit,
                predicate_registry=self._registry,
            )
        )
        return SubQuerySpec(
            sub_question=clause,
            retrieval_query=final_query,
            is_follow_up_resolved=is_follow_up_resolved,
            is_ambiguous_follow_up=False,
            ambiguity_note=None,
        )
