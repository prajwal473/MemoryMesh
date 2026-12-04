"""Stage 7.2.2 deterministic, stateless GroundingValidator trust boundary."""

from collections.abc import Sequence
from datetime import date, datetime, timezone
import re
import unicodedata
from uuid import UUID

from app.conflict.detector import normalize_fact_value, normalize_subject_key
from app.conflict.registry import (
    DEFAULT_PREDICATE_REGISTRY,
    PredicateRegistry,
    normalize_predicate_key,
)
from app.intelligence.models import (
    CLASSIFICATION_TO_EVIDENCE_ROLE,
    AnswerCitation,
    ClaimKind,
    ClaimTemporalStatus,
    EvidenceBundle,
    EvidenceConflictEntry,
    EvidenceFactEntry,
    EvidenceRole,
    PartialTemporalCoverageNote,
    PromptBundle,
    ProposedAnswerPayload,
    ProposedClaim,
    QuestionPlan,
    RejectedClaim,
    RejectionReason,
    SubQueryEvidence,
    SubQuerySpec,
    ValidatedClaim,
    ValidationReport,
    _VALIDATED_ROLE_RULES,
)
from app.intelligence.prompts import (
    _CANONICAL_MONTH_NAMES,
    _MONTH_NUMBERS,
    _MONTH_PATTERN,
    _PARTIAL_YEAR_RANGE_RES,
    _conflict_involves_retracted,
    detect_bundle_partial_temporal_gaps,
    determine_llm_eligibility,
)
from app.models.conflict import ConflictStatus
from app.models.memory import ClaimIntent, ExtractedFact, FactStatus, TemporalBound, TemporalPrecision
from app.retrieval.models import FactTemporalClassification, RetrievalQuery, TemporalIntent
from app.retrieval.query_parser import parse_retrieval_query
from app.retrieval.ranking import make_as_of_envelope
from app.temporal.intervals import (
    OverlapCertainty,
    TemporalEnvelope,
    TemporalIntervalService,
    TemporalRelation,
)

_WHITESPACE_RE = re.compile(r"\s+")
_WORD_OR_NUM_RE = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")
_NUMBER_RE = re.compile(r"(?:[$€£]?\d+(?:[.,]\d+)?%?)")
_YEAR_TOKEN_RE = re.compile(r"\b((?:19|20|21)\d{2})\b")

# Exact calendar date patterns used to catch precision inflation (MONTH/YEAR -> EXACT day)
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MONTH_DAY_RE = re.compile(
    rf"\b(?P<month>{_MONTH_PATTERN})\s+(?P<day>[12]\d|3[01]|0?[1-9])(?:st|nd|rd|th)?(?:,?\s*(?P<year>(?:19|20|21)\d{{2}}))?\b",
    re.IGNORECASE,
)
_DAY_MONTH_RE = re.compile(
    rf"\b(?P<day>[12]\d|3[01]|0?[1-9])(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<month>{_MONTH_PATTERN})(?:,?\s*(?P<year>(?:19|20|21)\d{{2}}))?\b",
    re.IGNORECASE,
)
_SLASH_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/((?:19|20|21)\d{2})\b")

# Explicit month-year & preposition-gated standalone month detection
_ISO_MONTH_RE = re.compile(r"\b((?:19|20|21)\d{2})-(\d{2})\b")
_NAMED_MONTH_YEAR_RE = re.compile(
    rf"\b(?P<month>{_MONTH_PATTERN}),?\s+(?P<year>(?:19|20|21)\d{{2}})\b",
    re.IGNORECASE,
)
_PREP_MONTH_RE = re.compile(
    rf"\b(?:in|during|for|of|from|between|and|to|through|until|till|since|on|before|after)\s+(?P<month>{_MONTH_PATTERN})\b",
    re.IGNORECASE,
)

_COMPREHENSIVE_RANGE_MODIFIER_RE = re.compile(
    r"\b(?:entire|whole|all\s+of|throughout|full|every\s+month)\b",
    re.IGNORECASE,
)

# Month-pair range patterns covering bare leading-month delimiters without "from"
# (e.g., "January through March 2024", "January-March 2024", "January and March 2024")
_SINGLE_BOUND_ATOM = (
    rf"(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{4}}-\d{{2}}|{_MONTH_PATTERN},?\s+(?:19|20|21)\d{{2}}|(?:19|20|21)\d{{2}})"
)
_MONTH_PAIR_SPAN_RE = re.compile(
    rf"\b(?:(?P<prefix>from|between)\s+)?(?P<start_month>{_MONTH_PATTERN})"
    rf"(?:\s+(?P<delim_word>through|until|till|to|and)\s+|\s*(?P<delim_dash>-|–)\s*)"
    rf"(?P<end_month>{_MONTH_PATTERN}),?\s+(?P<year>(?:19|20|21)\d{{2}})\b",
    re.IGNORECASE,
)
_FULL_BOUND_PAIR_SEARCH_RE = re.compile(
    rf"\b(?:from\s+)?(?P<start>{_SINGLE_BOUND_ATOM})\s*(?:to|through|until|till|-|–)\s*(?P<end>{_SINGLE_BOUND_ATOM})\b",
    re.IGNORECASE,
)
_TWO_BOUND_THROUGH_RE = re.compile(
    rf"^(?:from\s+|in\s+|during\s+)?(?P<start>{_SINGLE_BOUND_ATOM})\s+(?:through|until|till)\s+(?P<end>{_SINGLE_BOUND_ATOM})\.?$",
    re.IGNORECASE,
)
_ALLOWED_TEMPORAL_WRAPPER_PREFIXES: frozenset[str] = frozenset(
    {"in", "on", "at", "during", "for"}
)

_MODALITY_LABELS_BY_STATUS: dict[ClaimTemporalStatus, frozenset[str]] = {
    ClaimTemporalStatus.CURRENT: frozenset(
        {"current", "currently", "present", "at present", "now", "ongoing", "current period"}
    ),
    ClaimTemporalStatus.HISTORICAL: frozenset(
        {
            "historical",
            "past",
            "in the past",
            "previous",
            "previously",
            "formerly",
            "recorded period",
            "during the recorded period",
        }
    ),
    ClaimTemporalStatus.FUTURE: frozenset(
        {"future", "upcoming", "planned", "scheduled"}
    ),
    ClaimTemporalStatus.TENTATIVE: frozenset(
        {"tentative", "tentatively", "unconfirmed"}
    ),
    ClaimTemporalStatus.UNCERTAIN_TIME: frozenset(
        {
            "uncertain",
            "uncertain time",
            "unknown",
            "unknown valid time",
            "possible",
            "possibly",
            "current possible",
        }
    ),
    ClaimTemporalStatus.NOT_APPLICABLE: frozenset(
        {"unresolved", "unresolved conflict", "not applicable", "n/a"}
    ),
}

# Closed set of grammatical/template words allowed in claim_statement beyond evidence fields.
_ALLOWED_STATEMENT_GRAMMAR_TOKENS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "after",
        "an",
        "and",
        "are",
        "as",
        "at",
        "based",
        "be",
        "been",
        "before",
        "between",
        "by",
        "conflict",
        "conflicting",
        "conflicts",
        "current",
        "currently",
        "date",
        "during",
        "end",
        "for",
        "former",
        "formerly",
        "from",
        "future",
        "had",
        "has",
        "have",
        "her",
        "hers",
        "his",
        "historical",
        "in",
        "info",
        "information",
        "into",
        "is",
        "it",
        "its",
        "may",
        "memory",
        "memories",
        "might",
        "month",
        "months",
        "my",
        "now",
        "of",
        "on",
        "ongoing",
        "or",
        "past",
        "period",
        "planned",
        "possibly",
        "possible",
        "present",
        "previous",
        "previously",
        "recorded",
        "remain",
        "remains",
        "s",
        "scheduled",
        "since",
        "started",
        "start",
        "still",
        "tentative",
        "tentatively",
        "that",
        "the",
        "their",
        "theirs",
        "there",
        "they",
        "through",
        "till",
        "time",
        "to",
        "uncertain",
        "unconfirmed",
        "unknown",
        "unresolved",
        "until",
        "upcoming",
        "user",
        "valid",
        "was",
        "were",
        "with",
        "year",
        "years",
        "you",
        "your",
    }
)

_PREDICATE_STATEMENT_INFLECTIONS: dict[str, frozenset[str]] = {
    "employer": frozenset(
        {"work", "works", "worked", "working", "employer", "employers", "employed", "company"}
    ),
    "location": frozenset(
        {"live", "lives", "lived", "living", "reside", "resides", "resided", "location", "based", "city"}
    ),
    "role": frozenset({"role", "roles", "title", "job", "occupation", "profession", "position"}),
    "marital_status": frozenset({"marital", "married", "spouse", "relationship", "status"}),
    "birth_date": frozenset({"birth", "born", "birthday", "dob", "date"}),
    "name": frozenset({"name", "full", "called"}),
    "allergic_to": frozenset({"allergic", "allergy", "allergies"}),
    "prefers": frozenset({"prefer", "prefers", "preferred", "preference", "like", "likes", "liked"}),
    "skill": frozenset({"skill", "skills", "proficient"}),
    "hobby": frozenset({"hobby", "hobbies"}),
    "speaks_language": frozenset({"speak", "speaks", "spoke", "spoken", "language", "languages"}),
}


def _normalize_term(raw: str) -> str:
    return _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", raw).strip()).casefold()


def _tokenize_words(text: str) -> set[str]:
    normalized = _normalize_term(text)
    tokens: set[str] = set()
    for tok in _WORD_OR_NUM_RE.findall(normalized):
        tokens.add(tok)
        if "_" in tok:
            for part in tok.split("_"):
                if part:
                    tokens.add(part)
    return tokens


def _fact_entry_to_extracted(entry: EvidenceFactEntry) -> ExtractedFact:
    return ExtractedFact(
        id=entry.fact_id,
        subject=entry.subject,
        predicate=entry.predicate,
        value=entry.value,
        status=entry.fact_status,
        intent=entry.fact_intent,
        valid_from=entry.valid_from,
        valid_until=entry.valid_until,
        temporal_start=entry.temporal_start,
        temporal_end=entry.temporal_end,
        is_ongoing=entry.is_ongoing,
        confidence=entry.confidence,
        evidence="provenance",
    )


def _extract_exact_dates_from_text(text: str) -> list[tuple[int | None, int, int]]:
    """Extract day-level date tuples (year_or_None, month, day) from free text."""
    results: list[tuple[int | None, int, int]] = []
    for m in _ISO_DATE_RE.finditer(text):
        results.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    for m in _MONTH_DAY_RE.finditer(text):
        month = _MONTH_NUMBERS[m.group("month").casefold()]
        day = int(m.group("day"))
        year = int(m.group("year")) if m.group("year") else None
        results.append((year, month, day))
    for m in _DAY_MONTH_RE.finditer(text):
        month = _MONTH_NUMBERS[m.group("month").casefold()]
        day = int(m.group("day"))
        year = int(m.group("year")) if m.group("year") else None
        results.append((year, month, day))
    for m in _SLASH_DATE_RE.finditer(text):
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= a <= 12:
            results.append((y, a, b))
        elif 1 <= b <= 12:
            results.append((y, b, a))
    return results


def _evidence_exact_calendar_dates(entry: EvidenceFactEntry) -> set[tuple[int, int, int]]:
    """Collect authoritative exact calendar (year, month, day) dates recorded on evidence."""
    dates: set[tuple[int, int, int]] = set()
    for dt in (entry.valid_from, entry.valid_until):
        if dt is not None:
            dates.add((dt.year, dt.month, dt.day))
    for bound in (entry.temporal_start, entry.temporal_end):
        if bound is not None and bound.precision is TemporalPrecision.EXACT:
            for dt in (bound.asserted_date, bound.earliest, bound.latest):
                if dt is not None:
                    dates.add((dt.year, dt.month, dt.day))
    return dates


def _has_any_exact_evidence_date(entry: EvidenceFactEntry) -> bool:
    return bool(_evidence_exact_calendar_dates(entry))


def _extract_month_refs(text: str) -> list[tuple[int | None, int]]:
    """Extract (year_or_None, month) references, including leading months in range pairs."""
    refs: list[tuple[int | None, int]] = []
    seen: set[tuple[int | None, int]] = set()

    def _add_ref(year: int | None, month: int) -> None:
        key = (year, month)
        if key not in seen:
            seen.add(key)
            refs.append(key)

    for m in _ISO_MONTH_RE.finditer(text):
        month = int(m.group(2))
        if 1 <= month <= 12:
            _add_ref(int(m.group(1)), month)
    for m in _NAMED_MONTH_YEAR_RE.finditer(text):
        _add_ref(int(m.group("year")), _MONTH_NUMBERS[m.group("month").casefold()])
    for m in _MONTH_PAIR_SPAN_RE.finditer(text):
        delim = (m.group("delim_word") or m.group("delim_dash") or "").casefold()
        start_raw = m.group("start_month")
        prefix = (m.group("prefix") or "").casefold()
        # Guard lowercase modal "may" unless preceded by from/between, capitalized, or clear range delimiter
        if (
            start_raw == "may"
            and not prefix
            and delim == "and"
        ):
            continue
        yr = int(m.group("year"))
        _add_ref(yr, _MONTH_NUMBERS[start_raw.casefold()])
        _add_ref(yr, _MONTH_NUMBERS[m.group("end_month").casefold()])
    for m in _PREP_MONTH_RE.finditer(text):
        month = _MONTH_NUMBERS[m.group("month").casefold()]
        if not any(existing_month == month for _, existing_month in refs):
            _add_ref(None, month)
    return refs


def _evidence_explicit_months(entry: EvidenceFactEntry) -> set[tuple[int, int]]:
    months: set[tuple[int, int]] = set()
    for dt in (entry.valid_from, entry.valid_until):
        if dt is not None:
            months.add((dt.year, dt.month))
    for bound in (entry.temporal_start, entry.temporal_end):
        if bound is not None and bound.precision in {
            TemporalPrecision.EXACT,
            TemporalPrecision.MONTH,
        }:
            for dt in (bound.asserted_date, bound.earliest, bound.latest):
                if dt is not None:
                    months.add((dt.year, dt.month))
    return months


def _rewrite_range_to_stage6(expr: str) -> str | None:
    """Normalize supported explicit range phrasing onto Stage 6 ``from X to Y`` syntax if complete."""
    cleaned = _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", expr).strip()).rstrip(".")
    if not cleaned:
        return None

    m_pair = _MONTH_PAIR_SPAN_RE.fullmatch(
        re.sub(r"^(?:in|during|for)\s+", "", cleaned, flags=re.IGNORECASE)
    )
    if m_pair:
        prefix = (m_pair.group("prefix") or "").casefold()
        delim = (m_pair.group("delim_word") or m_pair.group("delim_dash") or "").casefold()
        # Ambiguous "between X to Y" vs "January and March 2024" (without "between") -> reject
        if delim == "and" and prefix != "between":
            return None
        if prefix == "between" and delim != "and":
            return None
        sm = _MONTH_NUMBERS[m_pair.group("start_month").casefold()]
        em = _MONTH_NUMBERS[m_pair.group("end_month").casefold()]
        if sm >= em:
            return None
        yr = int(m_pair.group("year"))
        return f"from {_CANONICAL_MONTH_NAMES[sm]} {yr} to {_CANONICAL_MONTH_NAMES[em]} {yr}"

    m_two = _TWO_BOUND_THROUGH_RE.fullmatch(cleaned)
    if m_two:
        return f"from {m_two.group('start')} to {m_two.group('end')}"

    return None


def _parse_claim_temporal_envelope(
    expr: str,
    *,
    as_of: datetime,
    require_full_match: bool = True,
) -> TemporalEnvelope | None:
    """Use Stage 6 ``parse_retrieval_query`` to parse a temporal expression cleanly.

    When ``require_full_match`` is True, rejects expressions containing unparsed
    residual text around the extracted temporal constraint so prefixes like
    ``"January through"`` or suffixes like ``"until 2025"`` are never discarded.
    """
    cleaned = _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", expr).strip())
    if not cleaned:
        return None

    rewritten = _rewrite_range_to_stage6(cleaned)
    candidate_text = rewritten if rewritten is not None else cleaned

    if require_full_match and rewritten is None:
        # Reject ambiguous or reversed month pairs outright even before Stage 6 search
        stripped_prefix = re.sub(
            r"^(?:in|during|for)\s+", "", cleaned.rstrip("."), flags=re.IGNORECASE
        )
        m_pair = _MONTH_PAIR_SPAN_RE.search(stripped_prefix)
        if m_pair:
            prefix = (m_pair.group("prefix") or "").casefold()
            delim = (m_pair.group("delim_word") or m_pair.group("delim_dash") or "").casefold()
            sm = _MONTH_NUMBERS[m_pair.group("start_month").casefold()]
            em = _MONTH_NUMBERS[m_pair.group("end_month").casefold()]
            if delim == "and" and prefix != "between":
                return None
            if sm >= em:
                return None

    try:
        parsed: RetrievalQuery = parse_retrieval_query(
            f"events {candidate_text}",
            as_of=as_of,
        )
    except ValueError:
        return None
    if parsed.temporal_constraint is None:
        return None

    if require_full_match and rewritten is None:
        raw_matched = parsed.temporal_constraint.raw_expression
        if not raw_matched:
            return None
        match_idx = candidate_text.casefold().find(raw_matched.casefold())
        if match_idx < 0:
            return None
        before = candidate_text[:match_idx].strip(" ,")
        after = candidate_text[match_idx + len(raw_matched) :].strip(" ,.")
        if after:
            return None
        if before and before.casefold() not in _ALLOWED_TEMPORAL_WRAPPER_PREFIXES:
            return None

    return parsed.temporal_constraint.target_envelope


def _fact_supports_claim_envelope(
    *,
    fact_env: TemporalEnvelope,
    claim_env: TemporalEnvelope,
    temporal_service: TemporalIntervalService,
    entry: EvidenceFactEntry,
    as_of: datetime,
) -> bool:
    """Verify via TemporalIntervalService that evidence covers ``claim_env`` without inflation."""
    cmp = temporal_service.compare_detailed(fact_env, claim_env)
    if cmp.relation in {
        TemporalRelation.DISJOINT_BEFORE,
        TemporalRelation.DISJOINT_AFTER,
        TemporalRelation.UNKNOWN,
    }:
        return False

    # Precision check: coarse month/year fact bounds cannot be upgraded to exact date claims.
    if (
        claim_env.start_precision is TemporalPrecision.EXACT
        or claim_env.end_precision is TemporalPrecision.EXACT
    ) and not _has_any_exact_evidence_date(entry):
        return False

    # Start bound containment: evidence with unknown start cannot prove an explicit start bound.
    if claim_env.start_earliest is not None:
        if fact_env.start_earliest is None:
            return False
        if claim_env.start_earliest < fact_env.start_earliest:
            return False

    # End bound containment: closed historical fact cannot become open-ended ongoing.
    if claim_env.is_open_ended:
        if not fact_env.is_open_ended:
            return False
    elif claim_env.end_latest is not None and not fact_env.is_open_ended:
        if fact_env.end_latest is None or claim_env.end_latest > fact_env.end_latest:
            return False

    # Coarse non-full-unit YEAR bound ("sometime in 2024") cannot be narrowed to a specific month
    # or claimed as spanning the full year.
    if (
        fact_env.start_precision is TemporalPrecision.YEAR
        and not fact_env.start_covers_full_unit
        and (
            fact_env.end_precision is TemporalPrecision.UNKNOWN
            or (
                fact_env.end_precision is TemporalPrecision.YEAR
                and not fact_env.end_covers_full_unit
            )
        )
    ):
        if claim_env.start_precision in {TemporalPrecision.MONTH, TemporalPrecision.EXACT}:
            return False
        if claim_env.start_covers_full_unit or claim_env.end_covers_full_unit:
            return False

    # A CURRENT claim cannot assert a past closed interval ending strictly before as_of.
    if (
        entry.role is EvidenceRole.CONFIRMED_CURRENT
        and not claim_env.is_open_ended
        and claim_env.end_latest is not None
        and claim_env.end_latest < as_of
        and fact_env.is_open_ended
    ):
        return False

    return True


def _envelope_exceeds_constraint(
    *,
    claim_env: TemporalEnvelope,
    constrained_env: TemporalEnvelope | None,
) -> bool:
    """Return True when ``claim_env`` extends outside Stage 6's constrained window."""
    if constrained_env is None:
        return True
    if claim_env.start_earliest is not None:
        if (
            constrained_env.start_earliest is None
            or claim_env.start_earliest < constrained_env.start_earliest
        ):
            return True
    if claim_env.is_open_ended:
        if not constrained_env.is_open_ended:
            return True
    elif claim_env.end_latest is not None and not constrained_env.is_open_ended:
        if (
            constrained_env.end_latest is None
            or claim_env.end_latest > constrained_env.end_latest
        ):
            return True
    return False


def _text_triggers_partial_gap_overclaim(
    text: str,
    *,
    gap: PartialTemporalCoverageNote,
    as_of: datetime,
) -> bool:
    """Detect when text claims full/uncovered temporal coverage despite a partial gap."""
    norm_text = _normalize_term(text)
    norm_req = _normalize_term(gap.requested_expression)
    if norm_req and norm_req in norm_text and len(norm_req) >= 6:
        return True

    for pat in _PARTIAL_YEAR_RANGE_RES:
        if pat.search(text):
            return True

    for m_pair in _MONTH_PAIR_SPAN_RE.finditer(text):
        delim = (m_pair.group("delim_word") or m_pair.group("delim_dash") or "").casefold()
        prefix = (m_pair.group("prefix") or "").casefold()
        if m_pair.group("start_month") == "may" and not prefix and delim == "and":
            continue
        yr = int(m_pair.group("year"))
        sm = _MONTH_NUMBERS[m_pair.group("start_month").casefold()]
        em = _MONTH_NUMBERS[m_pair.group("end_month").casefold()]
        if sm >= em or (delim == "and" and prefix != "between"):
            return True
        pair_env = _parse_claim_temporal_envelope(m_pair.group(0), as_of=as_of)
        if pair_env is None or _envelope_exceeds_constraint(
            claim_env=pair_env,
            constrained_env=gap.constrained_envelope,
        ):
            return True

    for m_full in _FULL_BOUND_PAIR_SEARCH_RE.finditer(text):
        full_env = _parse_claim_temporal_envelope(
            f"from {m_full.group('start')} to {m_full.group('end')}",
            as_of=as_of,
        )
        if full_env is None or _envelope_exceeds_constraint(
            claim_env=full_env,
            constrained_env=gap.constrained_envelope,
        ):
            return True

    claim_env = _parse_claim_temporal_envelope(text, as_of=as_of, require_full_match=False)
    if claim_env is not None and _envelope_exceeds_constraint(
        claim_env=claim_env,
        constrained_env=gap.constrained_envelope,
    ):
        return True

    # Check if text references uncovered month names from the gap's uncovered span
    uncovered_months = {
        _MONTH_NUMBERS[tok]
        for tok in _WORD_OR_NUM_RE.findall(_normalize_term(gap.uncovered_description))
        if tok in _MONTH_NUMBERS
    }
    if uncovered_months:
        mentioned_months = {m for _, m in _extract_month_refs(text)}
        if mentioned_months & uncovered_months:
            return True

    if _COMPREHENSIVE_RANGE_MODIFIER_RE.search(text):
        return True

    return False


def _subject_matches_query_hints(
    *,
    subject: str,
    candidate_values: Sequence[str],
    subject_hints: Sequence[str],
) -> bool:
    """Verify an evidence subject (or lexical-entity value) aligns with RetrievalQuery subject_hints."""
    if not subject_hints:
        return True

    norm_subj = normalize_subject_key(subject)
    norm_hints = tuple(normalize_subject_key(h) for h in subject_hints)
    if norm_subj in norm_hints:
        return True

    subj_tokens = _tokenize_words(subject)
    if any(bool(subj_tokens & _tokenize_words(h)) for h in norm_hints):
        return True

    # If the user explicitly queried a first-person subject ("user"), another entity subject cannot substitute.
    if "user" in norm_hints:
        return False

    # Preserve lexical entity fallback (e.g., "Who works at Acme?" captures "acme" in subject_hints):
    # permit only when every explicit hint token maps onto the cited evidence's value(s).
    value_tokens: set[str] = set()
    value_norms: set[str] = set()
    for val in candidate_values:
        value_tokens.update(_tokenize_words(val))
        value_norms.add(normalize_fact_value(val))

    if not value_norms:
        return False

    return all(
        (h in value_norms or bool(_tokenize_words(h) & value_tokens))
        for h in norm_hints
    )


def _predicate_matches_query_hints(
    *,
    predicate: str,
    canonical_predicate: str | None,
    query: RetrievalQuery,
    registry: PredicateRegistry,
) -> bool:
    """Verify an evidence predicate aligns with RetrievalQuery predicate_hints when populated."""
    if not query.predicate_hints:
        return True

    hint_canons = {registry.canonicalize(h) for h in query.predicate_hints}
    hint_surfaces = {
        normalize_predicate_key(s) for s in query.predicate_surface_keys
    } | hint_canons

    candidates = [predicate]
    if canonical_predicate is not None:
        candidates.append(canonical_predicate)

    for cand in candidates:
        if registry.canonicalize(cand) in hint_canons:
            return True
        if normalize_predicate_key(cand) in hint_surfaces:
            return True
    return False


class GroundingValidator:
    """Stateless deterministic trust boundary validating ProposedClaims against EvidenceBundle."""

    def __init__(
        self,
        *,
        predicate_registry: PredicateRegistry = DEFAULT_PREDICATE_REGISTRY,
        temporal_service: TemporalIntervalService | None = None,
    ) -> None:
        if not isinstance(predicate_registry, PredicateRegistry):
            raise TypeError("predicate_registry must be a PredicateRegistry instance.")
        if temporal_service is not None and not isinstance(
            temporal_service, TemporalIntervalService
        ):
            raise TypeError("temporal_service must be a TemporalIntervalService instance.")
        self._registry = predicate_registry
        self._temporal_service = temporal_service or TemporalIntervalService()

    def validate(
        self,
        plan: QuestionPlan,
        evidence_bundle: EvidenceBundle,
        proposed_payload: ProposedAnswerPayload,
        *,
        prompt_bundle: PromptBundle | None = None,
        eligible_subquery_indices: Sequence[int] | None = None,
        partial_temporal_gaps: Sequence[PartialTemporalCoverageNote] | None = None,
    ) -> ValidationReport:
        """Independently validate every proposed claim without trusting LLM prose."""
        if not isinstance(plan, QuestionPlan):
            raise TypeError("plan must be a QuestionPlan instance.")
        if not isinstance(evidence_bundle, EvidenceBundle):
            raise TypeError("evidence_bundle must be an EvidenceBundle instance.")
        if not isinstance(proposed_payload, ProposedAnswerPayload):
            raise TypeError("proposed_payload must be a ProposedAnswerPayload instance.")
        if evidence_bundle.plan != plan:
            raise ValueError("evidence_bundle.plan must match QuestionPlan.")

        if prompt_bundle is not None and not isinstance(prompt_bundle, PromptBundle):
            raise TypeError("prompt_bundle must be a PromptBundle instance or None.")

        eligible_set = self._resolve_eligible_indices(
            plan=plan,
            evidence_bundle=evidence_bundle,
            prompt_bundle=prompt_bundle,
            eligible_subquery_indices=eligible_subquery_indices,
        )
        gap_map = self._resolve_gap_map(
            plan=plan,
            prompt_bundle=prompt_bundle,
            partial_temporal_gaps=partial_temporal_gaps,
        )

        # Global provenance maps built purely from trusted EvidenceBundle buckets
        non_retracted_map: dict[UUID, EvidenceFactEntry] = {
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
        retracted_ids = evidence_bundle.retracted_fact_ids
        open_conflicts_map = {
            c.conflict_id: c for c in evidence_bundle.open_conflicts
        }
        resolved_conflicts_map = {
            c.conflict_id: c for c in evidence_bundle.resolved_conflicts
        }
        all_conflicts_map: dict[UUID, EvidenceConflictEntry] = {
            **open_conflicts_map,
            **resolved_conflicts_map,
        }

        validated: list[ValidatedClaim] = []
        rejected: list[RejectedClaim] = []

        for claim in proposed_payload.claims:
            outcome = self._validate_claim(
                claim=claim,
                plan=plan,
                evidence_bundle=evidence_bundle,
                eligible_set=eligible_set,
                gap_map=gap_map,
                non_retracted_map=non_retracted_map,
                retracted_ids=retracted_ids,
                open_conflicts_map=open_conflicts_map,
                all_conflicts_map=all_conflicts_map,
            )
            if isinstance(outcome, ValidatedClaim):
                validated.append(outcome)
            else:
                rejected.append(outcome)

        all_rejected = bool(rejected) and not validated
        return ValidationReport(
            validated_claims=tuple(validated),
            rejected_claims=tuple(rejected),
            all_eligible_claims_rejected=all_rejected,
        )

    @staticmethod
    def _resolve_eligible_indices(
        *,
        plan: QuestionPlan,
        evidence_bundle: EvidenceBundle,
        prompt_bundle: PromptBundle | None,
        eligible_subquery_indices: Sequence[int] | None,
    ) -> frozenset[int]:
        subquery_count = len(plan.sub_queries)
        computed_eligible = determine_llm_eligibility(plan, evidence_bundle)

        if prompt_bundle is not None:
            for idx in prompt_bundle.eligible_subquery_indices:
                if idx >= subquery_count:
                    raise ValueError(
                        f"prompt_bundle eligible_subquery_index {idx} exceeds subquery count {subquery_count}."
                    )
                if plan.sub_queries[idx].is_ambiguous_follow_up:
                    raise ValueError(
                        f"Ambiguous follow-up subquery {idx} cannot appear in prompt_bundle.eligible_subquery_indices."
                    )

        if eligible_subquery_indices is None:
            if prompt_bundle is not None:
                return frozenset(prompt_bundle.eligible_subquery_indices)
            return frozenset(computed_eligible)

        if isinstance(eligible_subquery_indices, (str, bytes)):
            raise TypeError("eligible_subquery_indices must be a sequence of integers.")
        normalized: list[int] = []
        seen: set[int] = set()
        for raw_idx in eligible_subquery_indices:
            if type(raw_idx) is not int:
                raise ValueError("eligible_subquery_indices entries must be int, not bool.")
            if not (0 <= raw_idx < subquery_count):
                raise ValueError(
                    f"eligible_subquery_index {raw_idx} out of range [0, {subquery_count})."
                )
            if plan.sub_queries[raw_idx].is_ambiguous_follow_up:
                raise ValueError(
                    f"Ambiguous follow-up subquery {raw_idx} cannot be marked eligible."
                )
            if raw_idx in seen:
                raise ValueError(f"Duplicate eligible_subquery_index {raw_idx}.")
            seen.add(raw_idx)
            normalized.append(raw_idx)

        if prompt_bundle is not None and tuple(sorted(normalized)) != tuple(
            sorted(prompt_bundle.eligible_subquery_indices)
        ):
            raise ValueError(
                "eligible_subquery_indices disagrees with prompt_bundle.eligible_subquery_indices."
            )
        return frozenset(normalized)

    @staticmethod
    def _resolve_gap_map(
        *,
        plan: QuestionPlan,
        prompt_bundle: PromptBundle | None,
        partial_temporal_gaps: Sequence[PartialTemporalCoverageNote] | None,
    ) -> dict[int, PartialTemporalCoverageNote]:
        subquery_count = len(plan.sub_queries)
        if partial_temporal_gaps is None:
            gaps = (
                prompt_bundle.partial_temporal_gaps
                if prompt_bundle is not None
                else detect_bundle_partial_temporal_gaps(plan)
            )
        else:
            gaps = partial_temporal_gaps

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

        if prompt_bundle is not None and partial_temporal_gaps is not None:
            prompt_map = {
                g.sub_question_index: g for g in prompt_bundle.partial_temporal_gaps
            }
            if gap_map != prompt_map:
                raise ValueError(
                    "partial_temporal_gaps disagrees with prompt_bundle.partial_temporal_gaps."
                )
        return gap_map

    @staticmethod
    def _reject(
        claim: ProposedClaim,
        reason: RejectionReason,
        detail: str,
    ) -> RejectedClaim:
        return RejectedClaim(proposed_claim=claim, reason=reason, detail=detail)

    def _validate_claim(
        self,
        *,
        claim: ProposedClaim,
        plan: QuestionPlan,
        evidence_bundle: EvidenceBundle,
        eligible_set: frozenset[int],
        gap_map: dict[int, PartialTemporalCoverageNote],
        non_retracted_map: dict[UUID, EvidenceFactEntry],
        retracted_ids: frozenset[UUID],
        open_conflicts_map: dict[UUID, EvidenceConflictEntry],
        all_conflicts_map: dict[UUID, EvidenceConflictEntry],
    ) -> ValidatedClaim | RejectedClaim:
        idx = claim.sub_question_index
        if idx < 0 or idx >= len(plan.sub_queries):
            return self._reject(
                claim,
                RejectionReason.INVALID_SUBQUERY_INDEX,
                f"Subquery index {idx} does not exist in QuestionPlan.",
            )

        spec = plan.sub_queries[idx]
        if spec.is_ambiguous_follow_up:
            return self._reject(
                claim,
                RejectionReason.AMBIGUOUS_FOLLOW_UP_UNRESOLVED,
                f"Subquery {idx} is an unresolved ambiguous follow-up and cannot assert claims.",
            )

        if idx not in eligible_set:
            return self._reject(
                claim,
                RejectionReason.INVALID_SUBQUERY_INDEX,
                f"Subquery {idx} was not in the eligible subquery set.",
            )

        sub_ev = evidence_bundle.subquery_evidence[idx]
        gap = gap_map.get(idx)

        if claim.claim_kind is ClaimKind.INSUFFICIENT_EVIDENCE_NOTICE:
            return self._reject(
                claim,
                RejectionReason.MISSING_CITATION,
                "insufficient_evidence_notice must be reported via insufficient_subquery_indices, not validated claims.",
            )

        if claim.claim_kind is ClaimKind.UNRESOLVED_CONFLICT_NOTICE:
            return self._validate_conflict_notice(
                claim=claim,
                spec=spec,
                sub_ev=sub_ev,
                as_of=plan.as_of,
                gap=gap,
                non_retracted_map=non_retracted_map,
                retracted_ids=retracted_ids,
                open_conflicts_map=open_conflicts_map,
                all_conflicts_map=all_conflicts_map,
            )

        return self._validate_assertion_claim(
            claim=claim,
            spec=spec,
            sub_ev=sub_ev,
            as_of=plan.as_of,
            gap=gap,
            non_retracted_map=non_retracted_map,
            retracted_ids=retracted_ids,
        )

    def _validate_conflict_notice(
        self,
        *,
        claim: ProposedClaim,
        spec: SubQuerySpec,
        sub_ev: SubQueryEvidence,
        as_of: datetime,
        gap: PartialTemporalCoverageNote | None,
        non_retracted_map: dict[UUID, EvidenceFactEntry],
        retracted_ids: frozenset[UUID],
        open_conflicts_map: dict[UUID, EvidenceConflictEntry],
        all_conflicts_map: dict[UUID, EvidenceConflictEntry],
    ) -> ValidatedClaim | RejectedClaim:
        if not claim.cited_conflict_ids:
            return self._reject(
                claim,
                RejectionReason.MISSING_CITATION,
                "UNRESOLVED_CONFLICT_NOTICE requires at least one cited_conflict_id.",
            )

        if claim.temporal_status is not ClaimTemporalStatus.NOT_APPLICABLE:
            return self._reject(
                claim,
                RejectionReason.TEMPORAL_ROLE_MISMATCH,
                f"UNRESOLVED_CONFLICT_NOTICE requires temporal_status='not_applicable', got {claim.temporal_status.value!r}.",
            )

        sub_open_set = set(sub_ev.open_conflict_ids)
        cited_conflicts: list[EvidenceConflictEntry] = []

        for cid in claim.cited_conflict_ids:
            conflict = all_conflicts_map.get(cid)
            if conflict is None:
                return self._reject(
                    claim,
                    RejectionReason.UNKNOWN_EVIDENCE_ID,
                    f"Cited conflict_id {cid} does not exist in evidence bundle.",
                )
            if _conflict_involves_retracted(conflict, retracted_ids):
                return self._reject(
                    claim,
                    RejectionReason.RETRACTED_EVIDENCE_CITED,
                    f"Cited conflict_id {cid} involves retracted evidence and cannot be surfaced.",
                )
            if cid not in open_conflicts_map or conflict.status is not ConflictStatus.OPEN:
                return self._reject(
                    claim,
                    RejectionReason.CONFLICTING_FACT_ASSERTED,
                    f"Cited conflict_id {cid} is not an OPEN unresolved conflict.",
                )
            if cid not in sub_open_set:
                return self._reject(
                    claim,
                    RejectionReason.CROSS_SUBQUERY_CITATION,
                    f"Cited conflict_id {cid} belongs to a different subquery.",
                )
            cited_conflicts.append(conflict)

        anchor_conflict = cited_conflicts[0]
        anchor_subj_norm = normalize_subject_key(anchor_conflict.subject)
        anchor_pred_canon = self._registry.canonicalize(anchor_conflict.predicate)

        # Verify conflict relevance to this subquery's parsed RetrievalQuery hints
        if not _subject_matches_query_hints(
            subject=anchor_conflict.subject,
            candidate_values=(
                anchor_conflict.existing_participant.value,
                anchor_conflict.incoming_participant.value,
            ),
            subject_hints=spec.retrieval_query.subject_hints,
        ) or not _predicate_matches_query_hints(
            predicate=anchor_conflict.predicate,
            canonical_predicate=anchor_pred_canon,
            query=spec.retrieval_query,
            registry=self._registry,
        ):
            return self._reject(
                claim,
                RejectionReason.UNSUPPORTED_SUBJECT_OR_PREDICATE,
                f"Cited conflict_id {anchor_conflict.conflict_id} is irrelevant to the subquery subject or predicate.",
            )

        for conflict in cited_conflicts[1:]:
            if (
                normalize_subject_key(conflict.subject) != anchor_subj_norm
                or self._registry.canonicalize(conflict.predicate) != anchor_pred_canon
            ):
                return self._reject(
                    claim,
                    RejectionReason.UNSUPPORTED_SUBJECT_OR_PREDICATE,
                    "Cited conflicts cannot combine different subjects or predicates into one notice.",
                )

        if claim.subject is not None and _normalize_term(claim.subject) != _normalize_term(
            anchor_conflict.subject
        ):
            return self._reject(
                claim,
                RejectionReason.UNSUPPORTED_SUBJECT_OR_PREDICATE,
                f"Proposed conflict subject does not match conflict subject on {anchor_conflict.conflict_id}.",
            )

        if (
            claim.predicate is not None
            and self._registry.canonicalize(claim.predicate) != anchor_pred_canon
            and normalize_predicate_key(claim.predicate)
            != normalize_predicate_key(anchor_conflict.predicate)
        ):
            return self._reject(
                claim,
                RejectionReason.UNSUPPORTED_SUBJECT_OR_PREDICATE,
                f"Proposed conflict predicate does not match canonical predicate {anchor_pred_canon!r}.",
            )

        # Ensure conflict notice never silently picks one participant's value as a winner
        if claim.value is not None:
            proposed_val_norm = normalize_fact_value(claim.value)
            part_values = {
                normalize_fact_value(anchor_conflict.existing_participant.value),
                normalize_fact_value(anchor_conflict.incoming_participant.value),
            }
            if len(part_values) > 1 and proposed_val_norm in part_values:
                return self._reject(
                    claim,
                    RejectionReason.CONFLICTING_FACT_ASSERTED,
                    "UNRESOLVED_CONFLICT_NOTICE cannot endorse one competing value as settled truth.",
                )

        sub_fact_set = set(sub_ev.fact_ids)
        sub_retracted_set = set(sub_ev.retracted_fact_ids)
        participant_ids = {
            p.fact_id
            for c in cited_conflicts
            for p in (c.existing_participant, c.incoming_participant)
        }
        citations: list[AnswerCitation] = []

        for fid in claim.cited_fact_ids:
            if fid in retracted_ids or fid in sub_retracted_set:
                return self._reject(
                    claim,
                    RejectionReason.RETRACTED_EVIDENCE_CITED,
                    "Cited fact involves retracted evidence.",
                )
            entry = non_retracted_map.get(fid)
            if entry is None:
                return self._reject(
                    claim,
                    RejectionReason.UNKNOWN_EVIDENCE_ID,
                    f"Cited fact_id {fid} does not exist in evidence bundle.",
                )
            if fid not in sub_fact_set:
                return self._reject(
                    claim,
                    RejectionReason.CROSS_SUBQUERY_CITATION,
                    f"Cited fact_id {fid} belongs to a different subquery.",
                )
            if fid not in participant_ids:
                return self._reject(
                    claim,
                    RejectionReason.UNSUPPORTED_SUBJECT_OR_PREDICATE,
                    f"Cited fact_id {fid} is not a participant of the cited open conflict(s).",
                )
            if entry.role is not EvidenceRole.CONFLICTING_UNRESOLVED:
                return self._reject(
                    claim,
                    RejectionReason.TEMPORAL_ROLE_MISMATCH,
                    f"Conflict notice fact_id {fid} must hold role 'conflicting_unresolved'.",
                )
            citations.append(self._to_citation(entry))

        if claim.temporal_expression is not None:
            norm_texpr = _normalize_term(claim.temporal_expression)
            if (
                norm_texpr not in _MODALITY_LABELS_BY_STATUS[ClaimTemporalStatus.NOT_APPLICABLE]
            ):
                if gap is not None and _text_triggers_partial_gap_overclaim(
                    claim.temporal_expression, gap=gap, as_of=as_of
                ):
                    return self._reject(
                        claim,
                        RejectionReason.PARTIAL_RANGE_OVERCLAIM,
                        "Proposed temporal_expression overclaims an unverified partial coverage span.",
                    )
                allowed_conflict_labels = {
                    _normalize_term(lbl)
                    for c in cited_conflicts
                    for lbl in (
                        c.existing_participant.temporal_label,
                        c.incoming_participant.temporal_label,
                    )
                    if lbl is not None
                }
                if norm_texpr not in allowed_conflict_labels:
                    return self._reject(
                        claim,
                        RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
                        "Proposed conflict temporal_expression is unsupported by conflict metadata.",
                    )

        if claim.claim_statement is not None:
            competing_norms = tuple(
                dict.fromkeys(
                    normalize_fact_value(v)
                    for c in cited_conflicts
                    for v in (c.existing_participant.value, c.incoming_participant.value)
                )
            )
            if len(competing_norms) > 1:
                stmt_norm = _normalize_term(claim.claim_statement)
                mentioned_competing = [
                    val for val in competing_norms if val in stmt_norm
                ]
                if len(mentioned_competing) == 1:
                    return self._reject(
                        claim,
                        RejectionReason.CONFLICTING_FACT_ASSERTED,
                        "UNRESOLVED_CONFLICT_NOTICE claim_statement cannot mention only one competing value without disclosing the other.",
                    )
            stmt_rejection = self._check_statement_grounding(
                claim=claim,
                statement=claim.claim_statement,
                subject=anchor_conflict.subject,
                predicate=anchor_conflict.predicate,
                canonical_predicate=anchor_pred_canon,
                allowed_values=tuple(
                    v
                    for c in cited_conflicts
                    for v in (c.existing_participant.value, c.incoming_participant.value)
                ),
                temporal_labels=tuple(
                    lbl
                    for c in cited_conflicts
                    for lbl in (
                        c.existing_participant.temporal_label,
                        c.incoming_participant.temporal_label,
                    )
                    if lbl is not None
                ),
                entry=None,
                fact_env=None,
                gap=gap,
                as_of=as_of,
            )
            if stmt_rejection is not None:
                return stmt_rejection

        return ValidatedClaim(
            sub_question_index=claim.sub_question_index,
            claim_kind=ClaimKind.UNRESOLVED_CONFLICT_NOTICE,
            subject=anchor_conflict.subject,
            canonical_predicate=anchor_pred_canon,
            value="unresolved conflict",
            temporal_status=ClaimTemporalStatus.NOT_APPLICABLE,
            temporal_label="unresolved conflict",
            role=EvidenceRole.CONFLICTING_UNRESOLVED,
            classification=FactTemporalClassification.CONFLICTING_UNRESOLVED,
            cited_fact_ids=claim.cited_fact_ids,
            cited_conflict_ids=claim.cited_conflict_ids,
            citations=tuple(citations),
        )

    def _validate_assertion_claim(
        self,
        *,
        claim: ProposedClaim,
        spec: SubQuerySpec,
        sub_ev: SubQueryEvidence,
        as_of: datetime,
        gap: PartialTemporalCoverageNote | None,
        non_retracted_map: dict[UUID, EvidenceFactEntry],
        retracted_ids: frozenset[UUID],
    ) -> ValidatedClaim | RejectedClaim:
        if not claim.cited_fact_ids:
            return self._reject(
                claim,
                RejectionReason.MISSING_CITATION,
                f"{claim.claim_kind.value} requires cited_fact_ids.",
            )

        if claim.cited_conflict_ids:
            return self._reject(
                claim,
                RejectionReason.CONFLICTING_FACT_ASSERTED,
                f"{claim.claim_kind.value} cannot reference cited_conflict_ids.",
            )

        sub_fact_set = set(sub_ev.fact_ids)
        sub_retracted_set = set(sub_ev.retracted_fact_ids)
        cited_entries: list[EvidenceFactEntry] = []

        for fid in claim.cited_fact_ids:
            if fid in retracted_ids or fid in sub_retracted_set:
                return self._reject(
                    claim,
                    RejectionReason.RETRACTED_EVIDENCE_CITED,
                    "Cited fact is retracted and cannot support any claim.",
                )
            entry = non_retracted_map.get(fid)
            if entry is None:
                return self._reject(
                    claim,
                    RejectionReason.UNKNOWN_EVIDENCE_ID,
                    f"Cited fact_id {fid} does not exist in evidence bundle.",
                )
            if fid not in sub_fact_set:
                return self._reject(
                    claim,
                    RejectionReason.CROSS_SUBQUERY_CITATION,
                    f"Cited fact_id {fid} belongs to a different subquery.",
                )
            cited_entries.append(entry)

        # Reject any unresolved conflicting or retracted fact in assertions
        for entry in cited_entries:
            if entry.role is EvidenceRole.RETRACTED_AUDIT or entry.fact_status is FactStatus.RETRACTED:
                return self._reject(
                    claim,
                    RejectionReason.RETRACTED_EVIDENCE_CITED,
                    "Cited fact has RETRACTED status.",
                )
            if (
                entry.role is EvidenceRole.CONFLICTING_UNRESOLVED
                or entry.is_contradiction_participant
                or entry.fact_status is FactStatus.CONFLICTING
            ):
                return self._reject(
                    claim,
                    RejectionReason.CONFLICTING_FACT_ASSERTED,
                    "Unresolved conflicting evidence cannot support a factual or tentative assertion.",
                )

        # Prevent combining incompatible facts across multiple citations into one claim
        anchor = cited_entries[0]
        anchor_subj_norm = normalize_subject_key(anchor.subject)
        anchor_pred_canon = self._registry.canonicalize(anchor.canonical_predicate)
        anchor_val_norm = normalize_fact_value(anchor.value)
        anchor_env = self._temporal_service.to_envelope(_fact_entry_to_extracted(anchor))

        for entry in cited_entries[1:]:
            if (
                normalize_subject_key(entry.subject) != anchor_subj_norm
                or self._registry.canonicalize(entry.canonical_predicate) != anchor_pred_canon
            ):
                return self._reject(
                    claim,
                    RejectionReason.UNSUPPORTED_SUBJECT_OR_PREDICATE,
                    "Proposed claim combines cited facts with incompatible subject or predicate.",
                )
            if normalize_fact_value(entry.value) != anchor_val_norm:
                return self._reject(
                    claim,
                    RejectionReason.UNSUPPORTED_VALUE,
                    "Proposed claim combines cited facts with differing values.",
                )
            if entry.role is not anchor.role or entry.classification is not anchor.classification:
                return self._reject(
                    claim,
                    RejectionReason.TEMPORAL_ROLE_MISMATCH,
                    "Proposed claim combines cited facts with incompatible evidence roles or classifications.",
                )
            other_env = self._temporal_service.to_envelope(_fact_entry_to_extracted(entry))
            rel = self._temporal_service.compare(anchor_env, other_env)
            if rel in {TemporalRelation.DISJOINT_BEFORE, TemporalRelation.DISJOINT_AFTER}:
                return self._reject(
                    claim,
                    RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
                    "Proposed claim cannot merge temporally disjoint stints into one assertion.",
                )

        # Role / ClaimKind / TemporalStatus matrix checks
        if (
            anchor.role in {EvidenceRole.TENTATIVE, EvidenceRole.POSSIBLE_OR_UNCERTAIN}
            and claim.claim_kind is ClaimKind.FACT_ASSERTION
        ):
            return self._reject(
                claim,
                RejectionReason.TENTATIVE_AS_CONFIRMED,
                f"Evidence with role {anchor.role.value!r} cannot be promoted to fact_assertion.",
            )

        required_kind, allowed_temporal = _VALIDATED_ROLE_RULES[anchor.role]
        if claim.claim_kind is not required_kind:
            return self._reject(
                claim,
                RejectionReason.TEMPORAL_ROLE_MISMATCH,
                f"EvidenceRole {anchor.role.value!r} requires claim_kind {required_kind.value!r}, not {claim.claim_kind.value!r}.",
            )
        if claim.temporal_status not in allowed_temporal:
            return self._reject(
                claim,
                RejectionReason.TEMPORAL_ROLE_MISMATCH,
                f"EvidenceRole {anchor.role.value!r} cannot support temporal_status {claim.temporal_status.value!r}.",
            )

        # Structured slot matching: subject, predicate, value (no fuzzy/lexical similarity shortcuts)
        if claim.subject is None or _normalize_term(claim.subject) != _normalize_term(anchor.subject):
            return self._reject(
                claim,
                RejectionReason.UNSUPPORTED_SUBJECT_OR_PREDICATE,
                "Proposed subject does not match authoritative evidence subject.",
            )

        if claim.predicate is None or (
            self._registry.canonicalize(claim.predicate) != anchor_pred_canon
            and self._registry.canonicalize(claim.predicate)
            != self._registry.canonicalize(anchor.predicate)
            and normalize_predicate_key(claim.predicate)
            != normalize_predicate_key(anchor.predicate)
        ):
            return self._reject(
                claim,
                RejectionReason.UNSUPPORTED_SUBJECT_OR_PREDICATE,
                f"Proposed predicate does not match canonical predicate {anchor_pred_canon!r}.",
            )

        if claim.value is None or normalize_fact_value(claim.value) != anchor_val_norm:
            return self._reject(
                claim,
                RejectionReason.UNSUPPORTED_VALUE,
                "Proposed value does not match authoritative evidence value.",
            )

        # Verify cited fact is relevant to this subquery's parsed subject and predicate hints
        if not _subject_matches_query_hints(
            subject=anchor.subject,
            candidate_values=(anchor.value,),
            subject_hints=spec.retrieval_query.subject_hints,
        ) or not _predicate_matches_query_hints(
            predicate=anchor.predicate,
            canonical_predicate=anchor.canonical_predicate,
            query=spec.retrieval_query,
            registry=self._registry,
        ):
            return self._reject(
                claim,
                RejectionReason.UNSUPPORTED_SUBJECT_OR_PREDICATE,
                "Cited fact does not match the subquery's queried subject or predicate.",
            )

        # Temporal validation via TemporalIntervalService against as_of and query window
        as_of_query = RetrievalQuery(original_query="as_of", normalized_query="as_of", as_of=as_of)
        as_of_env = make_as_of_envelope(as_of_query)
        as_of_cmp = self._temporal_service.compare_detailed(anchor_env, as_of_env)

        if claim.temporal_status is ClaimTemporalStatus.CURRENT:
            if anchor.fact_intent is not ClaimIntent.ASSERT or anchor.fact_status in {
                FactStatus.EXPIRED,
                FactStatus.SUPERSEDED,
                FactStatus.TENTATIVE,
            }:
                return self._reject(
                    claim,
                    RejectionReason.TEMPORAL_ROLE_MISMATCH,
                    "Cited fact lifecycle status cannot support CURRENT claim.",
                )
            if as_of_cmp.relation in {
                TemporalRelation.DISJOINT_BEFORE,
                TemporalRelation.DISJOINT_AFTER,
            } or as_of_cmp.certainty is not OverlapCertainty.DEFINITE:
                return self._reject(
                    claim,
                    RejectionReason.TEMPORAL_ROLE_MISMATCH,
                    "Cited fact interval does not definitely span as_of for CURRENT claim.",
                )
        elif claim.temporal_status is ClaimTemporalStatus.FUTURE:
            if as_of_cmp.relation is TemporalRelation.DISJOINT_BEFORE:
                return self._reject(
                    claim,
                    RejectionReason.TEMPORAL_ROLE_MISMATCH,
                    "Evidence ending before as_of cannot support FUTURE claim.",
                )

        tc = spec.retrieval_query.temporal_constraint
        if tc is not None and tc.target_envelope is not None:
            tc_cmp = self._temporal_service.compare_detailed(anchor_env, tc.target_envelope)
            if tc_cmp.relation in {
                TemporalRelation.DISJOINT_BEFORE,
                TemporalRelation.DISJOINT_AFTER,
            }:
                return self._reject(
                    claim,
                    RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
                    "Cited evidence interval is temporally disjoint from the queried period.",
                )

        # Validate temporal_expression if supplied by Gemini
        if claim.temporal_expression is not None:
            texpr_rejection = self._validate_temporal_expression(
                claim=claim,
                entry=anchor,
                fact_env=anchor_env,
                gap=gap,
                as_of=as_of,
            )
            if texpr_rejection is not None:
                return texpr_rejection

        # Inspect claim_statement for ungrounded extra details, fabricated dates, or range overclaim
        if claim.claim_statement is not None:
            stmt_rejection = self._check_statement_grounding(
                claim=claim,
                statement=claim.claim_statement,
                subject=anchor.subject,
                predicate=anchor.predicate,
                canonical_predicate=anchor.canonical_predicate,
                allowed_values=(anchor.value,),
                temporal_labels=(anchor.temporal_label,),
                entry=anchor,
                fact_env=anchor_env,
                gap=gap,
                as_of=as_of,
            )
            if stmt_rejection is not None:
                return stmt_rejection

        expected_classification = anchor.classification
        if CLASSIFICATION_TO_EVIDENCE_ROLE[expected_classification] is not anchor.role:
            return self._reject(
                claim,
                RejectionReason.TEMPORAL_ROLE_MISMATCH,
                "Evidence classification does not align with role.",
            )

        citations = tuple(self._to_citation(entry) for entry in cited_entries)
        return ValidatedClaim(
            sub_question_index=claim.sub_question_index,
            claim_kind=claim.claim_kind,
            subject=anchor.subject,
            canonical_predicate=anchor.canonical_predicate,
            value=anchor.value,
            temporal_status=claim.temporal_status,
            temporal_label=anchor.temporal_label,
            role=anchor.role,
            classification=expected_classification,
            cited_fact_ids=claim.cited_fact_ids,
            cited_conflict_ids=(),
            citations=citations,
        )

    def _validate_temporal_expression(
        self,
        *,
        claim: ProposedClaim,
        entry: EvidenceFactEntry,
        fact_env: TemporalEnvelope,
        gap: PartialTemporalCoverageNote | None,
        as_of: datetime,
    ) -> RejectedClaim | None:
        expr = claim.temporal_expression
        assert expr is not None

        if gap is not None and _text_triggers_partial_gap_overclaim(
            expr, gap=gap, as_of=as_of
        ):
            return self._reject(
                claim,
                RejectionReason.PARTIAL_RANGE_OVERCLAIM,
                "Proposed temporal_expression implies coverage across an unverified partial range.",
            )

        # Reject invented exact calendar dates absent from authoritative EXACT evidence bounds
        exact_check = self._check_exact_dates_and_months(
            claim=claim,
            text=expr,
            entry=entry,
            fact_env=fact_env,
        )
        if exact_check is not None:
            return exact_check

        norm_expr = _normalize_term(expr)
        norm_label = _normalize_term(entry.temporal_label)

        if norm_expr in _MODALITY_LABELS_BY_STATUS.get(claim.temporal_status, frozenset()):
            if norm_expr == "ongoing" and entry.is_ongoing is False:
                return self._reject(
                    claim,
                    RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
                    "Claimed 'ongoing' temporal expression contradicts closed fact.",
                )
            return None

        claim_env = _parse_claim_temporal_envelope(expr, as_of=as_of)
        if claim_env is not None:
            if not _fact_supports_claim_envelope(
                fact_env=fact_env,
                claim_env=claim_env,
                temporal_service=self._temporal_service,
                entry=entry,
                as_of=as_of,
            ):
                return self._reject(
                    claim,
                    RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
                    "Proposed temporal_expression exceeds or conflicts with evidence temporal bounds.",
                )
            return None

        if norm_expr == norm_label and norm_expr != "unknown valid time":
            return None

        return self._reject(
            claim,
            RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
            "Proposed temporal_expression could not be verified against evidence temporal bounds.",
        )

    def _check_exact_dates_and_months(
        self,
        *,
        claim: ProposedClaim,
        text: str,
        entry: EvidenceFactEntry,
        fact_env: TemporalEnvelope,
    ) -> RejectedClaim | None:
        auth_exact = _evidence_exact_calendar_dates(entry)
        for yr, mo, dy in _extract_exact_dates_from_text(text):
            if not auth_exact:
                return self._reject(
                    claim,
                    RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
                    "Coarse or unknown evidence bounds cannot be upgraded to an exact calendar date.",
                )
            if yr is not None and (yr, mo, dy) not in auth_exact:
                return self._reject(
                    claim,
                    RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
                    "Proposed exact calendar date does not match authoritative evidence date.",
                )
            if yr is None and not any((ey, em, ed) for ey, em, ed in auth_exact if em == mo and ed == dy):
                return self._reject(
                    claim,
                    RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
                    "Proposed day-month expression does not match authoritative evidence date.",
                )

        # Reject month-level claims when evidence only holds non-full-unit YEAR precision or disjoint months.
        month_refs = _extract_month_refs(text)
        if month_refs:
            auth_months = _evidence_explicit_months(entry)
            is_uncertain_year = (
                fact_env.start_precision is TemporalPrecision.YEAR
                and not fact_env.start_covers_full_unit
                and (
                    fact_env.end_precision is TemporalPrecision.UNKNOWN
                    or (
                        fact_env.end_precision is TemporalPrecision.YEAR
                        and not fact_env.end_covers_full_unit
                    )
                )
            )
            if is_uncertain_year:
                return self._reject(
                    claim,
                    RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
                    "Year-uncertain evidence cannot support a specific month assertion.",
                )
            for ref_year, ref_month in month_refs:
                if ref_year is not None and (ref_year, ref_month) not in auth_months:
                    # Also allow if fact_env definitely spans that month via an envelope check
                    month_name = _CANONICAL_MONTH_NAMES[ref_month]
                    m_env = _parse_claim_temporal_envelope(
                        f"{month_name} {ref_year}",
                        as_of=datetime(ref_year, ref_month, 15, tzinfo=timezone.utc),
                    )
                    if m_env is None or not _fact_supports_claim_envelope(
                        fact_env=fact_env,
                        claim_env=m_env,
                        temporal_service=self._temporal_service,
                        entry=entry,
                        as_of=datetime(ref_year, ref_month, 15, tzinfo=timezone.utc),
                    ):
                        return self._reject(
                            claim,
                            RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
                            "Proposed month-year reference is outside evidence temporal bounds.",
                        )
                elif ref_year is None and not any(m == ref_month for _, m in auth_months):
                    return self._reject(
                        claim,
                        RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
                        "Proposed month reference is not grounded in evidence temporal bounds.",
                    )

        return None

    def _check_statement_grounding(
        self,
        *,
        claim: ProposedClaim,
        statement: str,
        subject: str,
        predicate: str,
        canonical_predicate: str,
        allowed_values: Sequence[str],
        temporal_labels: Sequence[str],
        entry: EvidenceFactEntry | None,
        fact_env: TemporalEnvelope | None,
        gap: PartialTemporalCoverageNote | None,
        as_of: datetime,
    ) -> RejectedClaim | None:
        if gap is not None and _text_triggers_partial_gap_overclaim(
            statement, gap=gap, as_of=as_of
        ):
            return self._reject(
                claim,
                RejectionReason.PARTIAL_RANGE_OVERCLAIM,
                "Proposed claim_statement implies full range coverage despite partial retrieval coverage.",
            )

        if entry is not None and fact_env is not None:
            exact_rej = self._check_exact_dates_and_months(
                claim=claim,
                text=statement,
                entry=entry,
                fact_env=fact_env,
            )
            if exact_rej is not None:
                return exact_rej

            for m_pair in _MONTH_PAIR_SPAN_RE.finditer(statement):
                delim = (m_pair.group("delim_word") or m_pair.group("delim_dash") or "").casefold()
                prefix = (m_pair.group("prefix") or "").casefold()
                if m_pair.group("start_month") == "may" and not prefix and delim == "and":
                    continue
                pair_env = _parse_claim_temporal_envelope(m_pair.group(0), as_of=as_of)
                if pair_env is None or not _fact_supports_claim_envelope(
                    fact_env=fact_env,
                    claim_env=pair_env,
                    temporal_service=self._temporal_service,
                    entry=entry,
                    as_of=as_of,
                ):
                    return self._reject(
                        claim,
                        RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
                        "Proposed claim_statement asserts an unsupported or ambiguous month range.",
                    )

            for m_full in _FULL_BOUND_PAIR_SEARCH_RE.finditer(statement):
                full_env = _parse_claim_temporal_envelope(
                    f"from {m_full.group('start')} to {m_full.group('end')}",
                    as_of=as_of,
                )
                if full_env is None or not _fact_supports_claim_envelope(
                    fact_env=fact_env,
                    claim_env=full_env,
                    temporal_service=self._temporal_service,
                    entry=entry,
                    as_of=as_of,
                ):
                    return self._reject(
                        claim,
                        RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
                        "Proposed claim_statement asserts a temporal range unsupported by cited evidence.",
                    )

            for m in _YEAR_TOKEN_RE.finditer(statement):
                yr = int(m.group(1))
                yr_env = _parse_claim_temporal_envelope(str(yr), as_of=as_of)
                if yr_env is not None:
                    cmp = self._temporal_service.compare_detailed(fact_env, yr_env)
                    if cmp.relation in {
                        TemporalRelation.DISJOINT_BEFORE,
                        TemporalRelation.DISJOINT_AFTER,
                        TemporalRelation.UNKNOWN,
                    }:
                        return self._reject(
                            claim,
                            RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
                            "Proposed claim_statement cites a year unsupported by cited evidence.",
                        )
                    if fact_env.start_earliest is not None and yr < fact_env.start_earliest.year:
                        return self._reject(
                            claim,
                            RejectionReason.UNSUPPORTED_TEMPORAL_DETAIL,
                            "Proposed claim_statement cites a year prior to cited evidence.",
                        )

        allowed_tokens: set[str] = set(_ALLOWED_STATEMENT_GRAMMAR_TOKENS)
        allowed_tokens.update(_tokenize_words(subject))
        allowed_tokens.update(_tokenize_words(predicate))
        allowed_tokens.update(_tokenize_words(canonical_predicate))
        spec_pred = self._registry.resolve(canonical_predicate)
        allowed_tokens.update(_tokenize_words(spec_pred.canonical_name))
        for alias in spec_pred.aliases:
            allowed_tokens.update(_tokenize_words(alias))
        allowed_tokens.update(
            _PREDICATE_STATEMENT_INFLECTIONS.get(spec_pred.canonical_name, frozenset())
        )
        for val in allowed_values:
            allowed_tokens.update(_tokenize_words(val))
        for lbl in temporal_labels:
            allowed_tokens.update(_tokenize_words(lbl))

        if claim.temporal_expression is not None:
            allowed_tokens.update(_tokenize_words(claim.temporal_expression))

        if entry is not None:
            for _, ev_month in _evidence_explicit_months(entry):
                allowed_tokens.add(_CANONICAL_MONTH_NAMES[ev_month].casefold())
            for bound in (entry.temporal_start, entry.temporal_end):
                if isinstance(bound, TemporalBound) and bound.raw_expression:
                    allowed_tokens.update(_tokenize_words(bound.raw_expression))
                if isinstance(bound, TemporalBound) and bound.earliest is not None:
                    allowed_tokens.add(str(bound.earliest.year))
                if isinstance(bound, TemporalBound) and bound.latest is not None:
                    allowed_tokens.add(str(bound.latest.year))
            for dt in (entry.valid_from, entry.valid_until):
                if dt is not None:
                    allowed_tokens.add(str(dt.year))

        allowed_numbers: set[str] = set()
        for source_text in (subject, predicate, *allowed_values, *temporal_labels):
            allowed_numbers.update(_NUMBER_RE.findall(source_text))
        if claim.temporal_expression is not None:
            allowed_numbers.update(_NUMBER_RE.findall(claim.temporal_expression))

        for num_tok in _NUMBER_RE.findall(statement):
            if num_tok not in allowed_numbers:
                if _YEAR_TOKEN_RE.fullmatch(num_tok) and num_tok in allowed_tokens:
                    continue
                return self._reject(
                    claim,
                    RejectionReason.UNGROUNDED_EXTRA_DETAILS,
                    "Proposed claim_statement introduces ungrounded numeric details.",
                )

        stmt_tokens = _tokenize_words(statement)
        extra_tokens = stmt_tokens - allowed_tokens
        if extra_tokens:
            return self._reject(
                claim,
                RejectionReason.UNGROUNDED_EXTRA_DETAILS,
                "Proposed claim_statement introduces ungrounded details absent from authoritative evidence fields.",
            )

        return None

    @staticmethod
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
