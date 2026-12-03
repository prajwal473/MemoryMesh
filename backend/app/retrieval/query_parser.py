"""Deterministic, Gemini-free query analyzer for Stage 6 memory retrieval."""

import calendar
from datetime import date, datetime, timezone
import re
import unicodedata

from app.conflict.detector import normalize_subject_key
from app.conflict.registry import (
    DEFAULT_PREDICATE_REGISTRY,
    PredicateRegistry,
    normalize_predicate_key,
)
from app.models.memory import TemporalBound, TemporalPrecision
from app.retrieval.models import RetrievalQuery, TemporalConstraint, TemporalIntent
from app.temporal.intervals import TemporalEnvelope

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")
_CAP_ENTITY_RE = re.compile(r"\b([A-Z][a-zA-Z0-9_-]*)(?:'s)?\b")
_POSSESSIVE_RE = re.compile(r"'s\b")

_MONTH_NAMES: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_SINGLE_TERM_PATTERN = (
    r"(?:\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:\d{2})"
    r"|\d{4}-\d{2}-\d{2}"
    r"|\d{4}-\d{2}"
    r"|(?:january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec),?\s+\d{4}"
    r"|(?:19|20|21)\d{2})"
)

_RANGE_BETWEEN_RE = re.compile(
    rf"\bbetween\s+(?P<start>{_SINGLE_TERM_PATTERN})\s+and\s+(?P<end>{_SINGLE_TERM_PATTERN})\b",
    re.IGNORECASE,
)
_RANGE_FROM_TO_RE = re.compile(
    rf"\bfrom\s+(?P<start>{_SINGLE_TERM_PATTERN})\s+(?:to|through|until|till|-|–)\s+(?P<end>{_SINGLE_TERM_PATTERN})\b",
    re.IGNORECASE,
)
_RANGE_DASH_RE = re.compile(
    rf"(?P<start>{_SINGLE_TERM_PATTERN})\s*(?:-|–|to)\s*(?P<end>{_SINGLE_TERM_PATTERN})\b",
    re.IGNORECASE,
)
_SINCE_RE = re.compile(
    rf"\bsince\s+(?P<start>{_SINGLE_TERM_PATTERN})\b",
    re.IGNORECASE,
)
_SINGLE_TERM_RE = re.compile(rf"(?P<term>{_SINGLE_TERM_PATTERN})\b", re.IGNORECASE)

_CURRENT_PHRASE_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bcurrently\s+working\b", re.IGNORECASE),
    re.compile(r"\bright\s+now\b", re.IGNORECASE),
    re.compile(r"\bat\s+present\b", re.IGNORECASE),
    re.compile(r"\bthese\s+days\b", re.IGNORECASE),
    re.compile(r"\bcurrently\b", re.IGNORECASE),
    re.compile(r"\bcurrent\b", re.IGNORECASE),
    re.compile(r"\btoday\b", re.IGNORECASE),
    re.compile(r"\bnow\b", re.IGNORECASE),
)

_HISTORICAL_PHRASE_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bin\s+the\s+past\b", re.IGNORECASE),
    re.compile(r"\bused\s+to\b", re.IGNORECASE),
    re.compile(r"\bpreviously\b", re.IGNORECASE),
    re.compile(r"\bprevious\b", re.IGNORECASE),
    re.compile(r"\bformerly\b", re.IGNORECASE),
    re.compile(r"\bformer\b", re.IGNORECASE),
    re.compile(r"\bearlier\b", re.IGNORECASE),
    re.compile(r"\bbefore\b", re.IGNORECASE),
    re.compile(r"\bprior\b", re.IGNORECASE),
)

_FIRST_PERSON_RE = re.compile(r"\b(i|my|me|mine)\b", re.IGNORECASE)

_PREDICATE_TRIGGER_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "role",
        re.compile(
            r"\b(role|roles|job\s+title|title|occupation|profession|position|positions)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "employer",
        re.compile(
            r"\b(work|works|worked|working|employer|employers|employed|company|companies)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "location",
        re.compile(
            r"\b(live|lives|lived|living|reside|resides|resided|location|locations|city|cities|based)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "skill",
        re.compile(r"\b(skill|skills|proficient)\b", re.IGNORECASE),
    ),
    (
        "allergic_to",
        re.compile(r"\b(allergy|allergies|allergic)\b", re.IGNORECASE),
    ),
    (
        "prefers",
        re.compile(
            r"\b(prefer|prefers|preference|preferences|like|likes|favorite|favorites)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hobby",
        re.compile(r"\b(hobby|hobbies)\b", re.IGNORECASE),
    ),
    (
        "speaks_language",
        re.compile(r"\b(language|languages|speak|speaks|spoke)\b", re.IGNORECASE),
    ),
    (
        "marital_status",
        re.compile(
            r"\b(married|marital|spouse|relationship\s+status)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "birth_date",
        re.compile(r"\b(birthday|birth\s+date|born|dob)\b", re.IGNORECASE),
    ),
    (
        "name",
        re.compile(r"\b(my\s+name|full\s+name|called)\b", re.IGNORECASE),
    ),
)

_NON_ENTITY_PROPER_WORDS = frozenset(
    {
        "i",
        "what",
        "where",
        "who",
        "when",
        "which",
        "why",
        "how",
        "is",
        "are",
        "was",
        "were",
        "do",
        "did",
        "does",
        "has",
        "have",
        "had",
        "can",
        "could",
        "would",
        "will",
        "tell",
        "show",
        "list",
        "find",
        "give",
        "in",
        "on",
        "at",
        "from",
        "between",
        "since",
        "during",
        "currently",
        "current",
        "previously",
        "previous",
        "formerly",
        "former",
        "today",
        "now",
        *_MONTH_NAMES.keys(),
    }
)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "at",
        "be",
        "been",
        "being",
        "between",
        "by",
        "did",
        "do",
        "does",
        "during",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "mine",
        "my",
        "of",
        "on",
        "or",
        "s",
        "that",
        "the",
        "these",
        "this",
        "till",
        "to",
        "until",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "with",
    }
)

_ISO_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:\d{2})$"
)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})$")
_NAMED_MONTH_YEAR_RE = re.compile(
    r"^(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec),?\s+(\d{4})$",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"^(?:19|20|21)\d{2}$")


def _normalize_query_text(raw: str) -> str:
    collapsed = _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", raw).strip())
    if not collapsed:
        raise ValueError("Query text cannot be empty or whitespace-only.")
    return collapsed


def _parse_single_temporal_bound(raw: str) -> TemporalBound:
    """Parse an exact, month, or year expression into a precision-preserving TemporalBound."""
    text = raw.strip()

    if _YEAR_RE.match(text):
        year = int(text)
        return TemporalBound(
            raw_expression=text,
            precision=TemporalPrecision.YEAR,
            asserted_date=None,
            earliest=datetime(year, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            latest=datetime(year, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
            covers_full_unit=True,
        )

    iso_month = _ISO_MONTH_RE.match(text)
    if iso_month:
        year = int(iso_month.group(1))
        month = int(iso_month.group(2))
        if not 1 <= month <= 12:
            raise ValueError(f"Invalid month in temporal expression {text!r}.")
        last_day = calendar.monthrange(year, month)[1]
        return TemporalBound(
            raw_expression=text,
            precision=TemporalPrecision.MONTH,
            asserted_date=None,
            earliest=datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc),
            latest=datetime(year, month, last_day, 23, 59, 59, 999999, tzinfo=timezone.utc),
            covers_full_unit=True,
        )

    named_month = _NAMED_MONTH_YEAR_RE.match(text)
    if named_month:
        month = _MONTH_NAMES[named_month.group(1).casefold()]
        year = int(named_month.group(2))
        last_day = calendar.monthrange(year, month)[1]
        return TemporalBound(
            raw_expression=text,
            precision=TemporalPrecision.MONTH,
            asserted_date=None,
            earliest=datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc),
            latest=datetime(year, month, last_day, 23, 59, 59, 999999, tzinfo=timezone.utc),
            covers_full_unit=True,
        )

    if _ISO_DATE_RE.match(text):
        parsed_day = date.fromisoformat(text)
        start_dt = datetime(
            parsed_day.year, parsed_day.month, parsed_day.day, 0, 0, 0, tzinfo=timezone.utc
        )
        end_dt = datetime(
            parsed_day.year,
            parsed_day.month,
            parsed_day.day,
            23,
            59,
            59,
            999999,
            tzinfo=timezone.utc,
        )
        return TemporalBound(
            raw_expression=text,
            precision=TemporalPrecision.EXACT,
            asserted_date=start_dt,
            earliest=start_dt,
            latest=end_dt,
            covers_full_unit=False,
        )

    if _ISO_DATETIME_RE.match(text):
        normalized_iso = f"{text[:-1]}+00:00" if text.endswith("Z") else text
        parsed_dt = datetime.fromisoformat(normalized_iso)
        if parsed_dt.tzinfo is None or parsed_dt.tzinfo.utcoffset(parsed_dt) is None:
            raise ValueError(f"Datetime {text!r} must include timezone information.")
        utc_dt = parsed_dt.astimezone(timezone.utc)
        return TemporalBound(
            raw_expression=text,
            precision=TemporalPrecision.EXACT,
            asserted_date=utc_dt,
            earliest=utc_dt,
            latest=utc_dt,
            covers_full_unit=False,
        )

    raise ValueError(f"Unrecognized temporal expression {text!r}.")


def _build_temporal_constraint(
    *,
    raw_expression: str,
    start_bound: TemporalBound,
    end_bound: TemporalBound | None,
) -> TemporalConstraint:
    if (
        end_bound is not None
        and start_bound.earliest is not None
        and end_bound.latest is not None
        and end_bound.latest < start_bound.earliest
    ):
        raise ValueError(
            f"Temporal range end cannot precede start in {raw_expression!r}."
        )

    is_open_ended = end_bound is None
    envelope = TemporalEnvelope(
        start_earliest=start_bound.earliest,
        start_latest=start_bound.latest,
        end_earliest=None if end_bound is None else end_bound.earliest,
        end_latest=None if end_bound is None else end_bound.latest,
        start_precision=start_bound.precision,
        end_precision=TemporalPrecision.UNKNOWN if end_bound is None else end_bound.precision,
        start_raw=start_bound.raw_expression,
        end_raw=None if end_bound is None else end_bound.raw_expression,
        start_covers_full_unit=start_bound.covers_full_unit,
        end_covers_full_unit=False if end_bound is None else end_bound.covers_full_unit,
        is_open_ended=is_open_ended,
    )
    return TemporalConstraint(
        raw_expression=raw_expression,
        start_precision=envelope.start_precision,
        end_precision=envelope.end_precision,
        start_bound=start_bound,
        end_bound=end_bound,
        target_envelope=envelope,
    )


def _extract_temporal(
    normalized_query: str,
) -> tuple[TemporalIntent, TemporalConstraint | None, tuple[int, int] | None]:
    """Extract deterministic temporal intent and matched text span."""
    for range_re in (_RANGE_BETWEEN_RE, _RANGE_FROM_TO_RE, _RANGE_DASH_RE):
        match = range_re.search(normalized_query)
        if match:
            start_b = _parse_single_temporal_bound(match.group("start"))
            end_b = _parse_single_temporal_bound(match.group("end"))
            constraint = _build_temporal_constraint(
                raw_expression=match.group(0).strip(),
                start_bound=start_b,
                end_bound=end_b,
            )
            return TemporalIntent.POINT_OR_RANGE, constraint, match.span()

    since_match = _SINCE_RE.search(normalized_query)
    if since_match:
        start_b = _parse_single_temporal_bound(since_match.group("start"))
        constraint = _build_temporal_constraint(
            raw_expression=since_match.group(0).strip(),
            start_bound=start_b,
            end_bound=None,
        )
        return TemporalIntent.POINT_OR_RANGE, constraint, since_match.span()

    single_match = _SINGLE_TERM_RE.search(normalized_query)
    if single_match:
        bound = _parse_single_temporal_bound(single_match.group("term"))
        constraint = _build_temporal_constraint(
            raw_expression=single_match.group(0).strip(),
            start_bound=bound,
            end_bound=bound,
        )
        return TemporalIntent.POINT_OR_RANGE, constraint, single_match.span()

    for phrase_re in _HISTORICAL_PHRASE_RES:
        match = phrase_re.search(normalized_query)
        if match:
            return TemporalIntent.HISTORICAL, None, match.span()

    for phrase_re in _CURRENT_PHRASE_RES:
        match = phrase_re.search(normalized_query)
        if match:
            return TemporalIntent.CURRENT, None, match.span()

    return TemporalIntent.ANY, None, None


def _extract_subject_hints(
    normalized_query: str,
    *,
    explicit_subject: str | None,
) -> tuple[str, ...]:
    hints: list[str] = []
    if explicit_subject is not None:
        hints.append(normalize_subject_key(explicit_subject))

    if _FIRST_PERSON_RE.search(normalized_query):
        hints.append("user")

    # Capture explicit named subjects (capitalized tokens outside common query/month words).
    for match in _CAP_ENTITY_RE.finditer(normalized_query):
        candidate = match.group(1)
        lowered = candidate.casefold()
        if lowered in _NON_ENTITY_PROPER_WORDS:
            continue
        # Skip single-token uppercase abbreviations only when purely numeric; keep proper names cleanly.
        hints.append(normalize_subject_key(candidate))

    return tuple(dict.fromkeys(hints))


def _extract_predicate_hints(
    normalized_query: str,
    *,
    explicit_predicate: str | None,
    registry: PredicateRegistry,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    canonical_hints: list[str] = []
    if explicit_predicate is not None:
        canonical_hints.append(registry.canonicalize(explicit_predicate))

    for canonical_name, pattern in _PREDICATE_TRIGGER_RULES:
        if pattern.search(normalized_query):
            # Guard "job" unless already covered by role ("job title")
            canonical_hints.append(registry.canonicalize(canonical_name))

    # Also match explicit snake_case or registered canonical/alias phrases in the query text.
    query_lower = normalized_query.casefold()
    for spec in registry.list_specs():
        for name in (spec.canonical_name, *spec.aliases):
            phrase = name.replace("_", " ")
            if re.search(rf"\b{re.escape(name)}\b", query_lower) or (
                phrase != name and re.search(rf"\b{re.escape(phrase)}\b", query_lower)
            ):
                canonical_hints.append(spec.canonical_name)

    # Check bare "job" when "role" did not already capture "job title".
    if "role" not in canonical_hints and re.search(r"\bjob\b", query_lower):
        canonical_hints.append(registry.canonicalize("employer"))

    ordered_canonical = tuple(dict.fromkeys(canonical_hints))
    surface_keys: list[str] = []
    for canonical in ordered_canonical:
        spec = registry.resolve(canonical)
        for candidate in (spec.canonical_name, *spec.aliases):
            surface_keys.append(normalize_predicate_key(candidate))

    return ordered_canonical, tuple(dict.fromkeys(surface_keys))


def _extract_lexical_tokens(
    normalized_query: str,
    *,
    temporal_span: tuple[int, int] | None,
) -> tuple[str, ...]:
    """Extract deterministic normalized lexical tokens excluding pure temporal syntax and stopwords."""
    cleaned = normalized_query
    if temporal_span is not None:
        start, end = temporal_span
        cleaned = f"{normalized_query[:start]} {normalized_query[end:]}"

    cleaned = _POSSESSIVE_RE.sub("", cleaned).casefold()
    tokens: list[str] = []
    for raw_token in _TOKEN_RE.findall(cleaned):
        if raw_token in _STOPWORDS:
            continue
        tokens.append(raw_token)
    return tuple(dict.fromkeys(tokens))


def parse_retrieval_query(
    query_text: str,
    *,
    as_of: datetime | None = None,
    subject: str | None = None,
    predicate: str | None = None,
    limit: int = 10,
    include_retracted_audit: bool = False,
    predicate_registry: PredicateRegistry = DEFAULT_PREDICATE_REGISTRY,
) -> RetrievalQuery:
    """Deterministically parse a natural-language query into a validated RetrievalQuery."""
    if not isinstance(query_text, str):
        raise TypeError("query_text must be a string.")
    normalized = _normalize_query_text(query_text)

    if as_of is None:
        resolved_as_of = datetime.now(timezone.utc)
    else:
        if not isinstance(as_of, datetime):
            raise TypeError("as_of must be a timezone-aware datetime or None.")
        if as_of.tzinfo is None or as_of.tzinfo.utcoffset(as_of) is None:
            raise ValueError("as_of must be timezone-aware.")
        resolved_as_of = as_of.astimezone(timezone.utc)

    temporal_intent, temporal_constraint, temporal_span = _extract_temporal(normalized)
    subject_hints = _extract_subject_hints(normalized, explicit_subject=subject)
    predicate_hints, surface_keys = _extract_predicate_hints(
        normalized,
        explicit_predicate=predicate,
        registry=predicate_registry,
    )
    lexical_tokens = _extract_lexical_tokens(normalized, temporal_span=temporal_span)

    return RetrievalQuery(
        original_query=query_text,
        normalized_query=normalized,
        subject_hints=subject_hints,
        predicate_hints=predicate_hints,
        predicate_surface_keys=surface_keys,
        lexical_tokens=lexical_tokens,
        temporal_intent=temporal_intent,
        temporal_constraint=temporal_constraint,
        as_of=resolved_as_of,
        include_retracted_audit=include_retracted_audit,
        limit=limit,
    )
